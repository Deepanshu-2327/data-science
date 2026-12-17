"""Synthetic logistics database used by the SQL module.

Builds a small SQLite database with hubs, directed routes, an inventory
catalogue, shipments, an employee hierarchy and a two-level bill of materials.
Everything is deterministic for a given seed.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE nodes (
    node_id INTEGER PRIMARY KEY,
    node_name TEXT NOT NULL,
    region TEXT NOT NULL,
    node_type TEXT NOT NULL,
    capacity_m3 REAL NOT NULL CHECK (capacity_m3 > 0)
);
CREATE TABLE routes (
    route_id INTEGER PRIMARY KEY,
    source_id INTEGER NOT NULL REFERENCES nodes(node_id),
    dest_id INTEGER NOT NULL REFERENCES nodes(node_id),
    mode TEXT NOT NULL,
    distance_km REAL NOT NULL CHECK (distance_km > 0),
    cost_usd REAL NOT NULL CHECK (cost_usd > 0),
    active INTEGER NOT NULL CHECK (active IN (0, 1)),
    CHECK (source_id <> dest_id)
);
CREATE TABLE items (
    item_id INTEGER PRIMARY KEY,
    sku TEXT NOT NULL,
    category TEXT NOT NULL,
    unit_weight_kg REAL NOT NULL CHECK (unit_weight_kg > 0)
);
CREATE TABLE node_inventory (
    node_id INTEGER NOT NULL REFERENCES nodes(node_id),
    item_id INTEGER NOT NULL REFERENCES items(item_id),
    quantity INTEGER NOT NULL CHECK (quantity >= 0),
    PRIMARY KEY (node_id, item_id)
);
CREATE TABLE shipments (
    shipment_id INTEGER PRIMARY KEY,
    route_id INTEGER NOT NULL REFERENCES routes(route_id),
    carrier TEXT NOT NULL,
    departed_at TEXT NOT NULL,
    arrived_at TEXT,
    status TEXT NOT NULL CHECK (status IN ('Pending','In-Transit','Delivered','Delayed')),
    freight_usd REAL NOT NULL CHECK (freight_usd >= 0)
);
CREATE TABLE manifests (
    shipment_id INTEGER NOT NULL REFERENCES shipments(shipment_id),
    item_id INTEGER NOT NULL REFERENCES items(item_id),
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    PRIMARY KEY (shipment_id, item_id)
);
CREATE TABLE employees (
    employee_id INTEGER PRIMARY KEY,
    manager_id INTEGER REFERENCES employees(employee_id),
    node_id INTEGER REFERENCES nodes(node_id),
    role TEXT NOT NULL,
    salary_usd REAL NOT NULL CHECK (salary_usd > 0)
);
CREATE TABLE bom (
    parent_item_id INTEGER NOT NULL REFERENCES items(item_id),
    child_item_id INTEGER NOT NULL REFERENCES items(item_id),
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    PRIMARY KEY (parent_item_id, child_item_id)
);
CREATE INDEX idx_routes_source ON routes(source_id);
CREATE INDEX idx_shipments_route ON shipments(route_id);
CREATE INDEX idx_manifests_item ON manifests(item_id);
CREATE INDEX idx_employees_manager ON employees(manager_id);
"""


def build_logistics_db(path: str | Path = "logistics.db", seed: int = 7,
                       n_nodes: int = 100, n_routes: int = 420, n_items: int = 300,
                       n_shipments: int = 2500, n_employees: int = 400) -> Path:
    """Create (or overwrite) the SQLite database and return its path."""
    rng = np.random.default_rng(seed)
    path = Path(path)
    if path.exists():
        path.unlink()
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)

    regions = ["North", "South", "East", "West", "Central"]
    types = ["Warehouse", "Hub", "Port", "Rail Yard"]
    conn.executemany("INSERT INTO nodes VALUES (?,?,?,?,?)", [
        (i, f"Node_{i:03d}", str(rng.choice(regions)), str(rng.choice(types, p=[.45, .25, .15, .15])),
         float(rng.uniform(5_000, 200_000))) for i in range(1, n_nodes + 1)])

    # A ring backbone keeps the network strongly connected; random chords add
    # alternative paths and cycles.
    modes = {"Truck": 9.0, "Rail": 5.0, "Air": 22.0, "Ocean": 3.5}
    edges, seen = [], set()
    for s in range(1, n_nodes + 1):
        d = s % n_nodes + 1
        edges.append((s, d)); seen.add((s, d))
    while len(edges) < n_routes:
        s, d = (int(v) for v in rng.integers(1, n_nodes + 1, 2))
        if s != d and (s, d) not in seen:
            edges.append((s, d)); seen.add((s, d))
    routes = []
    for rid, (s, d) in enumerate(edges, 1):
        mode = str(rng.choice(list(modes), p=[.45, .25, .15, .15]))
        dist = float(rng.uniform(40, 2000))
        routes.append((rid, s, d, mode, dist, dist * modes[mode] + float(rng.uniform(50, 1500)),
                       int(rng.random() > 0.06)))
    conn.executemany("INSERT INTO routes VALUES (?,?,?,?,?,?,?)", routes)

    cats = ["Electronics", "Textiles", "Automotive", "Pharma", "Grocery", "Machinery"]
    skus = [f"SKU-{i:05d}-{int(rng.integers(100, 1000))}" for i in range(1, n_items + 1)]
    for k in range(4):                      # a few duplicated SKUs on purpose
        skus[n_items - 1 - k] = skus[k]
    conn.executemany("INSERT INTO items VALUES (?,?,?,?)", [
        (i, skus[i - 1], str(rng.choice(cats)), float(rng.uniform(0.1, 600))) for i in range(1, n_items + 1)])

    inv = []
    for node in range(1, n_nodes + 1):
        for item in rng.choice(n_items, int(rng.integers(10, 40)), replace=False) + 1:
            inv.append((node, int(item), int(rng.integers(0, 4000))))
    conn.executemany("INSERT INTO node_inventory VALUES (?,?,?)", inv)

    start = datetime(2025, 1, 1)
    carriers = [f"Carrier_{c:02d}" for c in range(1, 21)]
    ships, mani = [], []
    for sid in range(1, n_shipments + 1):
        rid = int(rng.integers(1, n_routes + 1))
        dep = start + timedelta(hours=float(rng.uniform(0, 24 * 365)))
        status = str(rng.choice(["Delivered", "Delayed", "In-Transit", "Pending"], p=[.8, .08, .08, .04]))
        arr = dep + timedelta(hours=float(rng.uniform(3, 170))) if status in ("Delivered", "Delayed") else None
        ships.append((sid, rid, str(rng.choice(carriers)), dep.strftime("%Y-%m-%d %H:%M:%S"),
                      arr.strftime("%Y-%m-%d %H:%M:%S") if arr else None, status,
                      routes[rid - 1][5] * float(rng.uniform(0.85, 1.4))))
        for item in rng.choice(n_items - 40, int(rng.integers(1, 5)), replace=False) + 1:
            mani.append((sid, int(item), int(rng.integers(1, 60))))   # last 40 items never ship
    conn.executemany("INSERT INTO shipments VALUES (?,?,?,?,?,?,?)", ships)
    conn.executemany("INSERT INTO manifests VALUES (?,?,?)", mani)

    emps = []
    for e in range(1, n_employees + 1):
        if e == 1:
            mgr, role, sal = None, "COO", 300_000.0
        elif e <= 6:
            mgr, role, sal = 1, "VP", float(rng.uniform(200_000, 260_000))
        elif e <= 40:
            mgr, role, sal = int(rng.integers(2, 7)), "Director", float(rng.uniform(140_000, 210_000))
        elif e <= 120:
            mgr, role, sal = int(rng.integers(7, 41)), "Manager", float(rng.uniform(80_000, 150_000))
        else:
            mgr, role, sal = int(rng.integers(41, 121)), "Analyst", float(rng.uniform(40_000, 90_000))
        emps.append((e, mgr, int(rng.integers(1, n_nodes + 1)), role, sal))
    conn.executemany("INSERT INTO employees VALUES (?,?,?,?,?)", emps)

    # Two-level BOM: items 1-20 are assemblies of items 21-60, which are
    # themselves assemblies of items 61-200.
    bom = []
    for parent in range(1, 21):
        for child in rng.choice(np.arange(21, 61), 3, replace=False):
            bom.append((parent, int(child), int(rng.integers(1, 5))))
    for parent in range(21, 61):
        for child in rng.choice(np.arange(61, 201), 2, replace=False):
            bom.append((parent, int(child), int(rng.integers(1, 6))))
    conn.executemany("INSERT INTO bom VALUES (?,?,?)", bom)

    conn.commit()
    conn.close()
    return path
