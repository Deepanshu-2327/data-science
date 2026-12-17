"""Raw-SQL analytics over the logistics database (SQLite).

Every function holds its logic in one SQL string and only uses Python to bind
parameters and return the result. Each query is cross-checked against an
independent pandas / NetworkX computation in ``tests/test_sql.py``.

Sections: filtering and projection, joins, aggregation and subqueries, set
operations, NULL and string handling, window functions, and recursive CTEs
for hierarchies and route graphs.
"""
from __future__ import annotations

import re
import sqlite3
from typing import Any, Sequence

import pandas as pd

MAX_HOPS = 6  # depth bound for every recursive traversal over the route graph


def _connect(db: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db)
    conn.create_function("REGEXP", 2,
                         lambda pattern, value: int(value is not None and re.search(pattern, value) is not None))
    return conn


def run(db: str, sql: str, params: Sequence[Any] = ()) -> pd.DataFrame:
    with _connect(db) as conn:
        return pd.read_sql_query(sql, conn, params=tuple(params))


def scalar(db: str, sql: str, params: Sequence[Any] = ()) -> Any:
    with _connect(db) as conn:
        row = conn.execute(sql, tuple(params)).fetchone()
    return None if row is None else row[0]


# ---------------------------------------------------------------- schema / DDL
AUDIT_LOG_DDL = """
CREATE TABLE IF NOT EXISTS audit_log (
    audit_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    event_time  TEXT    NOT NULL,
    actor_id    INTEGER NOT NULL,
    action_code TEXT    NOT NULL,
    entity_name TEXT    NOT NULL,
    entity_key  INTEGER NOT NULL,
    payload     TEXT,
    UNIQUE (event_time, actor_id, action_code, entity_name, entity_key)
);
"""


def create_audit_log(db: str) -> None:
    """Audit table whose composite UNIQUE key stops the same event being logged twice."""
    with _connect(db) as conn:
        conn.execute(AUDIT_LOG_DDL)


# ------------------------------------------------------- filtering / projection
def nodes_in_capacity_range(db: str, lo: float, hi: float) -> pd.DataFrame:
    return run(db, """
        SELECT node_id, node_name, capacity_m3
        FROM nodes
        WHERE capacity_m3 BETWEEN ? AND ?
        ORDER BY node_id;""", (lo, hi))


def transit_hours(db: str, status: str) -> pd.DataFrame:
    """Transit time in hours via julianday arithmetic, longest first."""
    return run(db, """
        SELECT shipment_id, carrier,
               (julianday(arrived_at) - julianday(departed_at)) * 24.0 AS hours
        FROM shipments
        WHERE status = ? AND arrived_at IS NOT NULL
        ORDER BY hours DESC, shipment_id ASC;""", (status,))


def route_cost_tiers(db: str, limit_usd: float) -> pd.DataFrame:
    return run(db, """
        SELECT route_id, cost_usd,
               CASE WHEN cost_usd > ? THEN 'High' ELSE 'Standard' END AS tier
        FROM routes
        ORDER BY route_id;""", (limit_usd,))


def distance_in_miles(db: str) -> pd.DataFrame:
    return run(db, "SELECT route_id, distance_km * 0.621371 AS distance_miles FROM routes ORDER BY route_id;")


def skus_matching(db: str, pattern: str) -> list[str]:
    """SKUs matching a regular expression, via a Python REGEXP function registered in SQLite."""
    return run(db, "SELECT sku FROM items WHERE sku REGEXP ? ORDER BY item_id;", (pattern,))["sku"].tolist()


def routes_from_node_types(db: str, node_types: Sequence[str]) -> pd.DataFrame:
    """IN with a placeholder list built to match the number of types."""
    marks = ",".join("?" * len(node_types))
    return run(db, f"""
        SELECT r.route_id, r.source_id, n.node_type
        FROM routes r JOIN nodes n ON n.node_id = r.source_id
        WHERE n.node_type IN ({marks})
        ORDER BY r.route_id;""", tuple(node_types))


# -------------------------------------------------------------------- joins
def sku_stocked_at(db: str, sku: str, node_id: int) -> bool:
    return scalar(db, """
        SELECT EXISTS (
            SELECT 1 FROM node_inventory ni JOIN items i ON i.item_id = ni.item_id
            WHERE i.sku = ? AND ni.node_id = ?);""", (sku, node_id)) == 1


def shipment_mass_kg(db: str, shipment_id: int) -> float:
    return float(scalar(db, """
        SELECT COALESCE(SUM(m.quantity * i.unit_weight_kg), 0)
        FROM manifests m JOIN items i ON i.item_id = m.item_id
        WHERE m.shipment_id = ?;""", (shipment_id,)))


def never_shipped_items(db: str) -> pd.DataFrame:
    """LEFT JOIN anti-join: catalogue items with no manifest line."""
    return run(db, """
        SELECT i.item_id, i.sku
        FROM items i LEFT JOIN manifests m ON m.item_id = i.item_id
        WHERE m.item_id IS NULL
        ORDER BY i.item_id;""")


def connecting_route_pairs(db: str) -> pd.DataFrame:
    """Self-join: route a ends where route b starts (excluding immediate U-turns)."""
    return run(db, """
        SELECT a.route_id AS first_leg, b.route_id AS second_leg, a.dest_id AS via_node
        FROM routes a JOIN routes b ON a.dest_id = b.source_id
        WHERE b.dest_id <> a.source_id
        ORDER BY first_leg, second_leg;""")


# ----------------------------------------------------- aggregation / subqueries
def carrier_summary(db: str, min_runs: int) -> pd.DataFrame:
    return run(db, """
        SELECT carrier, COUNT(*) AS runs, SUM(freight_usd) AS total_usd, AVG(freight_usd) AS mean_usd
        FROM shipments
        GROUP BY carrier
        HAVING COUNT(*) >= ?
        ORDER BY total_usd DESC;""", (min_runs,))


def nodes_with_stock_above(db: str, threshold: int) -> list[int]:
    """Correlated subquery: total stock at each node compared with a threshold."""
    return run(db, """
        SELECT n.node_id FROM nodes n
        WHERE (SELECT COALESCE(SUM(quantity), 0) FROM node_inventory ni WHERE ni.node_id = n.node_id) > ?
        ORDER BY n.node_id;""", (threshold,))["node_id"].tolist()


def nodes_above_average_stock(db: str) -> list[int]:
    """Nested subqueries: nodes whose total stock beats the mean node total."""
    return run(db, """
        SELECT node_id FROM (SELECT node_id, SUM(quantity) AS total FROM node_inventory GROUP BY node_id)
        WHERE total > (SELECT AVG(total) FROM (SELECT SUM(quantity) AS total FROM node_inventory GROUP BY node_id))
        ORDER BY node_id;""")["node_id"].tolist()


def salaries_above_node_mean(db: str) -> pd.DataFrame:
    """Correlated subquery: employees paid more than the mean at their own node."""
    return run(db, """
        SELECT e.employee_id, e.node_id, e.salary_usd,
               e.salary_usd - (SELECT AVG(salary_usd) FROM employees x WHERE x.node_id = e.node_id) AS excess
        FROM employees e
        WHERE e.salary_usd > (SELECT AVG(salary_usd) FROM employees x WHERE x.node_id = e.node_id)
        ORDER BY e.employee_id;""")


def shipment_mass_variance(db: str) -> float:
    """Population variance of per-shipment mass, as E[X^2] - E[X]^2 in SQL."""
    return float(scalar(db, """
        WITH mass AS (
            SELECT m.shipment_id, SUM(m.quantity * i.unit_weight_kg) AS kg
            FROM manifests m JOIN items i ON i.item_id = m.item_id
            GROUP BY m.shipment_id)
        SELECT AVG(kg * kg) - AVG(kg) * AVG(kg) FROM mass;"""))


def duplicate_skus(db: str) -> pd.DataFrame:
    return run(db, "SELECT sku, COUNT(*) AS copies FROM items GROUP BY sku HAVING COUNT(*) > 1 ORDER BY sku;")


def hub_cost_summary(db: str, min_hours: float) -> pd.DataFrame:
    """Three-way join + filter + group: freight leaving each node on slow shipments."""
    return run(db, """
        SELECT n.node_id, COUNT(*) AS slow_shipments, SUM(s.freight_usd) AS freight_usd
        FROM shipments s
        JOIN routes r ON r.route_id = s.route_id
        JOIN nodes n ON n.node_id = r.source_id
        WHERE s.arrived_at IS NOT NULL
          AND (julianday(s.arrived_at) - julianday(s.departed_at)) * 24.0 > ?
        GROUP BY n.node_id
        ORDER BY freight_usd DESC, n.node_id;""", (min_hours,))


# ----------------------------------------------------------- set operations
def active_item_ids(db: str) -> list[int]:
    return run(db, """
        SELECT item_id FROM node_inventory
        UNION
        SELECT item_id FROM manifests
        ORDER BY item_id;""")["item_id"].tolist()


def shipments_within_window(db: str, start: str, end: str) -> list[int]:
    return run(db, """
        SELECT shipment_id FROM shipments WHERE departed_at >= ?
        INTERSECT
        SELECT shipment_id FROM shipments WHERE arrived_at <= ?
        ORDER BY shipment_id;""", (start, end))["shipment_id"].tolist()


def node_item_pairs(db: str) -> int:
    return int(scalar(db, "SELECT COUNT(*) FROM nodes CROSS JOIN items;"))


# ---------------------------------------------------- NULLs and strings
def arrival_or_placeholder(db: str, placeholder: str = "9999-12-31 23:59:59") -> pd.DataFrame:
    return run(db, """
        SELECT shipment_id, COALESCE(arrived_at, ?) AS arrived_at
        FROM shipments ORDER BY shipment_id;""", (placeholder,))


def node_barcodes(db: str) -> pd.DataFrame:
    """REGION-TYPE-00042 style keys: upper-case, spaces removed, zero-padded id."""
    return run(db, """
        SELECT node_id,
               UPPER(region) || '-' || UPPER(REPLACE(node_type, ' ', '')) || '-' || printf('%05d', node_id) AS barcode
        FROM nodes ORDER BY node_id;""")


# ------------------------------------------------------------- window functions
def top_salaries_per_node(db: str, k: int = 3) -> pd.DataFrame:
    return run(db, """
        SELECT node_id, employee_id, salary_usd, rnk FROM (
            SELECT node_id, employee_id, salary_usd,
                   ROW_NUMBER() OVER (PARTITION BY node_id ORDER BY salary_usd DESC, employee_id) AS rnk
            FROM employees)
        WHERE rnk <= ?
        ORDER BY node_id, rnk;""", (k,))


def carrier_running_freight(db: str) -> pd.DataFrame:
    """Cumulative freight per carrier in departure order."""
    return run(db, """
        SELECT carrier, shipment_id, departed_at,
               SUM(freight_usd) OVER (PARTITION BY carrier ORDER BY departed_at, shipment_id
                                      ROWS UNBOUNDED PRECEDING) AS running_usd
        FROM shipments
        ORDER BY carrier, departed_at, shipment_id;""")


# ------------------------------------------------- recursive CTEs: hierarchy
def management_chain(db: str, employee_id: int) -> list[int]:
    """Walk manager pointers from an employee up to the root (inclusive)."""
    return run(db, """
        WITH RECURSIVE chain(employee_id, manager_id, depth) AS (
            SELECT employee_id, manager_id, 0 FROM employees WHERE employee_id = ?
            UNION ALL
            SELECT e.employee_id, e.manager_id, c.depth + 1
            FROM employees e JOIN chain c ON e.employee_id = c.manager_id
            WHERE c.depth < 64)
        SELECT employee_id FROM chain ORDER BY depth;""", (employee_id,))["employee_id"].tolist()


def all_reports(db: str, manager_id: int) -> list[int]:
    """Everyone who reports to a manager directly or indirectly."""
    return run(db, """
        WITH RECURSIVE sub(employee_id, depth) AS (
            SELECT employee_id, 1 FROM employees WHERE manager_id = ?
            UNION
            SELECT e.employee_id, s.depth + 1
            FROM employees e JOIN sub s ON e.manager_id = s.employee_id
            WHERE s.depth < 64)
        SELECT DISTINCT employee_id FROM sub ORDER BY employee_id;""", (manager_id,))["employee_id"].tolist()


def hierarchy_depths(db: str) -> pd.DataFrame:
    """Depth of every employee below the root(s)."""
    return run(db, """
        WITH RECURSIVE tree(employee_id, depth) AS (
            SELECT employee_id, 0 FROM employees WHERE manager_id IS NULL
            UNION ALL
            SELECT e.employee_id, t.depth + 1
            FROM employees e JOIN tree t ON e.manager_id = t.employee_id
            WHERE t.depth < 64)
        SELECT employee_id, depth FROM tree ORDER BY employee_id;""")


def bom_total_mass(db: str, sku: str) -> float:
    """Mass of an assembly plus all components, multiplying quantities down the tree."""
    return float(scalar(db, """
        WITH RECURSIVE parts(item_id, qty, depth) AS (
            SELECT item_id, 1, 0 FROM items WHERE sku = ?
            UNION ALL
            SELECT b.child_item_id, p.qty * b.quantity, p.depth + 1
            FROM bom b JOIN parts p ON b.parent_item_id = p.item_id
            WHERE p.depth < 16)
        SELECT SUM(p.qty * i.unit_weight_kg)
        FROM parts p JOIN items i ON i.item_id = p.item_id;""", (sku,)))


# ---------------------------------------------- recursive CTEs: route graph
# Paths carry a ",a,b,c," string so INSTR can reject revisits (simple paths only).
_PATHS = f"""
WITH RECURSIVE paths(node, path, hops, km, usd) AS (
    SELECT ?, ',' || ? || ',', 0, 0.0, 0.0
    UNION ALL
    SELECT r.dest_id, p.path || r.dest_id || ',', p.hops + 1, p.km + r.distance_km, p.usd + r.cost_usd
    FROM paths p JOIN routes r ON r.source_id = p.node
    WHERE p.hops < ? AND INSTR(p.path, ',' || r.dest_id || ',') = 0
      AND p.node <> ?)
"""


def simple_paths(db: str, origin: int, target: int, max_hops: int = MAX_HOPS) -> pd.DataFrame:
    """All simple paths origin -> target with at most max_hops legs, cheapest first."""
    return run(db, _PATHS + """
        SELECT TRIM(path, ',') AS path, hops, km, usd FROM paths
        WHERE node = ? ORDER BY usd, km, path;""", (origin, origin, max_hops, target, target))


def shortest_route_km(db: str, origin: int, target: int, max_hops: int = MAX_HOPS) -> float | None:
    value = scalar(db, _PATHS + "SELECT MIN(km) FROM paths WHERE node = ?;",
                   (origin, origin, max_hops, target, target))
    return None if value is None else float(value)


def reachable_avoiding(db: str, origin: int, target: int, blocked: int) -> bool:
    """Can target be reached from origin if one node is out of service?"""
    return scalar(db, """
        WITH RECURSIVE reach(node) AS (
            SELECT ? WHERE ? <> ?
            UNION
            SELECT r.dest_id FROM routes r JOIN reach ON r.source_id = reach.node
            WHERE r.dest_id <> ?)
        SELECT EXISTS (SELECT 1 FROM reach WHERE node = ?);""",
                  (origin, origin, blocked, blocked, target)) == 1


def nodes_on_short_cycles(db: str, max_len: int = 3) -> list[int]:
    """Nodes lying on a directed cycle of at most max_len routes."""
    return run(db, """
        WITH RECURSIVE walk(start, node, path, len) AS (
            SELECT source_id, dest_id, ',' || source_id || ',' || dest_id || ',', 1 FROM routes
            UNION ALL
            SELECT w.start, r.dest_id, w.path || r.dest_id || ',', w.len + 1
            FROM walk w JOIN routes r ON r.source_id = w.node
            WHERE w.len < ? AND w.node <> w.start
              AND (r.dest_id = w.start OR INSTR(w.path, ',' || r.dest_id || ',') = 0))
        SELECT DISTINCT start AS node_id FROM walk WHERE node = start ORDER BY node_id;""",
               (max_len,))["node_id"].tolist()


def stock_within_hops(db: str, sku: str, hops: int = 2) -> int:
    """Units of an item held at nodes reachable within `hops` legs of any node that stocks it."""
    return int(scalar(db, """
        WITH RECURSIVE seed(node_id) AS (
            SELECT ni.node_id FROM node_inventory ni JOIN items i ON i.item_id = ni.item_id
            WHERE i.sku = ? AND ni.quantity > 0),
        near(node_id, d) AS (
            SELECT node_id, 0 FROM seed
            UNION
            SELECT r.dest_id, n.d + 1 FROM near n JOIN routes r ON r.source_id = n.node_id
            WHERE n.d < ?)
        SELECT COALESCE(SUM(ni.quantity), 0)
        FROM node_inventory ni JOIN items i ON i.item_id = ni.item_id
        WHERE i.sku = ? AND ni.node_id IN (SELECT node_id FROM near);""", (sku, hops, sku)))
