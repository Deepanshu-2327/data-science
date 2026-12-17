"""Every SQL query is checked against an independent pandas / NetworkX answer."""
import sqlite3

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from dsalgo.datasets.logistics import build_logistics_db
from dsalgo.sql import queries as q


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    return str(build_logistics_db(tmp_path_factory.mktemp("sql") / "logistics.db"))


@pytest.fixture(scope="module")
def t(db):
    with sqlite3.connect(db) as c:
        return {name: pd.read_sql_query(f"SELECT * FROM {name}", c)
                for name in ["nodes", "routes", "items", "node_inventory", "shipments", "manifests", "employees", "bom"]}


@pytest.fixture(scope="module")
def graph(t):
    g = nx.DiGraph()
    for r in t["routes"].itertuples():
        g.add_edge(r.source_id, r.dest_id, km=r.distance_km, usd=r.cost_usd)
    return g


def test_audit_log_rejects_duplicate_events(db):
    q.create_audit_log(db)
    row = ("2025-01-01 00:00:00", 1, "UPDATE", "items", 5, "{}")
    with sqlite3.connect(db) as c:
        c.execute("INSERT INTO audit_log (event_time, actor_id, action_code, entity_name, entity_key, payload) VALUES (?,?,?,?,?,?)", row)
        with pytest.raises(sqlite3.IntegrityError):
            c.execute("INSERT INTO audit_log (event_time, actor_id, action_code, entity_name, entity_key, payload) VALUES (?,?,?,?,?,?)", row)


def test_capacity_range(db, t):
    lo, hi = 50_000, 120_000
    n = t["nodes"]
    assert q.nodes_in_capacity_range(db, lo, hi)["node_id"].tolist() == n[n.capacity_m3.between(lo, hi)].node_id.tolist()


def test_transit_hours(db, t):
    s = t["shipments"].dropna(subset=["arrived_at"])
    s = s[s.status == "Delivered"]
    hours = (pd.to_datetime(s.arrived_at) - pd.to_datetime(s.departed_at)).dt.total_seconds() / 3600
    got = q.transit_hours(db, "Delivered")
    assert np.allclose(np.sort(got.hours.to_numpy()), np.sort(hours.to_numpy()), atol=1e-4)
    assert got.hours.is_monotonic_decreasing


def test_cost_tiers_and_miles(db, t):
    r = t["routes"]
    limit = r.cost_usd.median()
    assert (q.route_cost_tiers(db, limit).tier == "High").sum() == (r.cost_usd > limit).sum()
    assert np.allclose(q.distance_in_miles(db).distance_miles, r.distance_km * 0.621371)


def test_regex_and_in_list(db, t):
    pat = r"^SKU-001\d{2}-\d{3}$"
    assert q.skus_matching(db, pat) == t["items"].sku[t["items"].sku.str.match(pat)].tolist()
    types = ["Port", "Hub"]
    m = t["routes"].merge(t["nodes"], left_on="source_id", right_on="node_id")
    assert q.routes_from_node_types(db, types).route_id.tolist() == sorted(m[m.node_type.isin(types)].route_id)


def test_joins(db, t):
    ni = t["node_inventory"].merge(t["items"], on="item_id")
    row = ni.iloc[17]
    assert q.sku_stocked_at(db, row.sku, int(row.node_id))
    assert not q.sku_stocked_at(db, "SKU-NOPE", int(row.node_id))
    m = t["manifests"].merge(t["items"], on="item_id")
    expected = (m.quantity * m.unit_weight_kg).groupby(m.shipment_id).sum()
    assert q.shipment_mass_kg(db, 42) == pytest.approx(expected[42])
    shipped = set(t["manifests"].item_id)
    assert q.never_shipped_items(db).item_id.tolist() == [i for i in t["items"].item_id if i not in shipped]


def test_connecting_routes(db, t):
    r = t["routes"]
    j = r.merge(r, left_on="dest_id", right_on="source_id", suffixes=("_a", "_b"))
    j = j[j.dest_id_b != j.source_id_a]
    assert len(q.connecting_route_pairs(db)) == len(j)


def test_aggregations(db, t):
    s = t["shipments"]
    g = s.groupby("carrier").freight_usd.agg(["count", "sum"])
    got = q.carrier_summary(db, 120)
    assert set(got.carrier) == set(g[g["count"] >= 120].index)
    assert np.allclose(got.total_usd, g.loc[got.carrier, "sum"])
    totals = t["node_inventory"].groupby("node_id").quantity.sum()
    assert q.nodes_with_stock_above(db, 40_000) == sorted(totals[totals > 40_000].index)
    assert q.nodes_above_average_stock(db) == sorted(totals[totals > totals.mean()].index)
    e = t["employees"]
    mean = e.groupby("node_id").salary_usd.transform("mean")
    assert q.salaries_above_node_mean(db).employee_id.tolist() == e[e.salary_usd > mean].employee_id.tolist()
    m = t["manifests"].merge(t["items"], on="item_id")
    mass = (m.quantity * m.unit_weight_kg).groupby(m.shipment_id).sum()
    assert q.shipment_mass_variance(db) == pytest.approx(mass.var(ddof=0), rel=1e-6)
    dup = t["items"].sku.value_counts()
    assert q.duplicate_skus(db).sku.tolist() == sorted(dup[dup > 1].index)


def test_hub_cost_summary(db, t):
    s = t["shipments"].dropna(subset=["arrived_at"]).merge(t["routes"], on="route_id")
    s = s[(pd.to_datetime(s.arrived_at) - pd.to_datetime(s.departed_at)).dt.total_seconds() / 3600 > 100]
    expected = s.groupby("source_id").freight_usd.sum()
    got = q.hub_cost_summary(db, 100).set_index("node_id").freight_usd
    assert np.allclose(got.sort_index(), expected.sort_index())


def test_set_operations(db, t):
    assert q.active_item_ids(db) == sorted(set(t["node_inventory"].item_id) | set(t["manifests"].item_id))
    s = t["shipments"]
    lo, hi = "2025-03-01 00:00:00", "2025-08-01 00:00:00"
    expected = s[(s.departed_at >= lo) & (s.arrived_at <= hi)].shipment_id
    assert q.shipments_within_window(db, lo, hi) == sorted(expected)
    assert q.node_item_pairs(db) == len(t["nodes"]) * len(t["items"])


def test_nulls_strings_windows(db, t):
    got = q.arrival_or_placeholder(db)
    assert got.arrived_at.notna().all() and (got.arrived_at == "9999-12-31 23:59:59").sum() == t["shipments"].arrived_at.isna().sum()
    codes = q.node_barcodes(db)
    assert codes.barcode.is_unique and codes.barcode.str.match(r"^[A-Z]+-[A-Z]+-\d{5}$").all()
    e = t["employees"].sort_values(["node_id", "salary_usd", "employee_id"], ascending=[True, False, True])
    expected = e.groupby("node_id").head(3)
    assert q.top_salaries_per_node(db, 3).employee_id.tolist() == expected.employee_id.tolist()
    s = t["shipments"].sort_values(["carrier", "departed_at", "shipment_id"])
    assert np.allclose(q.carrier_running_freight(db).running_usd, s.groupby("carrier").freight_usd.cumsum())


def test_hierarchy(db, t):
    e = t["employees"]
    tree = nx.DiGraph([(m, i) for i, m in zip(e.employee_id, e.manager_id) if pd.notna(m)])
    leaf = int(e.employee_id.max())
    assert q.management_chain(db, leaf) == list(reversed(nx.shortest_path(tree, 1, leaf)))
    assert q.all_reports(db, 3) == sorted(nx.descendants(tree, 3))
    depth = nx.single_source_shortest_path_length(tree, 1)
    got = q.hierarchy_depths(db).set_index("employee_id").depth
    assert all(got[k] == v for k, v in depth.items())


def test_bom(db, t):
    items = t["items"].set_index("item_id")
    children = t["bom"].groupby("parent_item_id")

    def mass(i):
        own = items.unit_weight_kg[i]
        if i not in children.groups:
            return own
        g = children.get_group(i)
        return own + sum(qty * mass(c) for c, qty in zip(g.child_item_id, g.quantity))

    assert q.bom_total_mass(db, items.sku[5]) == pytest.approx(mass(5))


def test_paths_and_shortest_route(db, graph):
    origin, target = 3, 9
    paths = q.simple_paths(db, origin, target, max_hops=5)
    expected = list(nx.all_simple_paths(graph, origin, target, cutoff=5))
    assert len(paths) == len(expected)
    assert paths.usd.is_monotonic_increasing
    best = min(sum(graph[a][b]["km"] for a, b in zip(p, p[1:])) for p in expected)
    assert q.shortest_route_km(db, origin, target, max_hops=5) == pytest.approx(best)


def test_reachability_under_failure(db, graph):
    for blocked in [4, 50, 77]:
        g = graph.copy(); g.remove_node(blocked)
        for origin, target in [(3, 9), (10, 60), (90, 5)]:
            assert q.reachable_avoiding(db, origin, target, blocked) == nx.has_path(g, origin, target)


def test_cycles(db, graph):
    on_cycle = sorted({n for c in nx.simple_cycles(graph, length_bound=3) for n in c})
    assert q.nodes_on_short_cycles(db, 3) == on_cycle


def test_stock_within_hops(db, t, graph):
    ni = t["node_inventory"].merge(t["items"], on="item_id")
    sku = ni.sku.iloc[0]
    held = ni[ni.sku == sku]
    seeds = held[held.quantity > 0].node_id
    near = set()
    for s in seeds:
        near |= set(nx.single_source_shortest_path_length(graph, s, cutoff=2))
    assert q.stock_within_hops(db, sku, 2) == held[held.node_id.isin(near)].quantity.sum()
