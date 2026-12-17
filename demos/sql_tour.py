"""A short tour of the SQL module on a freshly generated logistics database."""
import json
import tempfile
from pathlib import Path

from _style import RES
from dsalgo.datasets.logistics import build_logistics_db
from dsalgo.sql import queries as q


def main():
    db = str(build_logistics_db(Path(tempfile.mkdtemp()) / "logistics.db"))
    paths = q.simple_paths(db, 3, 9, max_hops=5)
    out = {
        "shortest_route_3_to_9_km": round(q.shortest_route_km(db, 3, 9, max_hops=5), 1),
        "simple_paths_3_to_9_within_5_hops": len(paths),
        "cheapest_path": paths.iloc[0][["path", "hops", "usd"]].to_dict(),
        "nodes_on_cycles_of_length_<=3": len(q.nodes_on_short_cycles(db, 3)),
        "reports_under_employee_3": len(q.all_reports(db, 3)),
        "management_chain_of_400": q.management_chain(db, 400),
        "deepest_level": int(q.hierarchy_depths(db).depth.max()),
        "never_shipped_items": len(q.never_shipped_items(db)),
        "top_carriers_by_freight": q.carrier_summary(db, 100).head(3).round(0).to_dict("records"),
    }
    json.dump(out, open(RES / "sql.json", "w"), indent=2, default=str)
    print(json.dumps(out, indent=1, default=str))
    print("\nCheapest five paths from node 3 to node 9:\n", paths.head().to_string(index=False))


if __name__ == "__main__":
    main()
