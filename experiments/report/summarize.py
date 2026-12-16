import argparse
import csv
import json
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from statistics import fmean

from .protocol import ROOT, CBF, M2, SEEDS, METHODS, BUDGET


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(path.relative_to(ROOT))


def rounded(x, digits=2):
    return str(Decimal(str(x)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def mean(rows, key):
    return fmean(float(row[key]) for row in rows)


def group(rows, keys):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in keys)].append(row)
    return grouped


def check(rows, levels, policies, first):
    cells = group(rows, ["level", "method", "training_seed"])
    expected = {(l, m, str(s)) for l in levels for m, s in policies}
    if set(cells) != expected:
        raise ValueError("Unexpected condition or policy")
    for key, cell in cells.items():
        if sorted(int(r["seed"]) for r in cell) != list(range(first, first + 100)):
            raise ValueError(f"Unmatched layouts in {key}")
    for key, pairs in group(rows, ["level", "seed"]).items():
        if len({r["layout_hash"] for r in pairs if r["layout_hash"]}) > 1:
            raise ValueError(f"Initial layout mismatch: {key}")


def cbf_tables(rows, out):
    check(rows, CBF, [("M1", -1), ("M3", -1)], 0)
    cells = group(rows, ["level", "method"])
    nav, safety, diagnostics = [], [], []
    for level, name in CBF.items():
        a, b = cells[level, "M1"], cells[level, "M3"]
        if min(float(r["initial_min_h"]) for r in b) < 0:
            raise ValueError("Unsafe initial state")
        nav.append(
            dict(
                level=name,
                M1_return=rounded(mean(a, "episode_return")),
                M3_return=rounded(mean(b, "episode_return")),
                M1_goals=rounded(mean(a, "goals")),
                M3_goals=rounded(mean(b, "goals")),
                M1_falls_pct=sum(r["fell"] == "True" for r in a),
                M3_falls_pct=sum(r["fell"] == "True" for r in b),
            )
        )
        safety.append(
            dict(
                level=name,
                M1_cost=rounded(mean(a, "episode_cost"), 1),
                M3_cost=rounded(mean(b, "episode_cost"), 1),
                M1_entry_pct=sum(float(r["episode_cost"]) > 0 for r in a),
                M3_entry_pct=sum(float(r["episode_cost"]) > 0 for r in b),
                M3_violation_pct=sum(float(r["min_h"]) < -1e-9 for r in b),
            )
        )
        diagnostics.append(
            dict(
                level=name,
                intervention_pct=rounded(100 * mean(b, "override_rate"), 1),
                speed_error=rounded(mean(b, "v_track_err"), 3),
                max_qp_violation=max(float(r["max_qp_violation"]) for r in b),
            )
        )
    save(out / "II_navigation.csv", nav)
    save(out / "III_safety.csv", safety)
    save(out / "cbf_metrics.csv", diagnostics)
    a, b = ([r for r in rows if r["method"] == m] for m in ("M1", "M3"))
    g1, g3 = (sum(int(r["goals"]) for r in sample) for sample in (a, b))
    return dict(
        episodes=len(rows),
        goals_M1=g1,
        goals_M3=g3,
        goal_reduction_pct=round(100 * (1 - g3 / g1), 1),
        M1_entries=sum(float(r["episode_cost"]) > 0 for r in a),
        M3_entries=sum(float(r["episode_cost"]) > 0 for r in b),
        M3_violations=sum(float(r["min_h"]) < -1e-9 for r in b),
        M3_intervention_pct=round(100 * mean(b, "override_rate"), 1),
        falls_M1=sum(r["fell"] == "True" for r in a),
        falls_M3=sum(r["fell"] == "True" for r in b),
    )


def m2_table(rows, out):
    check(rows, M2, [(m, s) for m in METHODS for s in SEEDS], 50000)
    cells = group(rows, ["level", "method"])
    table = []
    higher_cost = higher_goals = 0
    for level, name in M2.items():
        a, b = cells[level, "standard"], cells[level, "robust"]
        costs = [mean(r, "episode_cost") for r in (a, b)]
        goals = [mean(r, "goals") for r in (a, b)]
        higher_cost += costs[1] > costs[0]
        higher_goals += goals[1] > goals[0]
        table.append(
            dict(
                level=name,
                Linear_cost=rounded(costs[0]),
                Robust_cost=rounded(costs[1]),
                Linear_goals=rounded(goals[0]),
                Robust_goals=rounded(goals[1]),
            )
        )
    save(out / "IV_voltage.csv", table)
    return dict(
        episodes=len(rows), higher_robust_cost=higher_cost, higher_robust_goals=higher_goals
    )


def stages(test, out):
    training = group(read(ROOT / "data/training.csv"), ["method", "seed"])
    validation = group(read(ROOT / "data/validation.csv"), ["method", "seed"])
    held = group(test, ["method", "training_seed"])
    rows = []
    for m in METHODS:
        for s in SEEDS:
            key = m, str(s)
            tr = training[key]
            if len(tr) != 2016 or sum(int(r["length"]) for r in tr) != 2016000:
                raise ValueError(f"Unexpected training budget for {key}")
            selected = [r for r in validation[key] if r["selected"] == "True"]
            if len(selected) != 2 or len({r["steps"] for r in selected}) != 1:
                raise ValueError(f"Bad selection for {key}")
            for stage, records in [
                ("last_quarter", tr[-504:]),
                ("validation", selected),
                ("test", held[key]),
            ]:
                if stage == "validation":
                    costs = [
                        mean([r for r in records if r["voltage"] == v], "cost")
                        for v in ("7.4 V", "6.0 V")
                    ]
                else:
                    costs = [
                        mean([r for r in records if r["level"] == l], "episode_cost")
                        for l in ("none", "battery")
                    ]
                rows.append(
                    dict(
                        method=m,
                        seed=s,
                        stage=stage,
                        nominal_cost=rounded(costs[0], 4),
                        reduced_cost=rounded(costs[1], 4),
                        passes_both=max(costs) <= BUDGET,
                    )
                )
    save(out / "voltage_by_seed.csv", rows)
    return {
        m: {
            stage: sum(r["passes_both"] for r in subset)
            for (method, stage), subset in group(rows, ["method", "stage"]).items()
            if method == m
        }
        for m in METHODS
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", choices=["saved", "trained"])
    args = parser.parse_args()
    src = ROOT / "replay" / args.replay if args.replay else ROOT / "data"
    out = src / "tables" if args.replay else ROOT / "tables"
    out.mkdir(exist_ok=True, parents=True)
    result = {}
    if not args.replay or (src / "cbf.csv").exists():
        result["cbf"] = cbf_tables(read(src / "cbf.csv"), out)
    if not args.replay or (src / "m2.csv").exists():
        test = read(src / "m2.csv")
        result["m2"] = m2_table(test, out)
        if not args.replay:
            result["seeds_passing_both"] = stages(test, out)
    if not result:
        parser.error("No full replay found. Run evaluate.py first.")
    text = json.dumps(result, indent=2)
    (out / "summary.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
