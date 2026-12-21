"""Postprocess development results without constructing a simulator or a model."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from .stitched_v2.report import atomic, csv_table, jsonl, paired


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def scores(root):
    for row in read_csv(root / "p2" / "scored" / "trials.csv"):
        for key in ("U", "N", "coverage", "plan_found", "selection_correct", "script_success",
                    "grounded_success", "false_shortcut", "infra_error"):
            row[key] = int(row[key])
        yield row


def comparison(root, other, arm, update, other_update):
    left = root / "p2"
    right = other / "p2"
    m1, m2 = (json.loads((p / "run.json").read_text()) for p in (left, right))
    permitted = {"sampler", "updates", "run_id", "config_digest"}
    if any(m1[k] != m2.get(k) for k in set(m1) - permitted):
        raise ValueError("paired runs differ outside replay schedule or optimization budget")
    expected1, expected2 = (json.loads((p / "analysis/expected.json").read_text()) for p in (left, right))
    if expected1 != expected2:
        raise ValueError("paired runs have different planned trial cohorts")
    rows = [dict(r, arm=label) for directory, u, label in ((root, update, "treatment"),
                                                         (other, other_update, "control"))
            for r in scores(directory) if r["arm"] == arm and r["U"] == u]
    return dict(arm=arm, left_sampler=m1["sampler"], right_sampler=m2["sampler"],
                left_U=update, right_U=other_update,
                **paired(rows, expected1, "treatment", "control"))


def figures(root, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    rows = list(scores(root))
    largest = max(r["U"] for r in rows if r["arm"] == "L")
    arms = ["V","G","R","T","L"]
    selected = {arm:[r for r in rows if r["arm"] == arm and r["U"] ==
                      (largest if arm in ("T","L") else 0)] for arm in arms}
    sample_count = len(selected["G"])
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    axes = [("coverage","Feasible seam in candidates"), ("plan_found","Full plan"),
            ("selection_correct","Correct seam"), ("grounded_success","Grounded success")]
    for arm in ("V", "G", "L"):
        ax.plot([label for _,label in axes], [sum(r[key] for r in selected[arm]) for key,_ in axes],
                marker="o", label=arm)
    ax.set_ylim(0,sample_count+3)
    ax.set_ylabel("Development trials")
    ax.legend()
    fig.savefig(output / "01_route_diagnostics.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.6), layout="constrained")
    budgets = sorted({r["U"] for r in rows if r["arm"] == "L"})
    for arm in ("T","L"):
        ax.plot(budgets, [100*sum(r["script_success"] for r in rows
                                if r["arm"] == arm and r["U"] == u)/sample_count for u in budgets],
                marker="s" if arm == "T" else "o", label=arm, linestyle="--" if arm == "T" else "-")
    ax.axhline(100*sum(r["script_success"] for r in selected["G"])/sample_count, color="gray",
               linestyle=":", label="G")
    ax.set_xlabel("Extra updates after two fresh updates")
    ax.set_ylabel("Script success (%)")
    ax.set_title("Two demos per trial")
    ax.legend()
    fig.savefig(output / "02_learning_updates.png", dpi=180)
    plt.close(fig)

    pair = next(r for r in read_csv(root/"p2/analysis/paired.csv")
                if int(r["U"])==largest and r["contrast"]=="L-G")
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    bars = ax.bar(["Both reach goal", "Only L", "Only G", "Neither"],
                  [int(pair[k]) for k in ("n11","n10","n01","n00")], color="#42687D")
    ax.bar_label(bars)
    lo, hi = json.loads(pair["CI"])
    ax.set_title(f"L − G: {float(pair['effect_pp']):+.1f} pp, layout bootstrap [{lo:.1f}, {hi:.1f}]")
    ax.set_ylabel("Paired development trials")
    ax.set_ylim(0,sample_count)
    fig.savefig(output / "03_paired_changes.png", dpi=180)
    plt.close(fig)

    fixed = list(read_csv(root / "p3/scored/fixed.csv"))
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    x, y = [], []
    for arm in ("W","TXT","O+","O-","G","L"):
        values = [int(r["action_correct"]) for r in fixed if r["arm"]==arm and r["action_correct"]!=""]
        x.append(f"{arm}\n(n={len(values)})")
        y.append(100*sum(values)/len(values))
    bars = ax.bar(x,y,color="#697F49")
    ax.bar_label(bars,fmt="%.0f%%")
    ax.set_ylim(0,112)
    ax.set_ylabel("Optimal action (%)")
    ax.set_title("Scripted controller on fixed prefixes")
    fig.savefig(output / "04_scripted_advice.png", dpi=180)
    plt.close(fig)

    groups = Counter()
    misses = Counter()
    probes = root / "p2/scored/probes.csv"
    if probes.exists():
        for row in read_csv(probes):
            if row["method"] != "binder" or row["arm"] in ("T","L") and int(row["U"]) != largest:
                continue
            k = row["arm"],row["horizon"],row["seen_bucket"]
            groups[k] += 1
            misses[k] += int(row["top1"])
    csv_table(output / "probes_summary.csv",
              [dict(arm=k[0], horizon=k[1], seen_bucket=k[2], n=n, top1=misses[k])
               for k,n in sorted(groups.items())])
    baseline = {r["pair_key"]:r for r in selected["G"]}
    cases = Counter()
    failure_rows = []
    for row in selected["L"]:
        g = baseline[row["pair_key"]]
        label = {(0,0):"both_failed", (0,1):"L_only_success", (1,0):"G_only_success"}.get(
            (g["script_success"],row["script_success"]))
        if label and cases[label] < 5:
            cases[label] += 1
            failure_rows.append(dict(category=label, layout_sha256=row["layout_sha256"],
                                     trial_id=row["trial_id"], G=g, L=row))
    for row in fixed:
        if (row["arm"] in ("G","L","O+") and row["sent"]=="1" and row["correct"]=="1"
                and row["action_correct"]=="0" and cases["script_rejected_correct_advice"] < 5):
            cases["script_rejected_correct_advice"] += 1
            failure_rows.append(dict(category="script_rejected_correct_advice", decision=row))
    jsonl(output / "selected_failures.jsonl", failure_rows)
    atomic(output / "case_counts.json", json.dumps(cases, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--left-u", type=int, default=64)
    parser.add_argument("--right-u", type=int, default=64)
    parser.add_argument("--arm", default="L")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.compare:
        csv_table(args.output, [comparison(args.run, args.compare, args.arm, args.left_u, args.right_u)])
    else:
        figures(args.run, args.output)


if __name__ == "__main__":
    main()
