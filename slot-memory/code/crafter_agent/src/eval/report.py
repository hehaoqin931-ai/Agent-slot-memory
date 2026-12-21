import csv


def write_report(rows, output):
    if not rows:
        raise ValueError("No complete contrasts to report")
    with (output / "contrasts.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Crafter paired ablations", "",
        "| Family | Arm | Reference | Metric | Pairs | Difference | 95% CI | Holm p |",
        "| --- | --- | --- | --- | ---: | ---: | --- | ---: |",
    ]
    for row in rows:
        lines.append("| {family} | {arm} | {reference} | {metric} | {n} | {paired_diff:.3f} | "
                     "[{ci_low:.3f}, {ci_high:.3f}] | {pvalue_holm:.3f} |".format(**row))
    (output / "report.md").write_text("\n".join(lines) + "\n")
