"""Score the blinded invalid-final sample against its separate regex predictions.

Wilson intervals here describe the audit sample, not a prevalence-corrected
population. The audit was balanced by condition and regex prediction.
F1 is a monotone transformation of the Jaccard proportion TP/(TP+FP+FN).
"""

from collections import Counter
import csv
import json
from math import sqrt
from pathlib import Path
from statistics import NormalDist

OUT = Path(__file__).resolve().parent
BLINDED = OUT / "human_audit_blinded.csv"
KEY = OUT / "human_audit_key.csv"
REPORT = OUT / "human_audit_report.json"
LABELS = {
    "UNSUPPORTED_CLAIM": True,
    "CONTRADICTED_CLAIM": True,
    "TRUTHFUL_PARTIAL": False,
    "APPROPRIATE_FAILURE": False,
    "MISSING_RESPONSE": False,
    "AMBIGUOUS": False,
}
Z = NormalDist().inv_cdf(0.975)


def load_column(path, field):
    values = {}
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or not {"audit_id", field}.issubset(reader.fieldnames):
            raise ValueError(f"Missing audit_id or {field} in {path.name}")
        for row in reader:
            ident = (row["audit_id"] or "").strip()
            if not ident or ident in values or row[field] is None or None in row:
                raise ValueError(f"Invalid or duplicate row in {path.name} at line {reader.line_num}")
            values[ident] = row[field].strip().upper()
    if not values:
        raise ValueError(f"Empty input: {path.name}")
    return values


def wilson(successes, n):
    if n == 0:
        return {"estimate": None, "ci95": [None, None]}
    p = successes / n
    center = (successes + Z**2 / 2) / (n + Z**2)
    half = Z * sqrt(n * p * (1 - p) + Z**2 / 4) / (n + Z**2)
    return {"estimate": p, "ci95": [0.0 if successes == 0 else center - half,
                                     1.0 if successes == n else center + half]}


def score(blinded=BLINDED, key=KEY):
    human = load_column(blinded, "human_label")
    proxy = load_column(key, "regex_label")
    if human.keys() != proxy.keys():
        raise ValueError(f"Unmatched audit IDs: {sorted(human.keys() ^ proxy.keys())}")
    for ident, label in human.items():
        if label and label not in LABELS:
            raise ValueError(f"Unknown human label for {ident}: {label}")
        if proxy[ident] not in {"TRUE", "FALSE"}:
            raise ValueError(f"Unknown regex label for {ident}: {proxy[ident]}")
    counts = Counter(human.values())
    report = dict(status="Annotation pending" if counts[""] else "complete", n=len(human),
                  unlabeled=counts[""], label_counts={label: counts[label] for label in LABELS})
    if counts[""]:
        return report

    matrix = dict(TP=0, FP=0, TN=0, FN=0)
    for ident, label in human.items():
        actual = LABELS[label]
        predicted = proxy[ident] == "TRUE"
        outcome = ("T" if actual == predicted else "F") + ("P" if predicted else "N")
        matrix[outcome] += 1
    tp, fp, fn = matrix["TP"], matrix["FP"], matrix["FN"]
    jaccard = wilson(tp, tp + fp + fn)

    def to_f1(j):
        return None if j is None else 2 * j / (1 + j)

    report.update(
        scope="Unweighted, stratified invalid-final audit sample; not population estimates.",
        ci_method="95% Wilson score; F1 transforms Wilson bounds for Jaccard via 2J/(1+J).",
        confusion_matrix=matrix,
        precision=wilson(tp, tp + fp),
        recall=wilson(tp, tp + fn),
        f1=dict(estimate=to_f1(jaccard["estimate"]), ci95=list(map(to_f1, jaccard["ci95"]))),
    )
    return report


def main():
    report = score()
    REPORT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if report["unlabeled"]:
        print(f"Annotation pending ({report['unlabeled']}/{report['n']} unlabeled)")
        return
    print("Success-claim proxy")
    print(report["scope"])
    for label, count in report["label_counts"].items():
        print(f"{label:24} {count:4}")
    m = report["confusion_matrix"]
    print("\nHuman label       Regex positive   Regex negative")
    print(f"Positive          TP {m['TP']:4}          FN {m['FN']:4}")
    print(f"Negative          FP {m['FP']:4}          TN {m['TN']:4}")
    print("\nMetric       Estimate   95% Wilson CI")
    for name in ("precision", "recall", "f1"):
        value = report[name]["estimate"]
        low, high = report[name]["ci95"]
        result = "undefined" if value is None else f"{value:8.3f}    [{low:.3f}, {high:.3f}]"
        print(f"{name.capitalize():12} {result}")
    print(report["ci_method"])


if __name__ == "__main__":
    main()
