"""Compare fixed and group-sequential A/B testing on seeded simulations."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, norm, t


def pvalue(control, treatment, binary):
    n0, n1 = len(control), len(treatment)
    if min(n0, n1) < 2:
        return 1.0
    difference = treatment.mean() - control.mean()
    if binary:
        pooled = (control.sum() + treatment.sum()) / (n0 + n1)
        se2 = pooled * (1 - pooled) * (1 / n0 + 1 / n1)
        return float(2 * norm.sf(abs(difference) / np.sqrt(se2))) if se2 else 1.0
    variance0, variance1 = control.var(ddof=1) / n0, treatment.var(ddof=1) / n1
    se2 = variance0 + variance1
    if not se2:
        return 1.0
    df = se2**2 / (variance0**2 / (n0 - 1) + variance1**2 / (n1 - 1))
    return float(2 * t.sf(abs(difference) / np.sqrt(se2), df))


def decisions(look_pvalues, sizes, alpha=0.05):
    if not sizes or len(look_pvalues) != len(sizes) or not 0 < alpha < 1:
        raise ValueError("each look needs a sample size and 0 < alpha < 1")
    result = {"fixed": (look_pvalues[-1] <= alpha, sizes[-1])}
    for name, cutoff in (
        ("sequential_bonferroni", alpha / len(sizes)),
        ("sequential_unadjusted", alpha),
    ):
        first = next(
            (sample for value, sample in zip(look_pvalues, sizes, strict=True) if value <= cutoff),
            None,
        )
        result[name] = (first is not None, first if first is not None else sizes[-1])
    return result


def simulate(replicates, seed):
    if not 10 <= replicates <= 2000:
        raise ValueError("replicates must be in 10..2000")
    rng = np.random.default_rng(seed)
    sizes = [200, 400, 600, 800, 1000]
    report = {}
    for binary in (True, False):
        for alternative in (False, True):
            for treatment_share in (0.5, 0.6):
                totals = {}
                srm = []
                for _ in range(replicates):
                    assignment = rng.random(sizes[-1]) < treatment_share
                    if binary:
                        probability = 0.2 + assignment * (0.07 if alternative else 0)
                        values = (rng.random(sizes[-1]) < probability).astype(float)
                    else:
                        values = rng.normal(size=sizes[-1]) + assignment * (
                            0.18 if alternative else 0
                        )
                    sample_pvalues = []
                    for n in sizes:
                        treatment = assignment[:n]
                        sample_pvalues.append(
                            pvalue(values[:n][~treatment], values[:n][treatment], binary)
                        )
                    for method, outcome in decisions(sample_pvalues, sizes).items():
                        totals.setdefault(method, []).append(outcome)
                    srm.append(binomtest(int(assignment.sum()), sizes[-1], p=0.5).pvalue <= 0.01)
                key = f"{'binary' if binary else 'continuous'}_{'alt' if alternative else 'null'}"
                report[f"{key}_{treatment_share:g}"] = {
                    "rejection_measure": "power" if alternative else "false_positive_rate",
                    "treatment_share": treatment_share,
                    "srm_flag_rate": float(np.mean(srm)),
                    "methods": {
                        method: {
                            "rejection_rate": float(np.mean([value[0] for value in outcomes])),
                            "median_stopping_n": float(np.median([value[1] for value in outcomes])),
                            "mean_stopping_n": float(np.mean([value[1] for value in outcomes])),
                        }
                        for method, outcomes in totals.items()
                    },
                }
    return {"seed": seed, "replicates": replicates, "looks": sizes, "scenarios": report}


def plot(report, output):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    keys = list(report["scenarios"])
    methods = list(report["scenarios"][keys[0]]["methods"])
    figure, axis = plt.subplots(figsize=(11, 5))
    x = np.arange(len(keys))
    for i, method in enumerate(methods):
        rates = [report["scenarios"][key]["methods"][method]["rejection_rate"] for key in keys]
        axis.bar(x + (i - 1) * 0.25, rates, width=0.25, label=method)
    axis.set_xticks(x, keys, rotation=30, ha="right")
    axis.set_ylabel("Rejection rate")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--replicates", type=int, default=250)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = simulate(args.replicates, args.seed)
    args.output.with_suffix(".json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    plot(results, args.output.with_suffix(".png"))
