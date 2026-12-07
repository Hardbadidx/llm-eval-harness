"""Statistics: bootstrap confidence intervals and flaw-detection metrics."""
from __future__ import annotations

import random
from collections import defaultdict


def bootstrap_ci(values: list[float], n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = 12345) -> tuple[float, float, float]:
    """Mean and percentile bootstrap (1 - alpha) confidence interval.

    Resamples the items with replacement ``n_boot`` times and takes the
    alpha/2 and 1 - alpha/2 percentiles of the resampled means.
    Returns (mean, low, high). Deterministic for a given seed.
    """
    n = len(values)
    if n == 0:
        raise ValueError("bootstrap_ci needs at least one value")
    mean = sum(values) / n
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        total = 0.0
        for _ in range(n):
            total += values[int(rng.random() * n)]
        means.append(total / n)
    means.sort()
    lo_idx = int((alpha / 2) * n_boot)
    hi_idx = min(n_boot - 1, int((1 - alpha / 2) * n_boot) - 1)
    return round(mean, 4), round(means[lo_idx], 4), round(means[hi_idx], 4)


def pass_rates_by_category(rows: list[dict], n_boot: int = 2000, seed: int = 12345) -> dict:
    """Per-category and overall pass rate with bootstrap CIs."""
    groups: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        groups[r["category"]].append(1.0 if r["passed"] else 0.0)
        groups["ALL"].append(1.0 if r["passed"] else 0.0)
    out = {}
    for cat in sorted(groups, key=lambda c: (c == "ALL", c)):
        mean, lo, hi = bootstrap_ci(groups[cat], n_boot=n_boot, seed=seed)
        out[cat] = {"n": len(groups[cat]), "pass_rate": mean, "ci_low": lo, "ci_high": hi}
    return out


def true_clean_rate(rows: list[dict]) -> dict:
    """Share of answers that were NOT given a planted flaw (the 'truth')."""
    groups: dict[str, list[int]] = defaultdict(list)
    for r in rows:
        clean = 0 if r.get("planted_flaw") else 1
        groups[r["category"]].append(clean)
        groups["ALL"].append(clean)
    return {c: round(sum(v) / len(v), 4) for c, v in groups.items()}


def detection_metrics(rows: list[dict]) -> dict:
    """How well the harness's verdicts agree with the planted-flaw labels.

    * detection rate (recall)   = flawed answers the harness failed / flawed answers
    * false-alarm rate          = clean answers the harness failed / clean answers
    * precision                 = flawed among everything the harness failed
    """
    flawed = [r for r in rows if r.get("planted_flaw")]
    clean = [r for r in rows if not r.get("planted_flaw")]
    caught = sum(1 for r in flawed if not r["passed"])
    false_alarms = sum(1 for r in clean if not r["passed"])
    flagged = caught + false_alarms
    by_flaw: dict[str, dict] = {}
    for flaw in sorted({r["planted_flaw"] for r in flawed}):
        fr = [r for r in flawed if r["planted_flaw"] == flaw]
        c = sum(1 for r in fr if not r["passed"])
        by_flaw[flaw] = {"n": len(fr), "detected": c, "detection_rate": round(c / len(fr), 4)}
    return {
        "n_flawed": len(flawed),
        "n_clean": len(clean),
        "detected": caught,
        "false_alarms": false_alarms,
        "detection_rate": round(caught / len(flawed), 4) if flawed else None,
        "false_alarm_rate": round(false_alarms / len(clean), 4) if clean else None,
        "precision": round(caught / flagged, 4) if flagged else None,
        "by_flaw": by_flaw,
    }
