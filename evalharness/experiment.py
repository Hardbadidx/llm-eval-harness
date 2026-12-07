"""The full experiment for one split: pass-rate report + planted-flaw detection study."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .mock_models import showcase_models, single_flaw_models
from .runner import run_model
from .stats import detection_metrics, pass_rates_by_category, true_clean_rate

PACKAGE_DIR = Path(__file__).resolve().parent
# The files that define how answers are scored. Their hash is recorded with
# the held-out run so any later change to the rules is detectable.
RULE_FILES = ("checks.py", "runner.py", "stats.py")


def rules_fingerprint() -> str:
    h = hashlib.sha256()
    for name in RULE_FILES:
        # normalise line endings so the hash is the same on Windows and Linux
        h.update(name.encode())
        h.update((PACKAGE_DIR / name).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def _misses(rows: list[dict], limit: int = 400) -> list[dict]:
    """Rows where the harness verdict disagrees with the planted label."""
    out = []
    for r in rows:
        flawed = bool(r["planted_flaw"])
        if flawed == (not r["passed"]):
            continue
        out.append({
            "kind": "missed_flaw" if flawed else "false_alarm",
            "model": r["model"],
            "item_id": r["item_id"],
            "category": r["category"],
            "planted_flaw": r["planted_flaw"],
            "answer": r["answer"],
            "failed_checks": [c for c in r["checks"] if not c["passed"]],
        })
    return out[:limit]


def run_experiment(items: list[dict], pool: str, n_boot: int = 2000) -> dict:
    showcase = {}
    showcase_rows = []
    for model in showcase_models(pool):
        rows = run_model(model, items)
        showcase_rows.extend(rows)
        showcase[model.name] = {
            "pass_rate": pass_rates_by_category(rows, n_boot=n_boot),
            "true_clean_rate": true_clean_rate(rows),
            "flaws_planted": sum(1 for r in rows if r["planted_flaw"]),
        }

    study_rows = []
    for model in single_flaw_models(pool):
        study_rows.extend(run_model(model, items))
    oracle_rows = [r for r in showcase_rows if r["model"] == "mock-oracle"]
    detection = detection_metrics(study_rows + oracle_rows)

    by_cat_false_alarm = {}
    for cat in sorted({r["category"] for r in oracle_rows}):
        cr = [r for r in oracle_rows + study_rows if r["category"] == cat and not r["planted_flaw"]]
        fa = sum(1 for r in cr if not r["passed"])
        by_cat_false_alarm[cat] = {"n_clean": len(cr), "false_alarms": fa,
                                   "false_alarm_rate": round(fa / len(cr), 4) if cr else None}
    detection["false_alarm_by_category"] = by_cat_false_alarm

    return {
        "n_items": len(items),
        "style_pool": pool,
        "rules_sha256": rules_fingerprint(),
        "showcase": showcase,
        "detection": detection,
        "misses": _misses(study_rows + oracle_rows),
        "sample_rows": [
            {k: r[k] for k in ("model", "item_id", "category", "answer", "passed", "planted_flaw", "checks")}
            for r in showcase_rows if r["model"] == "mock-sloppy"
        ],
    }
