"""Run the experiment on the dev set and write eval/dev_results.json.

The dev set is the one the harness rules were developed against, so its
numbers are optimistic by construction. See run_holdout.py for the honest test.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evalharness.experiment import run_experiment  # noqa: E402
from evalharness.golden import load_golden  # noqa: E402


def main() -> dict:
    items = load_golden(ROOT / "data" / "dev_golden.jsonl")
    result = run_experiment(items, pool="A")
    result["split"] = "dev"
    out = ROOT / "eval" / "dev_results.json"
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    d = result["detection"]
    print(f"dev: {result['n_items']} items | detection {d['detection_rate']:.1%} "
          f"({d['detected']}/{d['n_flawed']}) | false alarms {d['false_alarm_rate']:.1%} "
          f"({d['false_alarms']}/{d['n_clean']})")
    for flaw, m in d["by_flaw"].items():
        print(f"  {flaw:22s} {m['detected']:4d}/{m['n']:<4d} {m['detection_rate']:.1%}")
    return result


if __name__ == "__main__":
    main()
