"""Run the frozen harness on the held-out set ONCE and record the result.

    python eval/run_holdout.py            # first and only real run (refuses if already recorded)
    python eval/run_holdout.py --verify   # recompute and check it matches the recorded run

The held-out set uses a different seed AND a different template pool (pool B:
new names, phrasings, document layouts and answer styles) written after the
scoring rules were frozen (see eval/FROZEN.txt). Whatever the first run says
is what gets reported, even if it is worse than dev.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evalharness.experiment import rules_fingerprint, run_experiment  # noqa: E402
from evalharness.golden import load_golden  # noqa: E402

OUT = ROOT / "eval" / "holdout_first_run.json"
FROZEN = ROOT / "eval" / "FROZEN.txt"


def frozen_hash() -> str:
    for line in FROZEN.read_text(encoding="utf-8").splitlines():
        if line.startswith("sha256:"):
            return line.split(":", 1)[1].strip()
    raise RuntimeError("no sha256 line in eval/FROZEN.txt")


def compute() -> dict:
    items = load_golden(ROOT / "data" / "holdout_golden.jsonl")
    result = run_experiment(items, pool="B")
    result["split"] = "holdout"
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--verify", action="store_true")
    args = p.parse_args(argv)

    if rules_fingerprint() != frozen_hash():
        print("Scoring rules differ from the frozen version in eval/FROZEN.txt - refusing.", file=sys.stderr)
        return 1

    if args.verify:
        recorded = json.loads(OUT.read_text(encoding="utf-8"))
        fresh = compute()
        same = all(recorded[k] == fresh[k] for k in ("detection", "showcase", "misses", "rules_sha256"))
        print("held-out result reproduces exactly" if same else "MISMATCH with recorded held-out run")
        return 0 if same else 1

    if OUT.exists():
        print(f"{OUT.relative_to(ROOT)} already exists - the held-out set is run once. "
              f"Use --verify to reproduce it.", file=sys.stderr)
        return 1

    result = compute()
    result["recorded_at_utc"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    d = result["detection"]
    print(f"HELD-OUT (first run): {result['n_items']} items | detection {d['detection_rate']:.1%} "
          f"({d['detected']}/{d['n_flawed']}) | false alarms {d['false_alarm_rate']:.1%} "
          f"({d['false_alarms']}/{d['n_clean']}) | precision {d['precision']:.1%}")
    for flaw, m in d["by_flaw"].items():
        print(f"  {flaw:22s} {m['detected']:4d}/{m['n']:<4d} {m['detection_rate']:.1%}")
    for cat, m in d["false_alarm_by_category"].items():
        print(f"  false alarms {cat:12s} {m['false_alarms']:4d}/{m['n_clean']:<5d} {m['false_alarm_rate']:.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
