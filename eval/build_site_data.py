"""Build docs/report_data.js (the data behind index.html) from the recorded results.

The web page shows nothing that is not in eval/dev_results.json or
eval/holdout_first_run.json.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def slim(result: dict) -> dict:
    rows = []
    for r in result["sample_rows"]:
        rows.append({
            "item_id": r["item_id"], "category": r["category"], "answer": r["answer"],
            "passed": r["passed"], "planted_flaw": r["planted_flaw"],
            "failed": [c["reason"] for c in r["checks"] if not c["passed"]],
        })
    misses = [{
        "kind": m["kind"], "model": m["model"], "item_id": m["item_id"], "category": m["category"],
        "planted_flaw": m["planted_flaw"], "answer": m["answer"],
        "failed": [c["reason"] for c in m["failed_checks"]],
    } for m in result["misses"]]
    return {
        "n_items": result["n_items"],
        "detection": result["detection"],
        "showcase": result["showcase"],
        "rows": rows,
        "misses": misses,
    }


def main() -> None:
    dev = json.loads((ROOT / "eval" / "dev_results.json").read_text(encoding="utf-8"))
    hold = json.loads((ROOT / "eval" / "holdout_first_run.json").read_text(encoding="utf-8"))
    data = {
        "rules_sha256": hold["rules_sha256"],
        "holdout_recorded_at": hold["recorded_at_utc"],
        "dev": slim(dev),
        "holdout": slim(hold),
    }
    out = ROOT / "docs" / "report_data.js"
    out.write_text("window.REPORT = " + json.dumps(data, separators=(",", ":")) + ";\n",
                   encoding="utf-8", newline="\n")
    print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
