"""Run a model over a golden set and score every answer."""
from __future__ import annotations

from .checks import score_item


def run_model(model, items: list[dict]) -> list[dict]:
    """Ask ``model`` every item and score each answer with the item's checks.

    Returns one row per item. If the model is a mock with planted flaws, the
    row also records which flaw (if any) was planted, so the harness's own
    verdicts can be checked against the truth.
    """
    planted = getattr(model, "planted", None)
    rows = []
    for item in items:
        answer = model.generate(item)
        passed, results = score_item(answer, item)
        rows.append({
            "model": model.name,
            "item_id": item["id"],
            "category": item["category"],
            "answer": answer,
            "passed": passed,
            "checks": [r.to_dict() for r in results],
            "planted_flaw": (planted or {}).get(item["id"]),
        })
    return rows
