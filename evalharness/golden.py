"""Load and validate golden-set files (JSON Lines, one test item per line)."""
from __future__ import annotations

import json
from pathlib import Path

from .checks import CHECKS

CATEGORIES = ("factual_qa", "numeric", "extraction", "cited_qa", "format")
REQUIRED_KEYS = ("id", "category", "question", "checks")


class GoldenSetError(ValueError):
    pass


def validate_item(item: dict) -> None:
    missing = [k for k in REQUIRED_KEYS if k not in item]
    if missing:
        raise GoldenSetError(f"item {item.get('id', '?')}: missing keys {missing}")
    if not item["checks"]:
        raise GoldenSetError(f"item {item['id']}: needs at least one check")
    for spec in item["checks"]:
        if spec.get("type") not in CHECKS:
            raise GoldenSetError(f"item {item['id']}: unknown check type {spec.get('type')!r}")


def load_golden(path: str | Path) -> list[dict]:
    items, seen = [], set()
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise GoldenSetError(f"{path}:{line_no}: invalid JSON ({exc.msg})") from exc
            validate_item(item)
            if item["id"] in seen:
                raise GoldenSetError(f"{path}:{line_no}: duplicate id {item['id']}")
            seen.add(item["id"])
            items.append(item)
    return items


def write_golden(items: list[dict], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for item in items:
            validate_item(item)
            fh.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")
