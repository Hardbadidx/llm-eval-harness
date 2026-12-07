"""Deterministic checks that score one model answer against one golden item.

Every check is a pure function: same answer + same spec -> same verdict.
No model calls, no randomness, no network. That is what makes the harness
reproducible and cheap enough to run in CI on every commit.

Check types
-----------
exact_match  : answer equals the expected text after light normalisation
regex        : answer matches a regular expression (search or full match);
               with "negate": true it is a forbidden-content check instead
numeric      : the number in the answer is within a tolerance of the expected value
json_schema  : the answer contains a JSON object that is valid against a JSON Schema
json_fields  : the JSON object's fields equal the expected values
citation     : the answer cites at least one supporting document, and every
               cited document actually exists in the provided context
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from typing import Any, Callable

import jsonschema


@dataclass(frozen=True)
class CheckResult:
    check: str
    passed: bool
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------
# Normalisation helpers
# --------------------------------------------------------------------------
_MARKDOWN = re.compile(r"(\*\*|__|`)")
_PREFIX = re.compile(
    r"^\s*(?:final\s+answer|answer|the\s+answer\s+is|result)\s*[:\-–—]?\s*",
    re.IGNORECASE,
)
_QUOTES = "\"'“”‘’"
_TRAILING = ".!;,"
_CITATION_TAG = re.compile(r"\[\s*(?:doc|source)[\s_:\-]*(\d+)\s*\]", re.IGNORECASE)


def extract_answer(text: str) -> str:
    """Strip presentation noise but keep the answer's case.

    Removes markdown emphasis, a leading "Answer:" / "Final answer:" /
    "The answer is" label, surrounding quotes, trailing punctuation and
    extra whitespace.
    """
    s = _MARKDOWN.sub("", text or "").strip()
    # strip repeated labels such as "Final answer: Answer: X"
    for _ in range(3):
        new = _PREFIX.sub("", s, count=1)
        if new == s:
            break
        s = new
    s = s.strip().strip(_QUOTES).strip()
    s = s.rstrip(_TRAILING).strip().strip(_QUOTES).strip()
    return re.sub(r"\s+", " ", s)


def normalize_text(text: str) -> str:
    """extract_answer + case folding; used for exact-match comparison."""
    return extract_answer(text).casefold()


_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")


def extract_number(text: str) -> float | None:
    """Return the number in the answer (the last one if there are several).

    Handles thousands separators and currency symbols: "$1,234.50" -> 1234.5.
    """
    matches = _NUMBER.findall(text or "")
    if not matches:
        return None
    raw = matches[-1].replace(",", "")
    try:
        return float(raw)
    except ValueError:
        return None


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_json(text: str) -> tuple[Any, str | None]:
    """Find the JSON object in an answer.

    Tries, in order: the text inside a ```json fence, the whole text, and the
    span from the first "{" to the last "}". Returns (obj, None) on success or
    (None, error message) on failure.
    """
    candidates = []
    fence = _FENCE.search(text or "")
    if fence:
        candidates.append(fence.group(1))
    candidates.append(text or "")
    start, end = (text or "").find("{"), (text or "").rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    last_err = "no JSON object found"
    for cand in candidates:
        try:
            return json.loads(cand.strip()), None
        except (json.JSONDecodeError, ValueError) as exc:
            last_err = f"JSON parse error: {exc.msg} (line {exc.lineno}, col {exc.colno})" if isinstance(exc, json.JSONDecodeError) else str(exc)
    return None, last_err


def extract_citations(text: str) -> list[str]:
    """Return cited document ids in order of first appearance, e.g. ["doc2"]."""
    seen: list[str] = []
    for num in _CITATION_TAG.findall(text or ""):
        doc_id = f"doc{int(num)}"
        if doc_id not in seen:
            seen.append(doc_id)
    return seen


def strip_citations(text: str) -> str:
    return _CITATION_TAG.sub("", text or "").strip()


# --------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------
def check_exact_match(answer: str, spec: dict, item: dict) -> CheckResult:
    expected = spec["expected"]
    got = normalize_text(strip_citations(answer))
    want = normalize_text(str(expected))
    if got == want:
        return CheckResult("exact_match", True, "matches expected answer")
    return CheckResult("exact_match", False, f"expected {want!r}, got {got[:80]!r}")


def check_regex(answer: str, spec: dict, item: dict) -> CheckResult:
    flags = re.IGNORECASE if spec.get("ignore_case", False) else 0
    target = extract_answer(strip_citations(answer)) if spec.get("on", "answer") == "answer" else (answer or "")
    pattern = re.compile(spec["pattern"], flags)
    mode = spec.get("mode", "search")
    found = bool(pattern.fullmatch(target) if mode == "fullmatch" else pattern.search(target))
    if spec.get("negate", False):
        # forbidden content: pass only if the pattern does NOT occur
        if found:
            return CheckResult("regex", False, f"forbidden /{spec['pattern']}/ found in {target[:80]!r}")
        return CheckResult("regex", True, f"forbidden /{spec['pattern']}/ absent")
    if found:
        return CheckResult("regex", True, f"{mode} /{spec['pattern']}/ ok")
    return CheckResult("regex", False, f"no {mode} for /{spec['pattern']}/ in {target[:80]!r}")


def check_numeric(answer: str, spec: dict, item: dict) -> CheckResult:
    expected = float(spec["expected"])
    abs_tol = float(spec.get("abs_tol", 0.01))
    rel_tol = float(spec.get("rel_tol", 0.0))
    got = extract_number(strip_citations(answer))
    if got is None:
        return CheckResult("numeric", False, "no number found in answer")
    if math.isclose(got, expected, abs_tol=abs_tol, rel_tol=rel_tol):
        return CheckResult("numeric", True, f"{got} within tolerance of {expected}")
    return CheckResult("numeric", False, f"expected {expected}, got {got}")


def check_json_schema(answer: str, spec: dict, item: dict) -> CheckResult:
    obj, err = extract_json(answer)
    if err:
        return CheckResult("json_schema", False, err)
    validator = jsonschema.Draft202012Validator(spec["schema"])
    errors = sorted(validator.iter_errors(obj), key=lambda e: list(e.path))
    if errors:
        e = errors[0]
        where = "/".join(str(p) for p in e.path) or "(root)"
        return CheckResult("json_schema", False, f"schema error at {where}: {e.message[:100]}")
    return CheckResult("json_schema", True, "valid against schema")


def _field_equal(got: Any, want: Any) -> bool:
    if isinstance(want, (int, float)) and not isinstance(want, bool):
        return isinstance(got, (int, float)) and not isinstance(got, bool) and math.isclose(got, want, abs_tol=0.005)
    if isinstance(want, str):
        return isinstance(got, str) and got.strip().casefold() == want.strip().casefold()
    return got == want


def check_json_fields(answer: str, spec: dict, item: dict) -> CheckResult:
    obj, err = extract_json(answer)
    if err:
        return CheckResult("json_fields", False, err)
    if not isinstance(obj, dict):
        return CheckResult("json_fields", False, "JSON is not an object")
    wrong = [k for k, v in spec["expected"].items() if not _field_equal(obj.get(k), v)]
    if wrong:
        k = wrong[0]
        return CheckResult("json_fields", False, f"{len(wrong)} wrong field(s); {k}: expected {spec['expected'][k]!r}, got {obj.get(k)!r}")
    return CheckResult("json_fields", True, "all fields match")


def check_citation(answer: str, spec: dict, item: dict) -> CheckResult:
    cited = extract_citations(answer)
    valid = spec.get("valid") or [d["id"] for d in item.get("context", [])]
    supporting = spec["required_any"]
    if not cited:
        return CheckResult("citation", False, "no citation found")
    fabricated = [c for c in cited if c not in valid]
    if fabricated:
        return CheckResult("citation", False, f"cites non-existent document(s): {', '.join(fabricated)}")
    if not any(c in supporting for c in cited):
        return CheckResult("citation", False, f"cites {', '.join(cited)} but the answer is in {', '.join(supporting)}")
    return CheckResult("citation", True, f"cites {', '.join(cited)}")


CHECKS: dict[str, Callable[[str, dict, dict], CheckResult]] = {
    "exact_match": check_exact_match,
    "regex": check_regex,
    "numeric": check_numeric,
    "json_schema": check_json_schema,
    "json_fields": check_json_fields,
    "citation": check_citation,
}


def run_check(answer: str, spec: dict, item: dict | None = None) -> CheckResult:
    try:
        fn = CHECKS[spec["type"]]
    except KeyError as exc:
        raise ValueError(f"unknown check type: {spec.get('type')!r}") from exc
    return fn(answer, spec, item or {})


def score_item(answer: str, item: dict) -> tuple[bool, list[CheckResult]]:
    """Run every check on the item. The answer passes only if all checks pass."""
    results = [run_check(answer, spec, item) for spec in item["checks"]]
    return all(r.passed for r in results), results
