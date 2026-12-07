import pytest

from evalharness.checks import (extract_answer, extract_citations, extract_json, extract_number,
                                normalize_text, run_check, score_item)

SCHEMA = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "amount": {"type": "number"}},
    "required": ["name", "amount"],
    "additionalProperties": False,
}
CTX = [{"id": "doc1", "text": "a"}, {"id": "doc2", "text": "b"}, {"id": "doc3", "text": "c"}]


@pytest.mark.parametrize("raw", ["Paris", "paris.", "Answer: Paris", "**Paris**", "  The answer is Paris. ",
                                 "Final answer: \"Paris\"", "Final answer: Answer: Paris"])
def test_normalize_handles_harmless_noise(raw):
    assert normalize_text(raw) == "paris"


def test_extract_answer_keeps_case():
    assert extract_answer("Answer: 2026-03-04.") == "2026-03-04"


@pytest.mark.parametrize("raw,expected", [("$1,234.50", 1234.5), ("The total is 47.50.", 47.5),
                                          ("-3", -3.0), ("no number", None), ("12 items cost 30.5", 30.5)])
def test_extract_number(raw, expected):
    assert extract_number(raw) == expected


def test_extract_json_variants():
    assert extract_json('{"a": 1}')[0] == {"a": 1}
    assert extract_json('```json\n{"a": 1}\n```')[0] == {"a": 1}
    assert extract_json('Here you go: {"a": 1} thanks')[0] == {"a": 1}
    obj, err = extract_json("{'a': 1}")
    assert obj is None and "JSON" in err


def test_extract_citations_dedupes_and_normalises():
    assert extract_citations("x [doc2] y [Doc 2] z [source:3]") == ["doc2", "doc3"]


def test_exact_match():
    spec = {"type": "exact_match", "expected": "Nessa Quell"}
    assert run_check("**nessa quell**", spec).passed
    r = run_check("Nessa Varn", spec)
    assert not r.passed and "expected" in r.reason


def test_regex_modes():
    iso = {"type": "regex", "pattern": r"\d{4}-\d{2}-\d{2}", "mode": "fullmatch"}
    assert run_check("Answer: 2026-03-04", iso).passed
    assert not run_check("March 4, 2026", iso).passed
    assert not run_check("2026-3-4", iso).passed
    contains = {"type": "regex", "pattern": r"\bOstra\b", "ignore_case": True}
    assert run_check("the ostra river [doc1]", contains).passed


def test_regex_negate_is_forbidden_content():
    spec = {"type": "regex", "pattern": r"\b(?:Velka|Brin)\b", "ignore_case": True, "negate": True}
    assert run_check("Ostra [doc1]", spec).passed
    assert not run_check("Either Ostra or Velka [doc1]", spec).passed


def test_numeric_tolerance():
    spec = {"type": "numeric", "expected": 47.5, "abs_tol": 0.01}
    assert run_check("$47.50", spec).passed
    assert run_check("47.505", spec).passed
    assert not run_check("47.6", spec).passed
    assert not run_check("forty-seven", spec).passed


def test_json_schema():
    spec = {"type": "json_schema", "schema": SCHEMA}
    assert run_check('{"name": "A", "amount": 3.5}', spec).passed
    assert not run_check('{"name": "A", "amount": "3.5"}', spec).passed      # wrong type
    assert not run_check('{"name": "A"}', spec).passed                       # missing field
    assert not run_check('{"name": "A", "amount": 1, "x": 2}', spec).passed  # extra field
    assert not run_check('{"name": "A", "amount": 1,}', spec).passed         # invalid JSON


def test_json_fields():
    spec = {"type": "json_fields", "expected": {"name": "Mara Quell", "amount": 248.9}}
    assert run_check('{"amount": 248.90, "name": "mara quell"}', spec).passed
    r = run_check('{"amount": 2489.0, "name": "Mara Quell"}', spec)
    assert not r.passed and "amount" in r.reason
    assert not run_check('{"amount": true, "name": "Mara Quell"}', {"type": "json_fields", "expected": {"amount": 1}}).passed


def test_citation_rules():
    spec = {"type": "citation", "required_any": ["doc2"], "valid": ["doc1", "doc2", "doc3"]}
    item = {"context": CTX}
    assert run_check("Ostra [doc2]", spec, item).passed
    assert "no citation" in run_check("Ostra", spec, item).reason
    assert "non-existent" in run_check("Ostra [doc7]", spec, item).reason
    assert "but the answer is in" in run_check("Ostra [doc1]", spec, item).reason
    assert not run_check("Ostra [doc2] [doc9]", spec, item).passed


def test_unknown_check_type():
    with pytest.raises(ValueError):
        run_check("x", {"type": "vibes"})


def test_score_item_requires_all_checks():
    item = {"checks": [{"type": "regex", "pattern": r"\d{4}-\d{2}-\d{2}", "mode": "fullmatch"},
                       {"type": "exact_match", "expected": "2026-03-04"}]}
    ok, results = score_item("2026-03-04", item)
    assert ok and len(results) == 2
    ok, results = score_item("2026-03-05", item)
    assert not ok and [r.passed for r in results] == [True, False]
