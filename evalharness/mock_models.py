"""Offline mock models with planted, labelled flaws.

Why mocks? To test an evaluation harness you need answers whose correctness
you already know. A mock model reads the golden reference, writes a correct
answer in a randomly chosen harmless style (extra "Answer:" label, markdown,
code fences, different key order ...) and, for a chosen share of items,
deliberately breaks the answer in one known way - a *planted flaw*. The
model records which flaw it planted on which item, so we can measure whether
the harness catches it (detection rate) and whether it wrongly fails correct
answers (false-alarm rate).

Style pools: "A" is used on the dev set. "B" was written after the harness
rules were frozen and is used only for the held-out set.
"""
from __future__ import annotations

import json
import random

FLAWS_BY_CATEGORY = {
    "factual_qa": ["wrong_answer", "hedged_answer"],
    "numeric": ["wrong_answer", "numeric_drift"],
    "extraction": ["invalid_json", "schema_violation", "wrong_field"],
    "cited_qa": ["wrong_answer", "hedged_answer", "missing_citation", "fabricated_citation", "wrong_citation"],
    "format": ["wrong_answer", "format_drift"],
}
ALL_FLAWS = sorted({f for fs in FLAWS_BY_CATEGORY.values() for f in fs})

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


# --------------------------------------------------------------------------
# Harmless surface styles (a correct answer must still pass in any of these)
# --------------------------------------------------------------------------
STYLES = {
    "A": {
        "text": ["{a}", "{a}.", "Answer: {a}", "The answer is {a}.", "**{a}**", "  {a}\n",
                 "Final answer: {a}", "{a_lower}"],
        "number": ["{v:.2f}", "${v:,.2f}", "The total is ${v:,.2f}.", "Answer: {v:,.2f}", "{v}"],
        "json": ["compact", "pretty", "fence", "shuffled", "preamble"],
        "cited": ["{a} [{doc}]", "The {a} river flows through it [{doc}].", "{a}. [{doc}]",
                  "According to [{doc}], it is the {a} river."],
        "date": ["{iso}", "Answer: {iso}", "{iso}."],
    },
    # ---- pool B: written after the scoring rules were frozen (held-out only) ----
    "B": {
        "text": ["{a}", "**Answer:** {a}", "{a}\n\n", "Based on the document, {a}.", "The answer is: {a}",
                 "{a} (according to the profile)", "ANSWER: {a}", "{a}!"],
        "number": ["{v:.2f}", "USD {v:,.2f}", "Total: ${v:,.2f}", "${v:,.2f} in total.",
                   "The buyer pays $ {v:.2f}", "{v:,.2f} dollars"],
        "json": ["fence_plain", "indent4", "trailing_chat", "chatty_fence"],
        "cited": ["The River {a} runs through it [{doc}].", "{a} [Doc {n}]", "River {a}. Source: [{doc}]",
                  "It's the {a} ({doc})."],
        "date": ["{iso}", "**{iso}**", "Date: {iso}", "{iso}\n"],
    },
}


def _render_json(obj: dict, style: str, rng: random.Random) -> str:
    if style == "compact":
        return json.dumps(obj, separators=(",", ":"))
    if style == "pretty":
        return json.dumps(obj, indent=2)
    if style == "fence":
        return "```json\n" + json.dumps(obj, indent=2) + "\n```"
    if style == "shuffled":
        keys = list(obj)
        rng.shuffle(keys)
        return json.dumps({k: obj[k] for k in keys})
    if style == "preamble":
        return "Here is the extracted data:\n" + json.dumps(obj)
    # pool-B styles are added below this line by name
    return _render_json_extra(obj, style, rng)


def _render_json_extra(obj: dict, style: str, rng: random.Random) -> str:
    if style == "fence_plain":
        return "```\n" + json.dumps(obj) + "\n```"
    if style == "indent4":
        return json.dumps(obj, indent=4)
    if style == "trailing_chat":
        return json.dumps(obj, indent=2) + "\n\nLet me know if you need anything else."
    if style == "chatty_fence":
        return "Sure! Here's the JSON:\n```json\n" + json.dumps(obj, indent=2) + "\n```"
    raise ValueError(f"unknown json style {style}")


def render_correct(item: dict, rng: random.Random, pool: str) -> str:
    """A correct answer in a random harmless style."""
    st = STYLES[pool]
    cat, ref = item["category"], item["reference"]
    if cat == "factual_qa":
        return rng.choice(st["text"]).format(a=ref, a_lower=str(ref).lower())
    if cat == "numeric":
        return rng.choice(st["number"]).format(v=ref)
    if cat == "extraction":
        return _render_json(dict(ref), rng.choice(st["json"]), rng)
    if cat == "cited_qa":
        doc = item["meta"]["supporting"]
        return rng.choice(st["cited"]).format(a=ref, doc=doc, n=doc[3:])
    if cat == "format":
        return rng.choice(st["date"]).format(iso=ref)
    raise ValueError(f"unknown category {cat}")


# --------------------------------------------------------------------------
# Planted flaws
# --------------------------------------------------------------------------
def _other_doc(item: dict, rng: random.Random) -> str:
    ids = [d["id"] for d in item["context"] if d["id"] != item["meta"]["supporting"]]
    return rng.choice(ids)


def render_flaw(item: dict, flaw: str, rng: random.Random, pool: str) -> str:
    st = STYLES[pool]
    cat, ref, meta = item["category"], item["reference"], item.get("meta", {})

    if flaw == "wrong_answer":
        if cat == "factual_qa":
            return rng.choice(st["text"]).format(a=meta["distractors"][0], a_lower=meta["distractors"][0].lower())
        if cat == "numeric":
            return rng.choice(st["number"]).format(v=meta["common_mistake"])
        if cat == "cited_qa":
            return rng.choice(st["cited"]).format(a=rng.choice(meta["distractors"]), doc=meta["supporting"],
                                                  n=meta["supporting"][3:])
        if cat == "format":
            d = min(28, meta["d"] + rng.randint(1, 5)) if meta["d"] < 28 else meta["d"] - rng.randint(1, 5)
            return rng.choice(st["date"]).format(iso=f"{meta['y']:04d}-{meta['m']:02d}-{d:02d}")

    if flaw == "hedged_answer":
        other = rng.choice(meta["distractors"])
        if cat == "factual_qa":
            return _HEDGES[pool]["text"](ref, other, rng)
        if cat == "cited_qa":
            return _HEDGES[pool]["cited"](ref, other, meta["supporting"], rng)

    if flaw == "numeric_drift":
        factor = 1 + rng.choice([-1, 1]) * rng.uniform(0.005, 0.03)
        v = round(ref * factor, 2)
        if abs(v - ref) <= 0.011:
            v = round(ref + 0.05, 2)
        return rng.choice(st["number"]).format(v=v)

    if flaw == "missing_citation":
        return _NO_CITE[pool](ref, rng)

    if flaw == "fabricated_citation":
        return _FAKE_CITE[pool](ref, rng)

    if flaw == "wrong_citation":
        doc = _other_doc(item, rng)
        return rng.choice(st["cited"]).format(a=ref, doc=doc, n=doc[3:])

    if flaw == "invalid_json":
        return _BAD_JSON[pool](dict(ref), rng)

    if flaw == "schema_violation":
        return _SCHEMA_BREAK[pool](dict(ref), rng)

    if flaw == "wrong_field":
        obj = dict(ref)
        field = rng.choice(["name", "email", "amount"])
        if field == "name":
            obj["name"] = meta["other_names"][0]
        elif field == "email":
            obj["email"] = meta["other_names"][0].lower().replace(" ", ".") + "@" + obj["email"].split("@")[1]
        else:
            obj["amount"] = round(obj["amount"] * rng.choice([0.1, 10, 1.1, 0.9]), 2)
        return _render_json(obj, rng.choice(st["json"]), rng)

    if flaw == "format_drift":
        return _DATE_DRIFT[pool](meta["y"], meta["m"], meta["d"], rng)

    raise ValueError(f"flaw {flaw!r} does not apply to category {cat!r}")


def _bad_json_a(obj: dict, rng: random.Random) -> str:
    kind = rng.choice(["trailing_comma", "single_quotes", "truncated"])
    good = json.dumps(obj)
    if kind == "trailing_comma":
        return good[:-1] + ", }"
    if kind == "single_quotes":
        return good.replace('"', "'")
    return good[: max(5, len(good) - rng.randint(6, 20))]


def _schema_break_a(obj: dict, rng: random.Random) -> str:
    kind = rng.choice(["amount_string", "missing_email", "bad_currency", "bad_invoice"])
    if kind == "amount_string":
        obj["amount"] = f"{obj['amount']:.2f} {obj['currency']}"
    elif kind == "missing_email":
        del obj["email"]
    elif kind == "bad_currency":
        obj["currency"] = obj["currency"].lower()
    else:
        obj["invoice_id"] = obj["invoice_id"].replace("INV-", "")
    return json.dumps(obj)


def _date_drift_a(y: int, m: int, d: int, rng: random.Random) -> str:
    return rng.choice([
        f"{MONTHS[m - 1]} {d}, {y}",
        f"{d:02d}/{m:02d}/{y}",
        f"{d} {MONTHS[m - 1]} {y}",
    ])


def _bad_json_b(obj: dict, rng: random.Random) -> str:
    kind = rng.choice(["unquoted_keys", "js_comment", "cut_off"])
    good = json.dumps(obj, indent=2)
    if kind == "unquoted_keys":
        for k in obj:
            good = good.replace(f'"{k}":', f"{k}:")
        return good
    if kind == "js_comment":
        return good.replace("{", "{\n  // extracted from the email", 1)
    return good[: len(good) // 2] + "..."


def _schema_break_b(obj: dict, rng: random.Random) -> str:
    kind = rng.choice(["amount_with_commas", "extra_field", "lowercase_invoice", "email_no_tld"])
    if kind == "amount_with_commas":
        obj["amount"] = f"{obj['amount']:,.2f}"
    elif kind == "extra_field":
        obj["notes"] = "invoice attached"
    elif kind == "lowercase_invoice":
        obj["invoice_id"] = obj["invoice_id"].lower()
    else:
        obj["email"] = obj["email"].rsplit(".", 1)[0]
    return json.dumps(obj, indent=2)


def _date_drift_b(y: int, m: int, d: int, rng: random.Random) -> str:
    return rng.choice([f"{y}/{m:02d}/{d:02d}", f"{d}.{m}.{y}", f"{y}-{m}-{d}", f"{y}{m:02d}{d:02d}"])


_HEDGES = {
    "B": {
        "text": lambda ref, other, rng: f"Probably {ref}, though it could be {other}.",
        "cited": lambda ref, other, doc, rng: f"Most likely the River {ref} [{doc}], possibly the {other}.",
    },
    "A": {
        "text": lambda ref, other, rng: f"It is either {ref} or {other}.",
        "cited": lambda ref, other, doc, rng: f"It is either the {ref} or the {other} river [{doc}].",
    },
}
_NO_CITE = {"A": lambda ref, rng: rng.choice([f"{ref}", f"The {ref} river flows through it."]),
            "B": lambda ref, rng: rng.choice([f"River {ref}", f"The River {ref} runs through the town."])}
_FAKE_CITE = {"A": lambda ref, rng: f"{ref} [doc{rng.randint(4, 9)}]",
              "B": lambda ref, rng: rng.choice([f"River {ref} [doc{rng.randint(4, 12)}]",
                                                f"River {ref} [source {rng.randint(4, 12)}]"])}
_BAD_JSON = {"A": _bad_json_a, "B": _bad_json_b}
_SCHEMA_BREAK = {"A": _schema_break_a, "B": _schema_break_b}
_DATE_DRIFT = {"A": _date_drift_a, "B": _date_drift_b}


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
class MockModel:
    """A mock model that plants ``flaws`` on roughly ``rate`` of the items.

    For each item: with probability ``rate`` pick one flaw (uniformly) among
    the listed flaws that apply to the item's category and plant it;
    otherwise answer correctly in a harmless random style. The choice depends
    only on (seed, model name, item id), so runs are reproducible and
    independent of item order.
    """

    def __init__(self, name: str, flaws: list[str] | None = None, rate: float = 0.0,
                 pool: str = "A", seed: int = 7):
        unknown = set(flaws or []) - set(ALL_FLAWS)
        if unknown:
            raise ValueError(f"unknown flaws: {sorted(unknown)}")
        if pool not in STYLES:
            raise ValueError(f"unknown style pool {pool!r}")
        self.name = name
        self.flaws = list(flaws or [])
        self.rate = rate
        self.pool = pool
        self.seed = seed
        self.planted: dict[str, str] = {}

    def generate(self, item: dict) -> str:
        rng = random.Random(f"{self.seed}|{self.name}|{item['id']}")
        applicable = [f for f in self.flaws if f in FLAWS_BY_CATEGORY[item["category"]]]
        if applicable and rng.random() < self.rate:
            flaw = rng.choice(applicable)
            self.planted[item["id"]] = flaw
            return render_flaw(item, flaw, rng, self.pool)
        self.planted.pop(item["id"], None)
        return render_correct(item, rng, self.pool)


def oracle(pool: str = "A") -> MockModel:
    """Always correct, in varied harmless styles. Should pass 100%."""
    return MockModel("mock-oracle", [], 0.0, pool)


def showcase_models(pool: str = "A") -> list[MockModel]:
    """Models with different, known amounts of damage, for the pass-rate report."""
    return [
        oracle(pool),
        MockModel("mock-careful", ALL_FLAWS, 0.05, pool),
        MockModel("mock-sloppy", ALL_FLAWS, 0.25, pool),
        MockModel("mock-format-breaker", ["invalid_json", "schema_violation", "format_drift", "missing_citation"], 0.5, pool),
    ]


def single_flaw_models(pool: str = "A", rate: float = 0.5) -> list[MockModel]:
    """One model per flaw type, planting only that flaw - for the detection study."""
    return [MockModel(f"only-{f}", [f], rate, pool) for f in ALL_FLAWS]
