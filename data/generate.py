"""Generate the synthetic golden sets.

Everything here is fictional (invented towns, people, invoices) so no model
can answer from memorised world knowledge, and nothing is personal data.

Two template pools exist:
  * pool "A" - used for the dev set the harness rules were developed against
  * pool "B" - written AFTER the rules were frozen; used only for the
               held-out set (different names, phrasings and document layouts)

Run:  python data/generate.py          (rewrites data/*.jsonl)
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evalharness.golden import write_golden  # noqa: E402

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
CURRENCIES = ["MYR", "USD", "EUR", "SGD", "INR"]

EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "minLength": 1},
        "email": {"type": "string", "pattern": "^[^@\\s]+@[^@\\s]+\\.[a-z]{2,}$"},
        "amount": {"type": "number"},
        "currency": {"type": "string", "enum": CURRENCIES},
        "invoice_id": {"type": "string", "pattern": "^INV-\\d{4}$"},
    },
    "required": ["name", "email", "amount", "currency", "invoice_id"],
    "additionalProperties": False,
}

POOLS = {
    "A": {
        "town_syll": (["Vel", "Mor", "Tal", "Kes", "Dun", "Ost", "Bra", "Lin", "Qua", "Sev"],
                      ["mora", "dale", "wick", "haven", "ford", "mere", "ton", "holm"]),
        "first": ["Tarin", "Mara", "Ilsa", "Joren", "Pell", "Rhea", "Oswin", "Lyra", "Cato", "Nessa"],
        "last": ["Oskel", "Quell", "Varn", "Drey", "Holt", "Mabry", "Senn", "Tull", "Corrin", "Fane"],
        "rivers": ["Ostra", "Velka", "Brin", "Mossa", "Teller", "Halden", "Kiro", "Sabel", "Durn", "Felt"],
        "exports": ["copper wire", "wool", "glassware", "dried fish", "timber", "ceramic tiles", "honey", "salt"],
        "items": ["notebooks", "pencils", "mugs", "candles", "lamps"],
        "email_domains": ["example.org", "mail.example.com"],
        "fact_ctx": "{town} is a small town in the {region} province. It was founded in {year}. "
                    "The current mayor is {mayor}. Its main export is {export}.",
        "fact_q": {
            "mayor": "Who is the current mayor of {town}?",
            "export": "What is the main export of {town}?",
            "year": "In what year was {town} founded?",
        },
        "regions": ["northern", "eastern", "coastal", "highland"],
        "num_t": [
            ("A shop sells {item} at ${p:.2f} each. {person} buys {q} {item} and pays a ${fee:.2f} "
             "delivery fee. What is the total cost in dollars?", "shop"),
            ("{person} works {h} hours at ${r:.2f} per hour and receives a ${b:.2f} bonus. "
             "What are {person}'s total earnings in dollars?", "wage"),
            ("A jacket costs ${p:.2f}. It is discounted by {d}%. What is the sale price in dollars?", "discount"),
        ],
        "invoice_t": "Hello, this is {name} ({email}). Please confirm payment of {amount:.2f} {currency} "
                     "for invoice {inv}. Thank you!",
        "extract_q": "Extract the sender's name, email, amount, currency and invoice ID from this message.",
        "river_doc": "{town} lies in the {region} province. The {river} river flows through {town}, "
                     "and the town is known for its {export}.",
        "river_q": "Which river flows through {town}?",
        "date_ctx": [
            "The new {town} bridge opened on {day} {month} {year}.",
            "The {town} public library reopened on {month} {day}, {year}.",
        ],
        "date_q": "On what date did the event in {town} happen?",
    },
    # ---- pool B: written after the scoring rules were frozen (held-out only) ----
    "B": {
        "town_syll": (["Ar", "Ben", "Cor", "Eld", "Fin", "Gar", "Hal", "Isk", "Jor", "Kel"],
                      ["bury", "stead", "port", "ridge", "vale", "moor", "field", "crest"]),
        "first": ["Amara", "Bastian", "Celia", "Dorian", "Elsa", "Felix", "Greta", "Hugo", "Ines", "Jonas"],
        "last": ["Albrecht", "Brandt", "Castell", "Delgado", "Eriksen", "Falk", "Gruber", "Hartmann", "Ivers", "Jansen"],
        "rivers": ["Aller", "Berra", "Colm", "Dunne", "Eske", "Fenn", "Glyde", "Harrow", "Isel", "Jura"],
        "exports": ["olive oil", "bicycles", "paper", "cheese", "furniture", "textiles", "pottery", "rope"],
        "items": ["batteries", "towels", "plates", "folders", "bulbs"],
        "email_domains": ["corp.example.net", "example.co"],
        "fact_ctx": "Town profile - {town}\nRegion: {region}\nEstablished: {year}\nMayor: {mayor}\n"
                    "Principal export: {export}",
        "fact_q": {
            "mayor": "Name the person who currently serves as mayor of {town}.",
            "export": "Which product is {town}'s principal export?",
            "year": "When was {town} established? Give the year.",
        },
        "regions": ["southern", "western", "river", "mountain"],
        "num_t": [
            ("{person} orders {q} {item} priced at ${p:.2f} per unit, plus ${fee:.2f} for shipping. "
             "How much does {person} pay in total, in dollars?", "shop"),
            ("A contractor named {person} bills {h} hours at a rate of ${r:.2f}/hour and adds a fixed "
             "${b:.2f} call-out charge. What is the invoice total in dollars?", "wage"),
            ("A bicycle listed at ${p:.2f} is sold with {d}% off. What does the buyer pay, in dollars?", "discount"),
        ],
        "invoice_t": "Subject: Invoice {inv}\n\nDear team,\nkindly process invoice {inv} for "
                     "{currency} {amount:,.2f}.\n\nRegards,\n{name}\n{email}",
        "extract_q": "Pull the sender name, email address, invoice number, amount and currency out of the email below.",
        "river_doc": "Notes on {town}: the town sits in the {region} region. Its waterway is the River {river}. "
                     "Local trade centres on {export}.",
        "river_q": "Name the river that runs through {town}.",
        "date_ctx": [
            "{town}'s new train station was inaugurated on {day} {month} {year}.",
            "On {month} {day}, {year}, the {town} museum was officially opened.",
        ],
        "date_q": "When did this happen in {town}?",
    },
}


def _name_pool(rng: random.Random, pool: dict, n: int) -> list[str]:
    names = set()
    while len(names) < n:
        names.add(f"{rng.choice(pool['first'])} {rng.choice(pool['last'])}")
    return sorted(names)


def _towns(rng: random.Random, pool: dict, n: int) -> list[str]:
    a, b = pool["town_syll"]
    towns = set()
    while len(towns) < n:
        towns.add(rng.choice(a) + rng.choice(b))
    return sorted(towns)


def build_world(rng: random.Random, pool: dict, n_towns: int = 40) -> list[dict]:
    towns = _towns(rng, pool, n_towns)
    people = _name_pool(rng, pool, n_towns)
    rng.shuffle(people)
    world = []
    for i, town in enumerate(towns):
        world.append({
            "town": town,
            "mayor": people[i],
            "year": str(rng.randint(1780, 1960)),
            "export": rng.choice(pool["exports"]),
            "river": rng.choice(pool["rivers"]),
            "region": rng.choice(pool["regions"]),
        })
    return world


def make_factual(rng, pool, world, idx, prefix):
    t = rng.choice(world)
    attr = ["mayor", "export", "year"][idx % 3]
    ref = t[attr]
    distractors = sorted({w[attr] for w in world if w[attr] != ref})
    rng.shuffle(distractors)
    return {
        "category": "factual_qa",
        "context": [{"id": "doc1", "text": pool["fact_ctx"].format(**t)}],
        "question": pool["fact_q"][attr].format(**t),
        "instructions": "Answer with the name or value only.",
        "reference": ref,
        "meta": {"distractors": distractors[:3]},
        "checks": [{"type": "exact_match", "expected": ref}],
    }


def make_numeric(rng, pool, world, idx, prefix):
    template, kind = pool["num_t"][idx % len(pool["num_t"])]
    person = rng.choice(pool["first"])
    if kind == "shop":
        p, q, fee = round(rng.uniform(1.5, 25), 2), rng.randint(2, 30), round(rng.uniform(2, 9), 2)
        text = template.format(item=rng.choice(pool["items"]), p=p, person=person, q=q, fee=fee)
        ref, mistake = round(p * q + fee, 2), round(p * q, 2)  # common mistake: forget the fee
    elif kind == "wage":
        h, r, b = rng.randint(5, 60), round(rng.uniform(8, 45), 2), round(rng.uniform(20, 300), 2)
        text = template.format(person=person, h=h, r=r, b=b)
        ref, mistake = round(h * r + b, 2), round(h * r, 2)
    else:
        p, d = round(rng.uniform(40, 400), 2), rng.choice([10, 15, 20, 25, 30, 40])
        text = template.format(p=p, d=d)
        ref, mistake = round(p * (1 - d / 100), 2), round(p * d / 100, 2)  # mistake: gives the discount
    return {
        "category": "numeric",
        "question": text,
        "instructions": "Give the final number.",
        "reference": ref,
        "meta": {"common_mistake": mistake},
        "checks": [{"type": "numeric", "expected": ref, "abs_tol": 0.01}],
    }


def make_extraction(rng, pool, world, idx, prefix):
    name = f"{rng.choice(pool['first'])} {rng.choice(pool['last'])}"
    email = f"{name.lower().replace(' ', '.')}@{rng.choice(pool['email_domains'])}"
    amount = round(rng.uniform(20, 5000), 2)
    currency = rng.choice(CURRENCIES)
    inv = f"INV-{rng.randint(1000, 9999)}"
    text = pool["invoice_t"].format(name=name, email=email, amount=amount, currency=currency, inv=inv)
    ref = {"name": name, "email": email, "amount": amount, "currency": currency, "invoice_id": inv}
    others = _name_pool(rng, pool, 3)
    return {
        "category": "extraction",
        "context": [{"id": "doc1", "text": text}],
        "question": pool["extract_q"],
        "instructions": "Return only a JSON object with keys name, email, amount (a number), currency, invoice_id.",
        "reference": ref,
        "meta": {"other_names": [o for o in others if o != name][:2]},
        "checks": [
            {"type": "json_schema", "schema": EXTRACTION_SCHEMA},
            {"type": "json_fields", "expected": ref},
        ],
    }


def make_cited(rng, pool, world, idx, prefix):
    towns = rng.sample(world, 3)
    # make sure the three towns have different rivers so the answer is unambiguous
    while len({t["river"] for t in towns}) < 3:
        towns = rng.sample(world, 3)
    target_pos = rng.randrange(3)
    target = towns[target_pos]
    docs = [{"id": f"doc{i + 1}", "text": pool["river_doc"].format(**t)} for i, t in enumerate(towns)]
    supporting = f"doc{target_pos + 1}"
    ref = target["river"]
    return {
        "category": "cited_qa",
        "context": docs,
        "question": pool["river_q"].format(**target),
        "instructions": "Answer briefly and cite the document you used, like [doc2].",
        "reference": ref,
        "meta": {"supporting": supporting,
                 "distractors": [t["river"] for t in towns if t is not target]},
        "checks": [
            {"type": "regex", "pattern": rf"\b{ref}\b", "ignore_case": True, "mode": "search"},
            # forbidden content: naming another document's river means a wrong or hedged answer
            {"type": "regex", "pattern": r"\b(?:" + "|".join(o["river"] for o in towns if o is not target) + r")\b",
             "ignore_case": True, "negate": True},
            {"type": "citation", "required_any": [supporting], "valid": [d["id"] for d in docs]},
        ],
    }


def make_format(rng, pool, world, idx, prefix):
    t = rng.choice(world)
    y, m, d = rng.randint(2015, 2026), rng.randint(1, 12), rng.randint(1, 28)
    ctx = pool["date_ctx"][idx % len(pool["date_ctx"])].format(town=t["town"], day=d, month=MONTHS[m - 1], year=y)
    iso = f"{y:04d}-{m:02d}-{d:02d}"
    return {
        "category": "format",
        "context": [{"id": "doc1", "text": ctx}],
        "question": pool["date_q"].format(town=t["town"]),
        "instructions": "Answer in ISO 8601 format (YYYY-MM-DD) only.",
        "reference": iso,
        "meta": {"y": y, "m": m, "d": d},
        "checks": [
            {"type": "regex", "pattern": r"\d{4}-\d{2}-\d{2}", "mode": "fullmatch"},
            {"type": "exact_match", "expected": iso},
        ],
    }


MAKERS = [make_factual, make_numeric, make_extraction, make_cited, make_format]


def generate(pool_name: str, seed: int, per_category: int, prefix: str) -> list[dict]:
    pool = POOLS[pool_name]
    rng = random.Random(seed)
    world = build_world(rng, pool)
    items = []
    for maker in MAKERS:
        for i in range(per_category):
            item = maker(rng, pool, world, i, prefix)
            item["id"] = f"{prefix}-{item['category']}-{i + 1:03d}"
            item["split"] = prefix
            items.append(item)
    return items


SPLITS = {
    "dev": {"pool": "A", "seed": 20261207, "per_category": 40},
    # added after the rules were frozen; different seed AND different template pool
    "holdout": {"pool": "B", "seed": 99173, "per_category": 40},
}


def main() -> None:
    for split, cfg in SPLITS.items():
        items = generate(cfg["pool"], cfg["seed"], cfg["per_category"], split)
        out = ROOT / "data" / f"{split}_golden.jsonl"
        write_golden(items, out)
        print(f"wrote {len(items)} items -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
