"""Command line interface.

  python -m evalharness run   --golden data/dev_golden.jsonl --model mock-sloppy
  python -m evalharness run   --golden data/dev_golden.jsonl --model openai:llama3.2 --base-url http://localhost:11434/v1
  python -m evalharness score --golden data/dev_golden.jsonl --answers my_answers.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys

from .adapters import OpenAICompatibleAdapter
from .checks import score_item
from .golden import load_golden
from .mock_models import ALL_FLAWS, showcase_models, single_flaw_models
from .runner import run_model
from .stats import detection_metrics, pass_rates_by_category


def _mock_by_name(name: str, pool: str):
    for m in showcase_models(pool) + single_flaw_models(pool):
        if m.name == name:
            return m
    return None


def _print_table(rates: dict, title: str) -> None:
    print(title)
    print(f"  {'category':12s} {'n':>4s} {'pass':>7s}   95% CI")
    for cat, r in rates.items():
        print(f"  {cat:12s} {r['n']:4d} {r['pass_rate']:7.1%}   [{r['ci_low']:.1%}, {r['ci_high']:.1%}]")


def cmd_run(args) -> int:
    items = load_golden(args.golden)
    if args.model.startswith("openai:"):
        model = OpenAICompatibleAdapter(args.base_url, args.model.split(":", 1)[1])
    else:
        model = _mock_by_name(args.model, args.pool)
        if model is None:
            names = [m.name for m in showcase_models(args.pool) + single_flaw_models(args.pool)]
            print(f"unknown model {args.model!r}. Mock models: {', '.join(names)}; "
                  f"or use openai:<model> with --base-url", file=sys.stderr)
            return 2
    rows = run_model(model, items)
    rates = pass_rates_by_category(rows, n_boot=args.n_boot)
    _print_table(rates, f"{model.name} on {args.golden}")
    if any(r["planted_flaw"] for r in rows):
        d = detection_metrics(rows)
        print(f"  planted flaws caught: {d['detected']}/{d['n_flawed']}  "
              f"false alarms: {d['false_alarms']}/{d['n_clean']}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"model": model.name, "pass_rate": rates, "rows": rows}, fh, indent=2)
        print(f"  wrote {args.out}")
    return 0


def cmd_score(args) -> int:
    """Score answers you already have: a JSONL file of {"id": ..., "answer": ...}."""
    items = {i["id"]: i for i in load_golden(args.golden)}
    rows = []
    with open(args.answers, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            item = items[rec["id"]]
            passed, results = score_item(rec["answer"], item)
            rows.append({"item_id": rec["id"], "category": item["category"], "passed": passed,
                         "checks": [r.to_dict() for r in results]})
    rates = pass_rates_by_category(rows, n_boot=args.n_boot)
    _print_table(rates, f"answers from {args.answers}")
    for r in rows:
        if not r["passed"]:
            reasons = "; ".join(c["reason"] for c in r["checks"] if not c["passed"])
            print(f"  FAIL {r['item_id']}: {reasons}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="evalharness", description="Deterministic LLM answer evaluation")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run a model over a golden set")
    r.add_argument("--golden", required=True)
    r.add_argument("--model", required=True, help="mock model name, or openai:<model>")
    r.add_argument("--base-url", default="http://localhost:11434/v1")
    r.add_argument("--pool", default="A", help="style pool for mock models (A or B)")
    r.add_argument("--n-boot", type=int, default=2000)
    r.add_argument("--out")
    r.set_defaults(fn=cmd_run)

    s = sub.add_parser("score", help="score a file of answers you already have")
    s.add_argument("--golden", required=True)
    s.add_argument("--answers", required=True)
    s.add_argument("--n-boot", type=int, default=2000)
    s.set_defaults(fn=cmd_score)

    sub.add_parser("flaws", help="list planted flaw types").set_defaults(
        fn=lambda a: print("\n".join(ALL_FLAWS)) or 0)

    args = p.parse_args(argv)
    return args.fn(args)
