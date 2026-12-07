import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from evalharness.adapters import CallableAdapter, ModelAdapter, OpenAICompatibleAdapter, build_prompt
from evalharness.golden import GoldenSetError, load_golden, validate_item
from evalharness.mock_models import ALL_FLAWS, FLAWS_BY_CATEGORY, MockModel, oracle
from evalharness.runner import run_model

ROOT = Path(__file__).resolve().parents[1]
DEV = load_golden(ROOT / "data" / "dev_golden.jsonl")


def test_dev_set_shape():
    assert len(DEV) == 200
    cats = {i["category"] for i in DEV}
    assert cats == set(FLAWS_BY_CATEGORY)
    assert len({i["id"] for i in DEV}) == 200


def test_validate_item_rejects_bad_items():
    with pytest.raises(GoldenSetError):
        validate_item({"id": "x", "category": "numeric", "question": "q", "checks": []})
    with pytest.raises(GoldenSetError):
        validate_item({"id": "x", "category": "numeric", "question": "q", "checks": [{"type": "vibes"}]})


def test_oracle_passes_every_dev_item():
    rows = run_model(oracle("A"), DEV)
    failures = [(r["item_id"], r["answer"]) for r in rows if not r["passed"]]
    assert failures == []


@pytest.mark.parametrize("flaw", ALL_FLAWS)
def test_each_planted_flaw_changes_the_answer(flaw):
    model = MockModel(f"t-{flaw}", [flaw], rate=1.0)
    clean = oracle("A")
    applicable = [i for i in DEV if flaw in FLAWS_BY_CATEGORY[i["category"]]][:10]
    assert applicable
    for item in applicable:
        bad = model.generate(item)
        assert model.planted[item["id"]] == flaw
        assert bad != clean.generate(item) or flaw == "wrong_citation"


def test_mock_is_deterministic_and_order_independent():
    m1 = MockModel("m", ALL_FLAWS, 0.3)
    m2 = MockModel("m", ALL_FLAWS, 0.3)
    a = [m1.generate(i) for i in DEV]
    b = [m2.generate(i) for i in reversed(DEV)][::-1]
    assert a == b and m1.planted == m2.planted


def test_planted_rate_is_roughly_the_requested_rate():
    m = MockModel("rate", ALL_FLAWS, 0.25)
    for i in DEV:
        m.generate(i)
    assert 0.15 < len(m.planted) / len(DEV) < 0.35


def test_unknown_flaw_or_pool():
    with pytest.raises(ValueError):
        MockModel("x", ["typo"], 0.5)
    with pytest.raises(ValueError):
        MockModel("x", [], 0.0, pool="Z")


def test_build_prompt_includes_documents_and_instructions():
    item = next(i for i in DEV if i["category"] == "cited_qa")
    prompt = build_prompt(item)
    assert "[doc1]" in prompt and item["question"] in prompt and item["instructions"] in prompt


def test_callable_adapter():
    item = next(i for i in DEV if i["category"] == "factual_qa")
    adapter = CallableAdapter(lambda prompt: item["reference"], name="echo")
    assert isinstance(adapter, ModelAdapter)
    rows = run_model(adapter, [item])
    assert rows[0]["passed"] and rows[0]["planted_flaw"] is None


class _FakeChatServer(BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _FakeChatServer.seen.append((self.path, self.headers.get("Authorization"), body))
        reply = {"choices": [{"message": {"role": "assistant", "content": "Answer: 2026-03-04"}}]}
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def test_openai_compatible_adapter_against_local_stub():
    server = HTTPServer(("127.0.0.1", 0), _FakeChatServer)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/v1"
        adapter = OpenAICompatibleAdapter(url, model="tiny", api_key="test-key")
        item = {"id": "x", "category": "format", "question": "When?", "reference": "2026-03-04",
                "checks": [{"type": "exact_match", "expected": "2026-03-04"}]}
        rows = run_model(adapter, [item])
    finally:
        server.shutdown()
    assert rows[0]["passed"]
    path, auth, body = _FakeChatServer.seen[-1]
    assert path == "/v1/chat/completions" and auth == "Bearer test-key"
    assert body["temperature"] == 0 and body["model"] == "tiny"
