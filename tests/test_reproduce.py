"""Every number in the README comes from these files; these tests prove they reproduce."""
import json
import subprocess
import sys
from pathlib import Path

from evalharness.experiment import rules_fingerprint, run_experiment
from evalharness.golden import load_golden

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
import generate  # noqa: E402


def _frozen_hash():
    for line in (ROOT / "eval" / "FROZEN.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("sha256:"):
            return line.split(":", 1)[1].strip()


def test_scoring_rules_are_still_the_frozen_version():
    assert rules_fingerprint() == _frozen_hash()


def test_golden_files_match_the_generator():
    for split, cfg in generate.SPLITS.items():
        items = generate.generate(cfg["pool"], cfg["seed"], cfg["per_category"], split)
        on_disk = load_golden(ROOT / "data" / f"{split}_golden.jsonl")
        assert json.loads(json.dumps(items)) == on_disk, split


def test_dev_results_reproduce():
    recorded = json.loads((ROOT / "eval" / "dev_results.json").read_text(encoding="utf-8"))
    fresh = run_experiment(load_golden(ROOT / "data" / "dev_golden.jsonl"), pool="A")
    for key in ("detection", "showcase", "misses", "rules_sha256"):
        assert fresh[key] == recorded[key], key

    # Python's own JSON error wording changed between versions (3.10 vs 3.13),
    # so compare the verdicts, not the human-readable reason text.
    def verdicts(rows):
        return [(r["item_id"], r["answer"], r["passed"], r["planted_flaw"],
                 [(c["check"], c["passed"]) for c in r["checks"]]) for r in rows]
    assert verdicts(fresh["sample_rows"]) == verdicts(recorded["sample_rows"])


def test_holdout_first_run_reproduces():
    out = subprocess.run([sys.executable, str(ROOT / "eval" / "run_holdout.py"), "--verify"],
                         capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "reproduces exactly" in out.stdout


def test_holdout_is_never_overwritten():
    out = subprocess.run([sys.executable, str(ROOT / "eval" / "run_holdout.py")],
                         capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 1 and "run once" in out.stderr


def test_holdout_headline_numbers():
    d = json.loads((ROOT / "eval" / "holdout_first_run.json").read_text(encoding="utf-8"))["detection"]
    assert (d["detected"], d["n_flawed"]) == (291, 292)
    assert (d["false_alarms"], d["n_clean"]) == (269, 1908)


def test_cli_run_smoke(capsys):
    from evalharness.cli import main
    assert main(["run", "--golden", str(ROOT / "data" / "dev_golden.jsonl"),
                 "--model", "mock-sloppy", "--n-boot", "200"]) == 0
    out = capsys.readouterr().out
    assert "planted flaws caught: 41/41" in out and "false alarms: 0/159" in out


def test_cli_score_file(tmp_path, capsys):
    from evalharness.cli import main
    items = load_golden(ROOT / "data" / "dev_golden.jsonl")[:3]
    answers = tmp_path / "answers.jsonl"
    answers.write_text("\n".join(json.dumps({"id": i["id"], "answer": "wrong"}) for i in items), encoding="utf-8")
    assert main(["score", "--golden", str(ROOT / "data" / "dev_golden.jsonl"),
                 "--answers", str(answers), "--n-boot", "200"]) == 0
    assert capsys.readouterr().out.count("FAIL") == 3
