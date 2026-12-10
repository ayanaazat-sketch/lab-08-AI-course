"""The command line contract: outputs, and short errors instead of tracebacks."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from shoplearn.cli import main, q_sha256
from shoplearn.training import Settings, Trainer

ROOT = Path(__file__).resolve().parents[1]


def run(capsys, *argv):
    """Call the program in-process; return (exit code, stdout, stderr)."""
    try:
        code = main(list(argv))
    except SystemExit as exc:  # argparse exits on bad arguments
        code = exc.code
    out, err = capsys.readouterr()
    return code, out, err


def train(capsys, path, *extra):
    return run(capsys, "train", "--fee", "200", "--days", "150", "--seed", "4",
               "--out", str(path), *extra)


# ---- normal use ------------------------------------------------------------------------------

def test_train_then_evaluate(tmp_path, capsys):
    ck = tmp_path / "ck.json"
    code, _, _ = train(capsys, ck)
    assert code == 0 and ck.exists()
    code, out, _ = run(capsys, "evaluate", str(ck))
    assert code == 0
    result = json.loads(out)  # exactly one JSON object on stdout
    assert result["days_trained"] == 150 and result["fee"] == 200 and result["seed"] == 4
    assert len(result["policy"]) == 11
    assert result["regret"] == pytest.approx(result["optimum"] - result["score"])
    assert result["regret"] >= -1e-6


def test_cli_resume_matches_single_run(tmp_path, capsys):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    run(capsys, "train", "--fee", "200", "--days", "130", "--seed", "4", "--out", str(a))
    code, _, _ = run(capsys, "train", "--fee", "200", "--days", "170", "--seed", "4",
                     "--resume", str(a), "--out", str(a))   # --out may equal --resume
    assert code == 0
    run(capsys, "train", "--fee", "200", "--days", "300", "--seed", "4", "--out", str(b))
    ra = json.loads(run(capsys, "evaluate", str(a))[1])
    rb = json.loads(run(capsys, "evaluate", str(b))[1])
    assert ra == rb and ra["days_trained"] == 300


def test_q_sha256_matches_contract():
    t = Trainer(Settings(fee=0, seed=0))
    t.train(50)
    assert t.q.shape == (11, 11) and np.isneginf(t.q[10, 1])
    import hashlib
    expected = hashlib.sha256(np.ascontiguousarray(t.q, dtype="<f8").tobytes()).hexdigest()
    assert q_sha256(t.q) == expected


def test_same_command_same_table(tmp_path, capsys):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    train(capsys, a)
    train(capsys, b)
    assert json.loads(run(capsys, "evaluate", str(a))[1]) == \
        json.loads(run(capsys, "evaluate", str(b))[1])


def test_compare_output(capsys):
    code, out, _ = run(capsys, "compare", "--fee", "200", "--days", "300", "--n-seeds", "2")
    assert code == 0
    result = json.loads(out)
    assert [r["route"] for r in result["routes"]] == \
        ["order-up-to sweep", "value iteration", "Q-learning"]
    for r in result["routes"]:
        assert {"runs", "regret_mean", "score_sd"} <= r.keys()


# ---- errors: non-zero exit, short message, no traceback, --out not written --------------------

def assert_clean_failure(code, err, out_path=None):
    assert code != 0
    assert err.strip() and "Traceback" not in err
    if out_path is not None:
        assert not out_path.exists()


@pytest.mark.parametrize("argv", [
    ["train", "--fee", "-1", "--days", "5", "--seed", "0"],
    ["train", "--fee", "1.5", "--days", "5", "--seed", "0"],
    ["train", "--fee", "0", "--days", "0", "--seed", "0"],
    ["train", "--fee", "0", "--days", "5", "--seed", "-3"],
    ["train", "--fee", "0", "--days", "5"],                      # --seed missing
    ["train", "--fee", "0", "--days", "5", "--seed", "0", "--alpha", "0"],
    ["train", "--fee", "0", "--days", "5", "--seed", "0", "--alpha", "1.5"],
    ["train", "--fee", "0", "--days", "5", "--seed", "0", "--half-life", "0"],
    ["train", "--fee", "0", "--days", "5", "--seed", "0", "--epsilon", "1.2"],
    ["train", "--fee", "0", "--days", "5", "--seed", "0", "--epsilon", "nan"],
])
def test_bad_arguments(tmp_path, capsys, argv):
    out = tmp_path / "out.json"
    code, _, err = run(capsys, *argv, "--out", str(out))
    assert_clean_failure(code, err, out)


def test_compare_needs_two_seeds(capsys):
    code, _, err = run(capsys, "compare", "--fee", "0", "--days", "10", "--n-seeds", "1")
    assert_clean_failure(code, err)


def test_missing_checkpoint(tmp_path, capsys):
    code, _, err = run(capsys, "evaluate", str(tmp_path / "nope.json"))
    assert_clean_failure(code, err)
    assert "not found" in err


def damage_truncate(p):
    p.write_text(p.read_text()[: len(p.read_text()) // 2])


def damage_edit_value(p):
    doc = json.loads(p.read_text())
    doc["data"]["q"][0][0] = 123.0
    p.write_text(json.dumps(doc))


def damage_version(p):
    doc = json.loads(p.read_text())
    doc["version"] = 99
    p.write_text(json.dumps(doc))


def damage_not_json(p):
    p.write_bytes(b"\x00\xff garbage")


def damage_empty(p):
    p.write_text("")


@pytest.mark.parametrize("damage", [damage_truncate, damage_edit_value, damage_version,
                                    damage_not_json, damage_empty])
def test_damaged_checkpoint(tmp_path, capsys, damage):
    ck = tmp_path / "ck.json"
    train(capsys, ck)
    damage(ck)
    code, _, err = run(capsys, "evaluate", str(ck))
    assert_clean_failure(code, err)
    out = tmp_path / "next.json"
    code, _, err = train(capsys, out, "--resume", str(ck))
    assert_clean_failure(code, err, out)


@pytest.mark.parametrize("extra", [
    ["--alpha", "0.3"], ["--epsilon", "0.5"], ["--half-life", "inf"],
])
def test_resume_setting_mismatch(tmp_path, capsys, extra):
    ck = tmp_path / "ck.json"
    train(capsys, ck)
    out = tmp_path / "next.json"
    code, _, err = train(capsys, out, "--resume", str(ck), *extra)
    assert_clean_failure(code, err, out)
    assert "does not match" in err


@pytest.mark.parametrize("fee,seed", [("201", "4"), ("200", "5")])
def test_resume_fee_or_seed_mismatch(tmp_path, capsys, fee, seed):
    ck = tmp_path / "ck.json"
    train(capsys, ck)
    out = tmp_path / "next.json"
    code, _, err = run(capsys, "train", "--fee", fee, "--days", "10", "--seed", seed,
                       "--resume", str(ck), "--out", str(out))
    assert_clean_failure(code, err, out)


def test_resume_matching_optional_settings_are_accepted(tmp_path, capsys):
    ck = tmp_path / "ck.json"
    train(capsys, ck, "--alpha", "0.4")
    code, _, _ = train(capsys, ck, "--resume", str(ck), "--alpha", "0.4", "--epsilon", "0.2")
    assert code == 0


def test_failed_resume_keeps_old_out(tmp_path, capsys):
    """A failure must not touch --out, even when --out already exists."""
    ck = tmp_path / "ck.json"
    train(capsys, ck)
    before = ck.read_bytes()
    code, _, _ = train(capsys, ck, "--resume", str(ck), "--epsilon", "0.9")
    assert code != 0 and ck.read_bytes() == before


def test_real_process_has_no_traceback(tmp_path):
    """Run as a user would: python -m shoplearn, in a separate process."""
    proc = subprocess.run([sys.executable, "-m", "shoplearn", "evaluate", str(tmp_path / "x")],
                          cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode != 0 and proc.stdout == ""
    assert "Traceback" not in proc.stderr and "not found" in proc.stderr
