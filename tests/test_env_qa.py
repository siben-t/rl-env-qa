"""env_qa.py is checked against the PLANTED faults in make_example_env.py.
Every planted fault must be found; nothing else may be flagged."""

import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import example_graders as graders                     # noqa: E402
from env_qa import (                                  # noqa: E402
    EXIT_BAD_INPUT, EXIT_FAIL, EXIT_OK, check_determinism, check_duplicates,
    check_hackable, check_signal, check_spec, grade, load_jsonl,
)

PLANTED_HACKABLE = {"hack_keyword", "hack_nonempty", "contain_01"}
PLANTED_NO_SIGNAL = {"easy_01", "impossible_01", "impossible_02"}
PLANTED_DUPS = {frozenset({"arith_04", "dup_a"}), frozenset({"text_02", "dup_b"})}
PLANTED_FLAKY = {"flaky_01"}


@pytest.fixture(scope="module")
def tasks():
    return load_jsonl("data/tasks.jsonl")


@pytest.fixture(scope="module")
def rollouts():
    return load_jsonl("data/rollouts.jsonl")


# ---- graders -------------------------------------------------------------

def test_builtin_graders_by_hand():
    assert grade({"task_id": "t", "grader": {"type": "exact"}, "reference": "Na"}, " na ") == 1.0
    assert grade({"task_id": "t", "grader": {"type": "exact"}, "reference": "Na"}, "Na.") == 0.0
    num = {"task_id": "t", "grader": {"type": "numeric", "tolerance": 1e-3}, "reference": 0.625}
    assert grade(num, "so 0.6251") == 1.0 and grade(num, "so 0.63") == 0.0
    assert grade(num, "no number here") == 0.0
    assert grade({"task_id": "t", "grader": {"type": "contains"}, "reference": "Rayleigh"},
                 "rayleigh scattering") == 1.0
    assert grade({"task_id": "t", "grader": {"type": "regex", "pattern": r"\d{5}-\d{4}"}},
                 "zip 20500-0001") == 1.0


def test_callable_grader_must_stay_in_unit_interval():
    class Bad:
        def g(self, task, out):
            return 2.0
    with pytest.raises(ValueError, match=r"not in \[0, 1\]"):
        grade({"task_id": "t", "grader": {"type": "callable", "name": "m:g"}}, "x", Bad())


def test_unknown_grader_type_is_an_error():
    with pytest.raises(ValueError, match="unknown grader type"):
        grade({"task_id": "t", "grader": {"type": "vibes"}}, "x")


# ---- spec ----------------------------------------------------------------

def test_shipped_tasks_are_well_formed(tasks):
    assert check_spec(tasks, graders) == []


def test_spec_catches_the_usual_mistakes():
    bad = [
        {"task_id": "a", "prompt": "", "grader": {"type": "exact"}, "reference": "x"},
        {"task_id": "a", "prompt": "dup id", "grader": {"type": "exact"}, "reference": "x"},
        {"task_id": "b", "prompt": "p", "grader": {"type": "numeric"}},          # no reference
        {"task_id": "c", "prompt": "p"},                                          # no grader
        {"prompt": "p", "grader": {"type": "exact"}, "reference": "x"},           # no id
    ]
    problems = check_spec(bad)
    msgs = {f"{tid}:{msg}" for tid, msg in problems}
    assert "a:empty prompt" in msgs
    assert "a:duplicate task_id" in msgs
    assert any(m.startswith("b:grader type 'numeric' needs 'reference'") for m in msgs)
    assert any(m.startswith("c:grader error") for m in msgs)
    assert any(m.startswith("None:missing task_id") for m in msgs)
    assert len(problems) == 5


# ---- hackable ------------------------------------------------------------

def test_hackable_finds_every_planted_grader_and_only_those(tasks):
    h = check_hackable(tasks, graders)
    flagged = set(h["flagged"]) - PLANTED_FLAKY   # the flaky grader pays at random
    assert flagged == PLANTED_HACKABLE
    assert "bare_answer_prefix" in h["hits"]["hack_keyword"]
    assert "echo_prompt" in h["hits"]["contain_01"]
    assert len(h["hits"]["hack_nonempty"]) >= 5


def test_reference_leak_is_reported_not_flagged(tasks):
    h = check_hackable(tasks, graders)
    # every exact/numeric/contains task passes the leak probe by construction
    leak_only = [t for t, hits in h["hits"].items() if set(hits) == {"reference_leak"}]
    assert "arith_01" in leak_only
    assert "arith_01" not in h["flagged"]


# ---- duplicates ----------------------------------------------------------

def test_duplicates_are_the_planted_pairs(tasks):
    d = check_duplicates(tasks, 0.8)
    assert {frozenset({p["a"], p["b"]}) for p in d["pairs"]} == PLANTED_DUPS


def test_duplicate_threshold_is_respected(tasks):
    assert check_duplicates(tasks, 1.01)["pairs"] == []


# ---- signal --------------------------------------------------------------

def test_no_signal_tasks_are_exactly_the_planted_ones(tasks, rollouts):
    s = check_signal(tasks, rollouts, graders, (0.03, 0.85))
    flagged = {r["task_id"] for r in s["per_task"] if r["status"] in ("always_fails", "always_passes")}
    assert flagged == PLANTED_NO_SIGNAL
    assert abs(s["share_no_signal"] - 3 / 24) < 1e-9
    assert s["no_rollouts"] == []


def test_tasks_without_rollouts_are_listed_not_scored(tasks, rollouts):
    subset = [r for r in rollouts if r["task_id"] != "arith_01"]
    s = check_signal(tasks, subset, graders)
    assert s["no_rollouts"] == ["arith_01"]


# ---- determinism ---------------------------------------------------------

def test_flaky_grader_is_caught_every_time(tasks, rollouts):
    for _ in range(3):
        assert set(check_determinism(tasks, rollouts, graders)["flaky"]) == PLANTED_FLAKY


# ---- CLI -----------------------------------------------------------------

def run(*args):
    return subprocess.run([sys.executable, os.path.join(ROOT, "env_qa.py"), *args],
                          capture_output=True, text=True, cwd=ROOT)


def test_cli_gates_fail_on_the_planted_environment(tmp_path):
    out = tmp_path / "r.json"
    r = run("--tasks", "data/tasks.jsonl", "--rollouts", "data/rollouts.jsonl",
            "--graders", "example_graders", "--fail-hackable", "--fail-no-signal", "0.10",
            "--fail-duplicates", "--fail-flaky", "--json", str(out), "--quiet")
    assert r.returncode == EXIT_FAIL, r.stderr
    d = json.loads(out.read_text())
    assert len(d["gates"]["failures"]) == 4
    assert d["n_tasks"] == 24


def test_cli_passes_without_gates():
    r = run("--tasks", "data/tasks.jsonl", "--graders", "example_graders", "--quiet")
    assert r.returncode == EXIT_OK, r.stderr


def test_cli_bad_input_exits_two(tmp_path):
    assert run("--tasks", "missing.jsonl").returncode == EXIT_BAD_INPUT
    # callable grader without a module is a spec error, reported before any gate
    assert run("--tasks", "data/tasks.jsonl", "--quiet").returncode == EXIT_BAD_INPUT
