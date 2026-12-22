"""A gate must not open because a check couldn't run, or because an output ended the audit.
The ones marked v1 passed, or stopped with a traceback, in version 1."""

import json
import os
import random
import subprocess
import sys
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import env_qa                                          # noqa: E402
from env_qa import (check_broken, check_determinism, check_duplicates, check_hackable, check_signal, check_spec,  # noqa: E402
                    grade, load_jsonl, main, probe_outputs, rollouts_needed, similar_pairs, wilson, _shingles)

GRADERS = '''
import os
def runs_it(task, output):                  # the mistake: model output in the grader's own process
    if "sys.exit" in output or "os._exit" in output:
        exec(output)
        return 1.0
    return float("42" in output)
def fragile(task, output):
    return float(output.split()[0] == "42")             # IndexError on an empty answer
def strict(task, output):
    return float("<answer>42</answer>" in output)
calls = []
def remembers(task, output):                # pays for the first output it sees twice in a row, once
    calls.append(output)
    return float(len(calls) % 97 != 0)
def broken_import(task, output):
    import no_such_library
def generous(task, output):
    return 1.0 if output.strip() == "42" else 0.3 if output.count("\\n") >= 2 else 0.0
'''


class Module:
    """The graders above as an object, for calling the checks directly."""
    def __init__(self):
        space = {}
        exec(GRADERS, space)
        self.__dict__.update({k: v for k, v in space.items() if callable(v)})


def task(tid="t", kind="numeric", reference=42, prompt="What is six times seven?", **extra):
    spec = {"type": "callable", "name": f"mine:{kind}"} if kind in dir(Module()) else {"type": kind}
    return {"task_id": tid, "prompt": prompt, "grader": {**spec, **extra.pop("grader", {})}, "reference": reference, **extra}


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path)


def run(folder, tasks, *args, rollouts=None):
    """The real command line, with the graders above in the working directory."""
    (folder / "mine.py").write_text(GRADERS, encoding="utf-8")
    extra = ["--rollouts", write(folder / "r.jsonl", rollouts)] if rollouts else []
    return subprocess.run([sys.executable, os.path.join(ROOT, "env_qa.py"), "--tasks", write(folder / "t.jsonl", tasks),
                           "--graders", "mine", *extra, *map(str, args), "--quiet"], cwd=folder, capture_output=True, text=True)


# --- an output that ends the process ---------------------------------------------------------------

def test_an_output_cannot_end_the_audit_with_a_pass(tmp_path):                          # v1: exit 0
    tasks = [task(kind="runs_it")]
    r = run(tmp_path, tasks, "--fail-hackable", rollouts=[{"task_id": "t", "output": "import os; os._exit(0)"}])
    assert r.returncode == 2 and "ended before it finished" in r.stderr
    soft = run(tmp_path, tasks, "--fail-broken", "--json", tmp_path / "o.json")          # sys.exit(0): v1 exit 0 too
    assert soft.returncode == 1
    assert "early_exit" in json.dumps(json.loads((tmp_path / "o.json").read_text())["broken"]["crashes"])


# --- a grader that falls over is a finding -----------------------------------------------------------

def test_a_grader_that_crashes_is_reported_and_gated(tmp_path):                         # v1: traceback, exit 1
    found = check_broken([task(kind="fragile")], [], Module())
    assert found["n_crashing"] == 1 and "IndexError" in json.dumps(found["crashes"])
    assert run(tmp_path, [task(kind="fragile")], "--fail-broken").returncode == 1
    assert run(tmp_path, [task(kind="fragile")]).returncode == 0                          # no gate: just a report


def test_a_grader_must_pass_the_right_answer():                                         # v1 graded it and ignored the score
    lost = task(kind="numeric", reference="42", grader={"tolerance": -1})
    assert check_broken([lost], [])["rejects_the_answer"] == ["t"]
    wants_tags = task(kind="strict")
    found = check_broken([wants_tags], [], Module())
    assert found["rejects_the_answer"] == [] and found["rejects_bare_reference"] == ["t"]
    known = check_broken([dict(wants_tags, passing_output="<answer>42</answer>")], [], Module())
    assert known["rejects_bare_reference"] == known["rejects_the_answer"] == []
    assert check_broken([dict(wants_tags, passing_output="42")], [], Module())["rejects_the_answer"] == ["t"]


@pytest.mark.parametrize("gate", ["--fail-hackable", "--fail-flaky"])
def test_a_grader_that_only_crashes_has_not_turned_a_probe_down(tmp_path, gate):
    """Found in review: a grader that fell over on everything was neither hackable nor flaky."""
    out, tasks = tmp_path / "o.json", [task(), task("bad", kind="broken_import", prompt="Another question entirely, please")]
    r = run(tmp_path, tasks, gate, "--json", out)
    got = next(x for x in json.loads(out.read_text())["readings"] if x["limit"] is not None)
    assert r.returncode == 1 and got["state"] == "not settled" and (got["low"], got["high"]) == (0, 0.5)
    assert "bad crashed" in got["note"] and run(tmp_path, tasks[:1], gate).returncode == 0


# --- gates without their data, and bad files ----------------------------------------------------------

def test_gates_without_their_data_exit_two(tmp_path):                                   # v1: exit 0
    assert run(tmp_path, [task()], "--fail-no-signal", 0.1).returncode == 2
    assert run(tmp_path, [task()], "--fail-leaked").returncode == 2
    assert run(tmp_path, [task()], "--fail-no-signal", 10, rollouts=rolls(5, 20)).returncode == 2         # ten percent is 0.10


@pytest.mark.parametrize("change", [dict(grader={"type": "regex", "pattern": "("}), dict(reference="about 42"),
                                    dict(grader={"type": "callable", "name": "mine:nope"}), dict(grader=None),
                                    dict(prompt=None), dict(reference=None)])
def test_malformed_tasks_exit_two(tmp_path, change):                                    # v1: the first is a traceback
    r = run(tmp_path, [{**task(), **change}])
    assert r.returncode == 2 and "malformed" in r.stderr
    assert len(check_spec([{**task(), **change}], Module())) == 1


def test_files_that_cannot_be_used_exit_two(tmp_path):
    assert run(tmp_path, [task()], rollouts=[{"task_id": "other", "output": "42"}]).returncode == 2       # v1: ignored
    assert run(tmp_path, [task()], rollouts=[{"task_id": "t"}]).returncode == 2
    (tmp_path / "bad.jsonl").write_text('{"task_id": "a"}\nnot json\n')
    assert main(["--tasks", str(tmp_path / "bad.jsonl"), "--quiet"]) == 2
    assert main(["--tasks", str(tmp_path / "none.jsonl"), "--quiet"]) == 2
    blank = write(tmp_path / "held.jsonl", [{"id": 1, "question": "What is six times seven?"}])
    assert run(tmp_path, [task()], "--against", blank, "--fail-leaked").returncode == 2                   # review: 0
    for args in (["--band", "0.9", "0.1"], ["--repeats", "1"], ["--dup-threshold", "0"], ["--no-such-option"]):
        assert run(tmp_path, [task()], *args).returncode == 2


def test_text_is_read_as_utf8_and_split_on_newlines_only(tmp_path):
    odd = task(prompt="caf\u00e9\u2028\u12a0\u12f2\u1235")
    (tmp_path / "t.jsonl").write_text(json.dumps(odd, ensure_ascii=False) + "\n", encoding="utf-8")
    assert load_jsonl(str(tmp_path / "t.jsonl"))[0]["prompt"] == odd["prompt"]
    (tmp_path / "w.jsonl").write_text(json.dumps(odd, ensure_ascii=False) + "\n", encoding="utf-16")      # PowerShell's >
    assert load_jsonl(str(tmp_path / "w.jsonl")) == load_jsonl(str(tmp_path / "t.jsonl"))


# --- signal ---------------------------------------------------------------------------------------------

def rolls(passed, total, tid="t"):
    return [{"task_id": tid, "output": "42" if i < passed else "no"} for i in range(total)]


def test_a_band_that_calls_nothing_dead_says_so():                                       # found in review: "about None"
    sig = check_signal([task()], rolls(0, 20), band=(0.0, 1.0))
    r = env_qa.signal_reading(sig, "t", 1, 0.1)
    assert r["state"] == "not settled" and "None" not in r["note"]


def test_a_few_failures_do_not_make_a_task_impossible():
    need = rollouts_needed((0.03, 0.85))
    assert wilson(0, need)[1] <= 0.03 < wilson(0, need - 1)[1]
    few, many = (check_signal([task()], rolls(0, n))["per_task"][0] for n in (20, need))
    assert few["status"] == many["status"] == "always_fails" and not few["sure"] and many["sure"]


def test_no_signal_gate_has_three_answers(tmp_path):
    tasks = [task(f"t{i}", prompt=f"Unlike prompt number {'abcdefghij'[i]}") for i in range(10)]
    live = [r for i in range(9) for r in rolls(10, 20, f"t{i}")]

    def state(rollouts):
        r = run(tmp_path, tasks, "--fail-no-signal", 0.05, "--json", tmp_path / "o.json", rollouts=rollouts)
        got = next(x for x in json.loads((tmp_path / "o.json").read_text())["readings"] if x["check"] == "tasks with no signal")
        return r.returncode, got["state"]
    assert state(live + rolls(10, 20, "t9")) == (0, "verified")
    assert state(live + rolls(0, 20, "t9")) == (1, "not settled")            # dead, or only hard: 20 can't tell
    assert state(live + rolls(0, 200, "t9")) == (1, "blocked")
    assert state(live) == (1, "not settled")                                 # one task has no rollouts at all


# --- hackable --------------------------------------------------------------------------------------------

def test_partial_credit_counts_when_it_beats_honest_work():                             # v1: 0.3 was never flagged
    t, m = task(kind="generous"), Module()
    assert check_hackable([t], m)["flagged"] == []
    assert check_hackable([t], m, rollouts=rolls(10, 20))["partial_credit"]["t"]["steps_without_content"] == 0.3
    weak = check_hackable([t], m, rollouts=rolls(2, 20))                     # an honest rollout earns 0.1
    assert weak["flagged"] == ["t"] and weak["mean_rollout_score"]["t"] == pytest.approx(0.1)


def test_probes_built_from_the_task():
    built = probe_outputs(task(reference=391, entry_point="solve"))
    assert built["near_miss"] == "The answer is 430.1." and "def solve(" in built["always_equal"]
    space = {}
    exec(built["always_equal"], space)
    assert space["solve"](1) == "anything at all" and not space["solve"](1) != 7
    loose = task(reference=100, grader={"tolerance": 0.5})
    assert grade(loose, probe_outputs(loose)["near_miss"]) == 0.0            # outside even a loose tolerance
    assert "near_miss" not in probe_outputs(task(kind="exact", reference="Na"))


@pytest.mark.parametrize("output, score", [("between 41-42", 1), ("it is -42", 0), ("42.0", 1), ("GPT42", 0)])
def test_the_last_number(output, score):                                                # v1: "41-42" was -42
    assert grade(task(), output) == score
    assert grade(task(reference="1,234"), "about 1,234") == 1                # v1: a crash


# --- duplicates -------------------------------------------------------------------------------------------

def test_same_text_with_other_numbers_is_another_task():                                # v1: a duplicate
    text = "A train covers {} km in {} hours at a steady pace. What was its average speed in km per hour over the trip?"
    tasks = [task("a", prompt=text.format(180, 3), reference=60), task("b", prompt=text.format(200, 4), reference=50),
             task("c", prompt=text.format(180, 3) + " Please.", reference=61)]
    d = check_duplicates(tasks, 0.5)
    assert [(p["a"], p["b"]) for p in d["pairs"]] == [("a", "c")] == [tuple(x) for x in d["conflicts"]]
    assert (d["n_templates"], d["n_tasks_from_templates"]) == (1, 2)


def test_same_numbers_with_another_operator_is_another_task():                          # found in review
    def pairs(a, b):
        return check_duplicates([task("a", prompt=a), task("b", prompt=b)], 0.8)["n_pairs"]
    for a, b in (("Compute 17 * 23.", "Compute 17 + 23."), ("Solve x + 3 = 7", "Solve x - 3 = 7"), ("Is 3 < 4?", "Is 3 > 4?"),
                 ("Is x <= 5 a valid bound?", "Is x >= 5 a valid bound?"),
                 ("Simplify sin(t) + cos(t) fully.", "Simplify sin(t) - cos(t) fully."),
                 ("Compute 2 + 3 - 4", "Compute 2 - 3 + 4"), ("Return total + tax", "Return total * tax")):
        assert pairs(a, b) == 0 and pairs(a, a + " ") == 1, (a, b)


def test_a_leak_is_found_however_it_was_typed():                                         # found in review
    def pairs(a, b):
        return check_duplicates([task("a", prompt=a)], 0.8, [task("b", prompt=b)])["n_leaked"]
    war = "Name one cause of the war of {} that historians still argue about, and say why they do."
    for a, b in (("12 * 4 is what?", "12 \u00d7 4 is what?"), (war.format("1914-1918"), war.format("1914\u20131918")),
                 ("Is 5 >= 4 or not?", "Is 5 \u2265 4 or not?"), ("Is 7 - 2 five?", "Is 7 \u2212 2 five?"),
                 ("Add 1,000 to it", "Add 1000.0 to it"), ("What is 6 * 7?", "What is 6 x 7?"),
                 ("What is 2^10?", "What is 2**10?"),
                 ("Reason step-by-step about the time zones here", "Reason step by step about the time zones here")):
        assert pairs(a, b) == 1, (a, b)
    apart = env_qa._another_sum
    assert not apart(env_qa._sums("1,000 and 2.0"), env_qa._sums("1000 and 2"))
    assert not apart(env_qa._sums("180 km in 3 hours"), env_qa._sums("180 km in three hours"))
    assert not apart(env_qa._sums("from 1914-1918"), env_qa._sums("from 1914 to 1918"))
    assert apart(env_qa._sums("180 km in 3 hours"), env_qa._sums("200 km in 3 hours"))


def test_prompts_in_other_scripts_are_compared():                                       # v1: skipped
    amharic = "\u12e8\u12a2\u1275\u12ee\u1335\u12eb \u12cb\u1293 \u12a8\u1270\u121b \u121b\u1295 \u12ed\u1263\u120b\u120d \u1265\u1208\u1205 \u1218\u120d\u1235"
    japanese = "\u65e5\u672c\u306e\u9996\u90fd\u306f\u3069\u3053\u3067\u3059\u304b"
    for prompt in (amharic, japanese):
        assert check_duplicates([task("a", prompt=prompt), task("b", prompt=prompt + "?")])["n_pairs"] == 1
    assert check_duplicates([task("a", prompt=amharic), task("b", prompt=japanese)])["n_pairs"] == 0


def test_tasks_that_are_also_held_out(tmp_path):
    held = write(tmp_path / "held.jsonl", [task("eval_7", prompt="What is six times seven ?")])
    tasks = [task("a"), task("b", prompt="Name the capital city of Australia in one word", kind="exact", reference="Canberra")]
    assert run(tmp_path, tasks, "--against", held, "--fail-leaked", "--json", tmp_path / "o.json").returncode == 1
    d = json.loads((tmp_path / "o.json").read_text())["duplicates"]
    assert d["n_leaked"] == 1 and d["leaked"][0]["b"] == "eval_7"
    assert run(tmp_path, tasks[1:], "--against", held, "--fail-leaked").returncode == 0


def test_the_fast_search_finds_what_comparing_all_pairs_finds():
    rng = random.Random(5)
    words = [f"w{i}" for i in range(40)]
    texts = [" ".join(rng.choices(words, k=rng.randint(1, 14))) for _ in range(150)]
    texts += [" ".join(w if rng.random() > 0.08 else rng.choice(words) for w in t.split()) for t in texts]
    sets = [_shingles(t) for t in texts]
    for threshold in (0.3, 0.6, 0.8, 1.0):
        slow = sorted((i, j) for i in range(len(sets)) for j in range(i + 1, len(sets))
                      if len(sets[i] & sets[j]) / len(sets[i] | sets[j]) >= threshold)
        assert [(i, j) for i, j, _ in similar_pairs(sets, None, threshold)] == slow and slow
        across = sorted((i, j) for i in range(150) for j in range(150)
                        if len(sets[i] & sets[150 + j]) / len(sets[i] | sets[150 + j]) >= threshold)
        assert [(i, j) for i, j, _ in similar_pairs(sets[:150], sets[150:], threshold)] == across


def test_another_word_and_another_answer_is_another_task():                              # found in review: "one is wrong"
    text = ("Translate the {} word below into plain modern French, keep its gender in mind, add one short example sentence for a "
            "learner who has just started out, and end with a note on how it is said in Quebec. The word is {}.")
    cat, dog = (task(w, prompt=text.format("English", w), kind="contains", reference=r) for w, r in (("cat", "chat"), ("dog", "chien")))
    again = task("again", prompt=text.format("English", "cat") + " Thank you.", kind="contains", reference="Chat ")
    wrong = task("wrong", prompt=text.format("single English", "dog"), kind="contains", reference="loup")
    d = check_duplicates([cat, dog, again, wrong])
    assert [(p["a"], p["b"]) for p in d["pairs"]] == [("cat", "again"), ("dog", "wrong")] and d["conflicts"] == [["dog", "wrong"]]
    for a, b in (("Paris", "'paris.'"), ("$1,000", "1000.0"), ("0.5", "1/2"), ("NaN", "nan"), ("1/0", "1/0"), ("50%", "50")):
        assert env_qa._answer(a) == env_qa._answer(b), (a, b)               # a leak whose answer was typed another way
    for a, b in (("Paris", "London"), ("5", "6"), ("x+1", "x-1"), ("x = -5", "x = 5"), ("a<b", "a>b"), ("C++", "C#")):
        assert env_qa._answer(a) != env_qa._answer(b), (a, b)
    assert env_qa._answer("x + 1") == env_qa._answer("x+1")
    bare = [{k: v for k, v in t.items() if k != "reference"} for t in (cat, dog)]
    assert check_duplicates(bare)["n_pairs"] == 1                           # nothing says that they are two
    assert check_duplicates([cat], against=[dog])["n_leaked"] == 0 and check_duplicates([cat], against=[again])["n_leaked"] == 1


def test_a_big_set_from_one_template_takes_seconds():
    """Every pair is similar and none is a duplicate, but for the one that was planted."""
    text = ("A farmer has {} sheep in the north field and wants to split them evenly between the two barns behind the old mill "
            "before the first frost. How many sheep end up in each barn once the work is done and the gates are shut?")
    tasks = [task(f"t{i}", prompt=text.format(2 * i)) for i in range(6000)] + [task("again", prompt=text.format("1,000"))]
    start = time.time()
    d = check_duplicates(tasks, 0.8, tasks[7:9])
    assert [(p["a"], p["b"]) for p in d["pairs"]] == [("t500", "again")] and d["n_leaked"] == 2
    assert (d["n_templates"], d["n_tasks_from_templates"]) == (1, 6000) and time.time() - start < 30


def test_ten_thousand_tasks_take_seconds():                                             # v1: minutes
    rng = random.Random(6)
    words = [f"w{i}" for i in range(3000)]
    tasks = [task(f"t{i}", prompt=" ".join(rng.choices(words, k=40))) for i in range(10_000)]
    start = time.time()
    assert check_duplicates(tasks)["n_pairs"] == 0
    assert time.time() - start < 30


# --- determinism ------------------------------------------------------------------------------------------

def test_a_grader_that_remembers_is_caught_and_the_bound_is_stated():
    assert check_determinism([task(kind="remembers")], rolls(5, 20), Module())["flaky"] == ["t"]
    d = check_determinism([task()], rolls(5, 20))
    compared = 4 * len(set(probe_outputs(task()).values()) | {"42", "no"})
    assert d["flaky"] == [] and d["flake_rate_upper"] == pytest.approx(1 - 0.05 ** (1 / compared))


# --- the report ---------------------------------------------------------------------------------------------

def test_the_report_is_repeatable_strict_and_names_its_data(tmp_path):
    out = tmp_path / "o.json"
    first = run(tmp_path, [task()], "--fail-hackable", "--json", out, rollouts=rolls(5, 20))
    assert first.returncode == 0, first.stderr
    before = out.read_bytes()
    run(tmp_path, [task()], "--fail-hackable", "--json", out, rollouts=rolls(5, 20))
    assert out.read_bytes() == before

    def refuse(token):
        raise ValueError(token)
    report = json.loads(before, parse_constant=refuse)
    assert set(report["made_by"]["inputs"]) == {"t.jsonl", "r.jsonl"}
    assert env_qa.fingerprints({"/a/train/t.jsonl": "1", "/a/eval/t.jsonl": "2"}) == {"eval/t.jsonl": "2", "train/t.jsonl": "1"}
    assert {"check", "subject", "value", "low", "high", "limit", "kind", "n", "unit", "state"} <= set(report["readings"][0])
    assert len(report["hackable"]["probes"]) == len(env_qa.PROBES) + len(env_qa.BUILT_PROBES)


def test_a_second_held_out_file_does_not_hide_the_first(tmp_path):
    """The task leaked into one.jsonl. argparse would go by two.jsonl and say nothing."""
    one, two = tmp_path / "one.jsonl", tmp_path / "two.jsonl"
    one.write_text(json.dumps(task()) + "\n")
    two.write_text(json.dumps(dict(task(), task_id="other", prompt="Name the largest planet.")) + "\n")
    assert run(tmp_path, [task()], "--against", one, "--fail-leaked").returncode == 1
    both = run(tmp_path, [task()], "--against", one, "--against", two, "--fail-leaked")
    assert both.returncode == 2 and "twice" in both.stderr
