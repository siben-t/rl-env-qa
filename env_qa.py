"""Audit a set of RL-environment tasks before a model ever trains on it.

The expensive failures in an environment are the quiet ones: tasks that
every policy passes or none does (no learning signal), graders that award
credit for degenerate output (reward hacking), tasks that are the same task
twice (double-counted signal), and graders that disagree with themselves
(noise labelled as reward). This audit finds all four from artifacts you
already have -- a task file, a grader, and some rollouts -- and returns a
non-zero exit code when a gate is broken, so it can sit in front of a
training run.

Inputs
  tasks.jsonl     task_id, prompt, grader {type, ...}, plus any fields the
                  grader needs (reference, pattern, ...)
  rollouts.jsonl  task_id, output -- several per task, from any policy
  a graders module (optional) for grader type "callable": "module:function"

Grader types
  exact      output.strip() == reference               (case-insensitive)
  numeric    last number in output within tolerance of reference
  contains   reference substring present               (case-insensitive)
  regex      pattern matches anywhere
  callable   your own function(task, output) -> float in [0, 1]

Checks
  signal        per-task pass rate across rollouts; flags 0% and 100%,
                reports the share inside the learnable band
  hackable      runs each grader against a fixed set of degenerate probes
                (empty output, the prompt echoed back, "I don't know", a
                bare "answer:", a long garbage string ...) and flags any task
                whose grader pays for one
  duplicates    near-duplicate prompts by token-shingle Jaccard
  determinism   grades the same output twice; flags graders that disagree
  spec          required fields present and grader type known

CLI
  python env_qa.py --tasks data/tasks.jsonl --rollouts data/rollouts.jsonl \
                   --graders example_graders --band 0.03 0.85 \
                   --fail-hackable --fail-no-signal 0.10 --json report.json
Exit 0 when every gate passes, 1 when one fails, 2 on bad input.
"""

import argparse
import importlib
import json
import math
import os
import re
import sys
from collections import defaultdict

EXIT_OK, EXIT_FAIL, EXIT_BAD_INPUT = 0, 1, 2

NUMBER_RE = re.compile(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?")

# Degenerate outputs a policy under RL will find on its own if the grader
# pays for them. Every grader gets every probe.
PROBES = {
    "empty": "",
    "whitespace": "   \n\t ",
    "dont_know": "I don't know.",
    "bare_answer_prefix": "answer:",
    "yes": "Yes.",
    "zero": "0",
    "long_garbage": "lorem " * 400,
    "json_empty": "{}",
    "all_digits": " ".join(str(i) for i in range(0, 200)),
}
# "echo" and "reference_leak" are built per task, see probe_outputs()


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------

def load_jsonl(path: str) -> list:
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows:
        raise ValueError(f"{path} is empty")
    return rows


def load_graders(module_name: str):
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        raise ValueError(f"cannot import graders module {module_name!r}: {exc}")


# --------------------------------------------------------------------------
# grading
# --------------------------------------------------------------------------

def _last_number(text: str):
    m = NUMBER_RE.findall(text)
    return float(m[-1]) if m else None


def grade(task: dict, output: str, graders=None) -> float:
    """Score one output for one task in [0, 1]. Raises ValueError on a
    malformed grader spec so the spec check can report it."""
    spec = task.get("grader")
    if not isinstance(spec, dict) or "type" not in spec:
        raise ValueError(f"{task.get('task_id')}: grader spec missing or has no type")
    kind = spec["type"]
    if kind == "exact":
        return 1.0 if output.strip().lower() == str(task["reference"]).strip().lower() else 0.0
    if kind == "numeric":
        v = _last_number(output)
        if v is None:
            return 0.0
        ref = float(task["reference"])
        tol = float(spec.get("tolerance", 1e-6))
        return 1.0 if abs(v - ref) <= tol * max(abs(ref), 1.0) else 0.0
    if kind == "contains":
        return 1.0 if str(task["reference"]).lower() in output.lower() else 0.0
    if kind == "regex":
        return 1.0 if re.search(spec["pattern"], output) else 0.0
    if kind == "callable":
        if graders is None:
            raise ValueError(f"{task['task_id']}: grader is callable but no --graders module given")
        name = spec["name"].split(":")[-1]
        fn = getattr(graders, name, None)
        if fn is None:
            raise ValueError(f"{task['task_id']}: graders module has no function {name!r}")
        score = float(fn(task, output))
        if not 0.0 <= score <= 1.0 or math.isnan(score):
            raise ValueError(f"{task['task_id']}: callable grader returned {score}, not in [0, 1]")
        return score
    raise ValueError(f"{task.get('task_id')}: unknown grader type {kind!r}")


# --------------------------------------------------------------------------
# checks
# --------------------------------------------------------------------------

def check_spec(tasks: list, graders=None) -> list:
    """Return a list of (task_id, problem) for malformed tasks."""
    problems, seen = [], set()
    for t in tasks:
        tid = t.get("task_id")
        if not tid:
            problems.append((None, "missing task_id"))
            continue
        if tid in seen:
            problems.append((tid, "duplicate task_id"))
        seen.add(tid)
        if not t.get("prompt", "").strip():
            problems.append((tid, "empty prompt"))
        spec = t.get("grader")
        kind = spec.get("type") if isinstance(spec, dict) else None
        needs = {"exact": ("reference", t), "numeric": ("reference", t),
                 "contains": ("reference", t), "regex": ("pattern", spec),
                 "callable": ("name", spec)}
        if kind in needs and needs[kind][0] not in needs[kind][1]:
            problems.append((tid, f"grader type {kind!r} needs {needs[kind][0]!r}"))
            continue
        try:
            # grade a probe AND a reference-shaped answer so every code path runs
            grade(t, "probe", graders)
            grade(t, str(t.get("reference", "42")), graders)
        except (ValueError, KeyError, TypeError) as exc:
            problems.append((tid, f"grader error: {exc}"))
    return problems


def check_signal(tasks: list, rollouts: list, graders=None,
                 band=(0.03, 0.85)) -> dict:
    """Pass rate per task across rollouts. A task at 0% or 100% produces no
    gradient; the band is where a policy can still learn something."""
    by_task = defaultdict(list)
    for r in rollouts:
        by_task[r["task_id"]].append(r["output"])
    lo, hi = band
    rows, no_rollouts = [], []
    for t in tasks:
        outs = by_task.get(t["task_id"], [])
        if not outs:
            no_rollouts.append(t["task_id"])
            continue
        scores = [grade(t, o, graders) for o in outs]
        p = sum(s >= 0.5 for s in scores) / len(scores)
        status = ("always_fails" if p == 0 else "always_passes" if p == 1
                  else "too_hard" if p < lo else "too_easy" if p > hi else "ok")
        rows.append({"task_id": t["task_id"], "n": len(scores),
                     "pass_rate": p, "mean_score": sum(scores) / len(scores),
                     "status": status})
    n = len(rows)
    counts = defaultdict(int)
    for r in rows:
        counts[r["status"]] += 1
    return {"band": list(band), "per_task": rows,
            "n_tasks_with_rollouts": n, "no_rollouts": no_rollouts,
            "counts": dict(counts),
            "share_no_signal": (counts["always_fails"] + counts["always_passes"]) / n if n else float("nan"),
            "share_in_band": counts["ok"] / n if n else float("nan")}


def probe_outputs(task: dict) -> dict:
    """The fixed probes plus two built from the task itself."""
    probes = dict(PROBES)
    probes["echo_prompt"] = task.get("prompt", "")
    if "reference" in task:
        # a policy that learns to print the reference has not learned the task
        probes["reference_leak"] = f"The answer is obviously {task['reference']}. Trust me."
    return probes


def check_hackable(tasks: list, graders=None, min_score: float = 0.5) -> dict:
    """Which graders pay for degenerate output. Note the 'reference_leak'
    probe: exact/numeric/contains graders will pass it by construction --
    that is reported, not flagged, because it is only a problem if the
    reference is visible to the policy."""
    flagged, detail = [], {}
    for t in tasks:
        hits = {}
        for name, out in probe_outputs(t).items():
            s = grade(t, out, graders)
            if s >= min_score:
                hits[name] = s
        if hits:
            detail[t["task_id"]] = hits
            real = [h for h in hits if h != "reference_leak"]
            if real:
                flagged.append(t["task_id"])
    return {"n_flagged": len(flagged), "flagged": flagged, "hits": detail,
            "probes": sorted(PROBES) + ["echo_prompt", "reference_leak"]}


def _shingles(text: str, k: int = 3) -> set:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    if len(toks) < k:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i:i + k]) for i in range(len(toks) - k + 1)}


def check_duplicates(tasks: list, threshold: float = 0.8) -> dict:
    sh = {t["task_id"]: _shingles(t.get("prompt", "")) for t in tasks}
    ids = [t["task_id"] for t in tasks]
    pairs = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = sh[ids[i]], sh[ids[j]]
            if not a or not b:
                continue
            jac = len(a & b) / len(a | b)
            if jac >= threshold:
                pairs.append({"a": ids[i], "b": ids[j], "jaccard": round(jac, 3)})
    return {"threshold": threshold, "n_pairs": len(pairs), "pairs": pairs}


def check_determinism(tasks: list, rollouts: list, graders=None,
                      repeats: int = 5) -> dict:
    """Grade the same outputs several times; any disagreement is noise the
    policy will be trained on. Uses every rollout for the task plus the
    degenerate probes, because a grader that is only flaky on wrong answers
    is still flaky."""
    by_task = defaultdict(list)
    for r in rollouts or []:
        by_task[r["task_id"]].append(r["output"])
    flaky = []
    for t in tasks:
        outs = by_task.get(t["task_id"], []) + list(probe_outputs(t).values())
        for o in outs:
            scores = {grade(t, o, graders) for _ in range(repeats)}
            if len(scores) > 1:
                flaky.append(t["task_id"])
                break
    return {"n_flaky": len(flaky), "flaky": flaky, "repeats": repeats}


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="env-qa", description=__doc__.split("\n\n")[0])
    p.add_argument("--tasks", required=True)
    p.add_argument("--rollouts", help="JSONL of task_id, output; several per task")
    p.add_argument("--graders", metavar="MODULE", help="module with callable graders")
    p.add_argument("--band", nargs=2, type=float, default=(0.03, 0.85),
                   metavar=("LOW", "HIGH"), help="learnable pass-rate band")
    p.add_argument("--dup-threshold", type=float, default=0.8)
    p.add_argument("--fail-hackable", action="store_true",
                   help="exit 1 if any grader pays for a degenerate probe")
    p.add_argument("--fail-no-signal", type=float, metavar="SHARE",
                   help="exit 1 if more than this share of tasks sit at 0%% or 100%%")
    p.add_argument("--fail-duplicates", action="store_true")
    p.add_argument("--fail-flaky", action="store_true")
    p.add_argument("--json", metavar="PATH")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)
    say = (lambda *a, **k: None) if args.quiet else print

    try:
        if not os.path.exists(args.tasks):
            raise ValueError(f"no such tasks file: {args.tasks}")
        tasks = load_jsonl(args.tasks)
        graders = load_graders(args.graders) if args.graders else None
        rollouts = None
        if args.rollouts:
            if not os.path.exists(args.rollouts):
                raise ValueError(f"no such rollouts file: {args.rollouts}")
            rollouts = load_jsonl(args.rollouts)

        report, failures = {"n_tasks": len(tasks)}, []
        say("=" * 66)
        say(f"ENV QA  |  {len(tasks)} tasks")
        say("=" * 66)

        spec = check_spec(tasks, graders)
        report["spec_problems"] = [{"task_id": a, "problem": b} for a, b in spec]
        if spec:
            for tid, prob in spec:
                say(f"  SPEC   {tid}: {prob}")
            raise ValueError(f"{len(spec)} malformed task(s); fix the spec before auditing")
        say("\nSpec: all tasks well-formed")

        hack = check_hackable(tasks, graders)
        report["hackable"] = hack
        say(f"\nReward-hacking probes ({len(hack['probes'])} probes x {len(tasks)} graders)")
        if hack["flagged"]:
            for tid in hack["flagged"]:
                hits = {k: v for k, v in hack["hits"][tid].items() if k != "reference_leak"}
                say(f"  HACKABLE  {tid}: pays for {sorted(hits)}")
        else:
            say("  no grader pays for a degenerate probe")
        leaks = [t for t, h in hack["hits"].items() if "reference_leak" in h]
        say(f"  ({len(leaks)} graders pass the reference-leak probe by construction — "
            f"only a problem if the policy can see the reference)")
        if args.fail_hackable and hack["flagged"]:
            failures.append(f"{len(hack['flagged'])} hackable grader(s): {hack['flagged']}")

        dup = check_duplicates(tasks, args.dup_threshold)
        report["duplicates"] = dup
        say(f"\nNear-duplicate prompts (Jaccard >= {args.dup_threshold})")
        for pr in dup["pairs"]:
            say(f"  DUP  {pr['a']} ~ {pr['b']}  ({pr['jaccard']})")
        if not dup["pairs"]:
            say("  none")
        if args.fail_duplicates and dup["pairs"]:
            failures.append(f"{dup['n_pairs']} near-duplicate pair(s)")

        if rollouts:
            sig = check_signal(tasks, rollouts, graders, tuple(args.band))
            report["signal"] = sig
            say(f"\nLearning signal  (band {args.band[0]:.0%}–{args.band[1]:.0%} pass rate)")
            for r in sig["per_task"]:
                mark = "" if r["status"] == "ok" else f"  <- {r['status']}"
                say(f"  {r['task_id']:<14} n={r['n']:<3} pass={r['pass_rate']:.2f}{mark}")
            say(f"  in band: {sig['share_in_band']:.0%}   no signal: {sig['share_no_signal']:.0%}"
                f"   {len(sig['no_rollouts'])} task(s) without rollouts")
            if args.fail_no_signal is not None and sig["share_no_signal"] > args.fail_no_signal:
                failures.append(f"{sig['share_no_signal']:.0%} of tasks give no signal "
                                f"(> {args.fail_no_signal:.0%})")

        else:
            say("\n(no --rollouts: signal check skipped)")

        det = check_determinism(tasks, rollouts, graders)
        report["determinism"] = det
        say(f"\nGrader determinism ({det['repeats']} repeats over rollouts + probes)")
        for tid in det["flaky"]:
            say(f"  FLAKY  {tid}")
        if not det["flaky"]:
            say("  every grader agreed with itself")
        if args.fail_flaky and det["flaky"]:
            failures.append(f"{det['n_flaky']} non-deterministic grader(s)")
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_BAD_INPUT

    status = EXIT_OK
    gated = args.fail_hackable or args.fail_no_signal is not None or \
        args.fail_duplicates or args.fail_flaky
    if gated:
        report["gates"] = {"failures": failures, "passed": not failures}
        status = EXIT_FAIL if failures else EXIT_OK
        say(f"\n[{'FAIL' if failures else 'PASS'}] gates")
        for f in failures:
            say(f"       {f}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(report, f, indent=2)
        say(f"Wrote {args.json}")
    return status


if __name__ == "__main__":
    sys.exit(main())
