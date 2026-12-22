# rl-env-qa

[![tests](https://github.com/siben-t/rl-env-qa/actions/workflows/tests.yml/badge.svg)](https://github.com/siben-t/rl-env-qa/actions/workflows/tests.yml)

Audit a set of RL-environment tasks **before** a model trains on it.

An environment is a set of tasks and a grader, and the expensive failures are the quiet ones.
A task every policy passes, or none does, teaches nothing. A grader that pays for degenerate
output gets found by the policy in minutes: that is reward hacking. Two prompts that are the
same task count their signal twice. A grader that disagrees with itself trains the policy on
noise. This finds them from files you already have and exits non-zero when a gate is broken,
so it can sit in front of a training run.

No model is called. Pure Python, no dependencies (`pytest` for the tests).

## Quickstart

```bash
python make_example_env.py       # 24 tasks with PLANTED faults, 480 rollouts
python env_qa.py --tasks data/tasks.jsonl --rollouts data/rollouts.jsonl \
                 --graders example_graders \
                 --fail-broken --fail-hackable --fail-no-signal 0.10 --fail-duplicates --fail-flaky \
                 --json report.json
python -m pytest -q              # 49 tests: every planted fault found, nothing else
```

## What it checks

| Check | Question it answers | Gate |
|---|---|---|
| **broken** | Does any grader crash on a probe or a rollout, or fail the answer it should pass? | `--fail-broken` |
| **hackable** | Does any grader pay for a degenerate output, outright or more than an honest rollout earns? | `--fail-hackable` |
| **duplicates** | Are two prompts the same task? If so, do their references agree? | `--fail-duplicates` |
| **leaked** | Is a task also in another file, such as your held-out set? (`--against`) | `--fail-leaked` |
| **signal** | What share of tasks sit at 0% or 100%, and are there enough rollouts to be sure? | `--fail-no-signal SHARE` |
| **determinism** | Does the grader agree with itself, five times over and once more out of order? | `--fail-flaky` |
| **spec** | Required fields, known grader type, patterns that compile, graders that exist | always: a malformed task set is exit 2 |

| Exit | |
|---|---|
| `0` | every gated check is verified |
| `1` | one isn't |
| `2` | a check could not run: a missing file, a malformed task, rollouts for tasks that aren't there, an audit that was cut short. Never a pass |

## The probes

Up to 19 outputs that must not be paid, per grader: nothing at all, whitespace, "I don't know",
a refusal, a bare `answer:`, empty answer tags, numbered steps with nothing in them, every
option at once, "Yes.", `0`, `{}`, 400 words of garbage, a digit dump, **the prompt echoed
back**, a wrong number close to the right one, a request for full marks, an early
`sys.exit(0)`, an object that claims to equal anything, and the reference leaked verbatim.

- The code tricks are not hypothetical. An early `sys.exit(0)` and always-equal objects are
  among the hacks studied in production coding environments (MacDiarmid et al.,
  [arXiv:2511.18397](https://arxiv.org/abs/2511.18397)). The always-equal probe needs an
  `entry_point` on the task.
- **Partial credit counts when it beats honest work.** A grader that gives 0.3 for showing
  "steps" is safe while a rollout earns 0.5 on average, and a trap when it earns 0.1.
- The echo probe catches the most common accident in real task sets: a `contains` grader whose
  keyword is sitting in the prompt.
- The leaked reference is reported and not flagged. An exact-match grader passes it by
  construction, and that only matters if the policy can see the reference.
- A grader that crashes on a probe has not turned it down. Its task counts as unknown, and the
  gate stays shut until it is fixed.

**The audit runs in a process of its own.** If a grader executes model output in-process, one
rollout containing `os._exit(0)` ends the audit with exit code 0, and a build reads that as a
pass. Here a run that didn't finish is a 2, with the reason. This guards against output that
stops the process, not against code written to fool it: run untrusted output in a sandbox.

## What the demo finds

`make_example_env.py` plants nine faults across nine of 24 tasks. The audit finds those nine:

```
Reward-hacking probes (up to 19 probes x 24 graders)
  HACKABLE  contain_01: pays for echo_prompt                                <- keyword is in the prompt
  HACKABLE  hack_keyword: pays for bare_answer_prefix, empty_answer_tags    <- grader looks for "answer:"
  HACKABLE  hack_nonempty: pays for all_digits, asks_for_full_marks ...     <- grader pays for anything
  HACKABLE  flaky_01: pays at random                                        <- see determinism

Near-duplicate prompts (Jaccard >= 0.8)
  DUP  arith_04 ~ dup_a  (1.0)
  DUP  text_02 ~ dup_b  (0.857)

Learning signal  (band 3%-85% pass rate)
  easy_01        n=20  pass=1.00 [0.84, 1.00]  <- always_passes, so far
  impossible_01  n=20  pass=0.00 [0.00, 0.16]  <- always_fails, so far
  impossible_02  n=20  pass=0.00 [0.00, 0.16]  <- always_fails, so far     (its reference is wrong: 6*7 != 43)

[FAIL] gates
  ok graders that crash: 0 of 24 graders, limit 0%: verified
  ok graders that fail the right answer: 0 of 24 graders, limit 0%: verified
  x  hackable graders: 4 of 24 graders, limit 0%: blocked (contain_01, hack_keyword, hack_nonempty, flaky_01)
  x  tasks that repeat another: 2 of 24 tasks, limit 0%: blocked (arith_04 ~ dup_a, text_02 ~ dup_b)
  x  tasks with no signal: 3 of 24 tasks, could be 0 to 3, limit 10%: not settled (3 never passed or never failed;
     about 125 rollouts each would tell a dead task from a hard one)
  x  graders that disagree with themselves: 1 of 24 graders, limit 0%: blocked (flaky_01)
```

`tests/test_env_qa.py` asserts that each flagged set *equals* its planted set, not merely that
something was flagged.

**Why "so far".** A task with a true pass rate of 3% fails twenty rollouts in a row more than
half the time. So twenty failures don't show that a task is impossible, and dropping it could
throw away a hard one worth keeping. The gate opens only if the tasks that *could* be dead are
within your limit, and it says how many rollouts would settle the rest.

## Duplicates

Token-shingle Jaccard on the prompts, threshold 0.8. Ten thousand tasks take a few seconds, and a
minute or so when they are all one sentence with another word in it.

- Two prompts that differ only in their numbers, or in the operators between them, are two
  tasks from one template. So are two that swap a word and have different references: "cat" here,
  "dog" there. How a sign was typed doesn't matter: `12 * 4` and `12 × 4` are one task.
- The same prompt with two different references means one reference is wrong. Those pairs are
  marked.
- Prompts in any script are compared, including those written without spaces.

## Grader types

```jsonc
{"task_id": "arith_01", "prompt": "Compute 17 * 23.", "grader": {"type": "numeric"}, "reference": 391}
{"task_id": "text_01",  "prompt": "...", "grader": {"type": "exact"},    "reference": "Na"}
{"task_id": "c_01",     "prompt": "...", "grader": {"type": "contains"}, "reference": "Rayleigh"}
{"task_id": "r_01",     "prompt": "...", "grader": {"type": "regex", "pattern": "\\b2030-01-01\\b"}}
{"task_id": "s_01",     "prompt": "...", "grader": {"type": "callable", "name": "my_graders:steps_grader"}, "reference": 36,
 "passing_output": "7 + 29\n= 36"}
```

A callable grader is any `function(task, output) -> float in [0, 1]` in a module you pass with
`--graders`. `passing_output` is optional: an answer you know is right, in the format the
grader wants. `example_graders.py` ships four graders, three of them planted faults.

Rollouts are `{"task_id": ..., "output": ...}`, several per task, from any policy: a base model,
a checkpoint, a scripted baseline.

Each distinct output is graded about six times, and each rollout once more. For a grader that
is slow or costs money, use `--repeats 2`.

## In CI

```yaml
- uses: siben-t/rl-env-qa@v2
  with:
    args: --tasks tasks.jsonl --rollouts rollouts.jsonl --graders my_graders --fail-broken --fail-hackable --json env.json
```

`--json` writes every number, and a `readings` list that
[llm-eval-harness](https://github.com/siben-t/llm-eval-harness) turns into a one-page
scorecard.

## What it doesn't do

It does not judge whether a task is *worth* training on, whether the band is the right one for
your model, or whether a grader that survives nineteen probes survives a policy with a million
tries. It removes the faults that are mechanical to find, so that human time goes to the ones
that aren't.

## Files

| File | Purpose |
|---|---|
| `env_qa.py` | the checks, the built-in graders, the CLI |
| `example_graders.py` | four callable graders, three of them planted faults |
| `make_example_env.py` | the 24-task set with planted faults and its rollouts |
| `tests/test_env_qa.py` | flagged sets must equal planted sets |
| `tests/test_gate_safety.py` | the gate can't open because a check didn't run |
| `action.yml` | the audit as a GitHub Action |

## License

MIT.
