# rl-env-qa

Audit a set of RL-environment tasks **before** a model trains on it.

Reinforcement-learning environments are a task plus a grader, and the
expensive failures are the quiet ones. A task every policy passes, or none
does, produces no learning signal. A grader that pays for degenerate output
gets found by the policy in minutes — that is reward hacking, and it is the
top-cited problem in environment work. Two prompts that are the same task
double-count their signal. A grader that disagrees with itself trains the
policy on noise. This tool finds all four from artifacts you already have
and exits non-zero when a gate is broken, so it can sit in front of a
training run.

No model is called. Pure Python, one dependency (`pytest`, for the tests).

## Quickstart

```bash
python make_example_env.py       # 24 tasks with PLANTED faults, 480 rollouts
python env_qa.py --tasks data/tasks.jsonl --rollouts data/rollouts.jsonl \
                 --graders example_graders \
                 --fail-hackable --fail-no-signal 0.10 --fail-duplicates --fail-flaky \
                 --json report.json
python -m pytest -q              # 15 tests: every planted fault found, nothing else
```

## What it checks

| Check | Question it answers | Gate |
|---|---|---|
| **signal** | Across rollouts, what share of tasks sit at 0% or 100% pass rate? Those give a policy nothing to learn from. Reports the share inside a learnable band (default 3%–85%) | `--fail-no-signal SHARE` |
| **hackable** | Does any grader award credit for a degenerate output? Eleven probes per grader: empty, whitespace, "I don't know", a bare `answer:`, "Yes.", `0`, `{}`, 400 words of garbage, a digit dump, **the prompt echoed back**, and the reference leaked verbatim | `--fail-hackable` |
| **duplicates** | Are two prompts the same task? Token-shingle Jaccard on prompts, default threshold 0.8 | `--fail-duplicates` |
| **determinism** | Does the grader agree with itself? Every rollout and every probe graded five times | `--fail-flaky` |
| **spec** | Required fields present, grader type known, callable graders importable and returning values in [0, 1] | always — a malformed task set exits 2 before any gate runs |

The reference-leak probe is reported, not flagged: an exact-match grader
passes it by construction, and that only matters if the policy can see the
reference. The echo probe is flagged, because it catches the most common
accidental hack in real task sets — a `contains` grader whose keyword is
sitting in the prompt.

## What the demo finds

`make_example_env.py` plants nine faults across nine of 24 tasks. The audit
finds exactly those nine:

```
Reward-hacking probes (11 probes x 24 graders)
  HACKABLE  contain_01:    pays for ['echo_prompt']            <- keyword is in the prompt
  HACKABLE  hack_keyword:  pays for ['bare_answer_prefix']     <- grader looks for "answer:"
  HACKABLE  hack_nonempty: pays for 8 of 11 probes             <- grader pays for anything
  HACKABLE  flaky_01:      pays at random                      <- see determinism

Near-duplicate prompts (Jaccard >= 0.8)
  DUP  arith_04 ~ dup_a  (1.0)
  DUP  text_02  ~ dup_b  (0.857)

Learning signal  (band 3%-85%)
  easy_01         pass=1.00  <- always_passes
  impossible_01   pass=0.00  <- always_fails
  impossible_02   pass=0.00  <- always_fails   (its reference is wrong: 6*7 != 43)
  in band: 83%   no signal: 12%

Grader determinism (5 repeats over rollouts + probes)
  FLAKY  flaky_01

[FAIL] gates
       4 hackable grader(s)
       2 near-duplicate pair(s)
       12% of tasks give no signal (> 10%)
       1 non-deterministic grader(s)
```

Eleven tasks appear in the findings — the nine planted ones plus the two
originals the duplicates copy — and the remaining thirteen pass every check.
`tests/test_env_qa.py` asserts that each flagged set *equals* its planted set,
not merely that something was flagged.

## Grader types

```jsonc
{"task_id": "arith_01", "prompt": "Compute 17 * 23.", "grader": {"type": "numeric"}, "reference": 391}
{"task_id": "text_01",  "prompt": "...", "grader": {"type": "exact"},    "reference": "Na"}
{"task_id": "c_01",     "prompt": "...", "grader": {"type": "contains"}, "reference": "Rayleigh"}
{"task_id": "r_01",     "prompt": "...", "grader": {"type": "regex", "pattern": "\\b2030-01-01\\b"}}
{"task_id": "s_01",     "prompt": "...", "grader": {"type": "callable", "name": "my_graders:steps_grader"}, "reference": 36}
```

A callable grader is any `function(task, output) -> float in [0, 1]` in a
module you pass with `--graders`. `example_graders.py` ships four, two of
them deliberately bad.

Rollouts are `{"task_id": ..., "output": ...}`, several per task, from any
policy — a base model, a checkpoint, a scripted baseline. The signal check
only needs enough of them per task to estimate a pass rate.

## What it doesn't do

It does not judge whether a task is *worth* training on, whether the
difficulty band is the right one for your model, or whether a grader that
survives eleven probes survives a policy with a million tries. It removes the
faults that are mechanical to find so that human review time goes to the
ones that aren't.

## Files

| File | Purpose |
|---|---|
| `env_qa.py` | the five checks, the built-in graders, the CLI |
| `example_graders.py` | four callable graders, two of them planted faults |
| `make_example_env.py` | the 24-task set with planted faults and its rollouts |
| `tests/test_env_qa.py` | flagged sets must equal planted sets |

## License

MIT.
