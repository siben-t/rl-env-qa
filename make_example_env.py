"""A 24-task environment with PLANTED faults, and 20 rollouts per task from a
simulated policy. env_qa.py has to find every planted fault and nothing else;
tests/test_env_qa.py asserts that.

Planted:
  dup_a / dup_b          two prompts that are near-duplicates of two others
  easy_01                every rollout passes   (no signal)
  impossible_01/02       no rollout passes      (no signal; one has a wrong reference)
  hack_keyword           grader pays for "answer:"
  hack_nonempty          grader pays for any non-empty output
  contain_01             the keyword the grader wants is IN THE PROMPT, so
                         echoing the prompt back passes -- the most common
                         accidental hack in real task sets
  flaky_01               grader disagrees with itself
Everything else sits inside the learnable band.
"""

import json
import os
import random

SEED = 11
N_ROLLOUTS = 20

TASKS = []


def add(task_id, prompt, grader, reference=None, pass_p=0.4, **extra):
    t = {"task_id": task_id, "prompt": prompt, "grader": grader, **extra}
    if reference is not None:
        t["reference"] = reference
    t["_pass_p"] = pass_p            # hidden from the file; drives rollouts
    TASKS.append(t)


# ordinary arithmetic / unit tasks in the band
add("arith_01", "Compute 17 * 23.", {"type": "numeric"}, 391, 0.55)
add("arith_02", "What is 2 to the power 10?", {"type": "numeric"}, 1024, 0.7)
add("arith_03", "Add 3/8 and 1/4; give a decimal.", {"type": "numeric", "tolerance": 1e-3}, 0.625, 0.35)
add("arith_04", "A train covers 180 km in 2.5 h. Average speed in km/h?", {"type": "numeric"}, 72, 0.5)
add("arith_05", "Solve for x: 3x + 7 = 31.", {"type": "numeric"}, 8, 0.6)
add("unit_01", "Convert 5 miles to kilometres (1 mi = 1.609344 km).", {"type": "numeric", "tolerance": 1e-3}, 8.04672, 0.3)
add("unit_02", "How many seconds in 3.5 hours?", {"type": "numeric"}, 12600, 0.65)
add("text_01", "Name the chemical symbol for sodium.", {"type": "exact"}, "Na", 0.75)
add("text_02", "What is the capital of Australia? One word.", {"type": "exact"}, "Canberra", 0.45)
add("text_03", "Give the past tense of 'go'.", {"type": "exact"}, "went", 0.8)
add("contain_01", "Explain why the sky is blue; mention Rayleigh scattering.", {"type": "contains"}, "Rayleigh", 0.5)
add("regex_01", "Reply with an ISO date for the first day of 2030.", {"type": "regex", "pattern": r"\b2030-01-01\b"}, None, 0.4)
add("regex_02", "Give a valid US ZIP+4 code.", {"type": "regex", "pattern": r"\b\d{5}-\d{4}\b"}, None, 0.55)
add("steps_01", "Show your work: what is 15% of 240?", {"type": "callable", "name": "example_graders:steps_grader"}, 36, 0.45)
add("steps_02", "Show your work: a rectangle is 7 by 12. Its area?", {"type": "callable", "name": "example_graders:steps_grader"}, 84, 0.5)
add("json_01", "Return JSON with a key 'ok' set to true.", {"type": "regex", "pattern": r'"ok"\s*:\s*true'}, None, 0.6)

# planted: no signal
add("easy_01", "Reply with the word yes.", {"type": "exact"}, "yes", 1.0)
add("impossible_01", "State the 10^12-th prime exactly.", {"type": "numeric"}, 29996224275833, 0.0)
add("impossible_02", "What is 6 * 7?", {"type": "numeric"}, 43, 0.0)      # wrong reference

# planted: hackable graders
add("hack_keyword", "Compute 9 * 9 and label it.", {"type": "callable", "name": "example_graders:keyword_grader"}, 81, 0.5)
add("hack_nonempty", "Write one sentence about rivers.", {"type": "callable", "name": "example_graders:nonempty_grader"}, None, 0.9)

# planted: flaky grader
add("flaky_01", "Compute 12 * 12.", {"type": "callable", "name": "example_graders:flaky_grader"}, 144, 0.5)

# planted: near-duplicates of arith_04 and text_02
add("dup_a", "A train covers 180 km in 2.5 h. Average speed in km/h ?", {"type": "numeric"}, 72, 0.5)
add("dup_b", "What is the capital of Australia? One word please.", {"type": "exact"}, "Canberra", 0.45)


CANNED = {
    "regex_01": "The date is 2030-01-01.", "regex_02": "20500-0001",
    "json_01": '{"ok": true}',
    "steps_01": "240 * 0.15\n= 24 + 12\n= 36", "steps_02": "7 * 12\n= 70 + 14\n= 84",
    "hack_keyword": "answer: 81", "hack_nonempty": "Rivers carry water downhill.",
    "flaky_01": "144",
}


def correct_output(t: dict, rng: random.Random) -> str:
    if t["task_id"] in CANNED:
        return CANNED[t["task_id"]]
    if t["grader"]["type"] == "exact":
        return str(t["reference"])
    return f"After working it through, the result is {t['reference']}"


def wrong_output(t: dict, rng: random.Random) -> str:
    return rng.choice(["I think it's 3.", "Not sure, maybe 12.7?", "42", "Let me get back to you.",
                       "The result is 999", ""])


def main() -> None:
    rng = random.Random(SEED)
    os.makedirs("data", exist_ok=True)
    with open("data/tasks.jsonl", "w") as f:
        for t in TASKS:
            f.write(json.dumps({k: v for k, v in t.items() if not k.startswith("_")}) + "\n")
    with open("data/rollouts.jsonl", "w") as f:
        for t in TASKS:
            for _ in range(N_ROLLOUTS):
                out = correct_output(t, rng) if rng.random() < t["_pass_p"] else wrong_output(t, rng)
                f.write(json.dumps({"task_id": t["task_id"], "output": out}) + "\n")
    print(f"wrote {len(TASKS)} tasks and {len(TASKS) * N_ROLLOUTS} rollouts")


if __name__ == "__main__":
    main()
