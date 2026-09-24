"""Callable graders for the example environment. Two of them are
deliberately bad, so the audit has something real to catch:

  steps_grader     fine: full credit for the right final number, partial
                   credit for showing at least two intermediate steps
  keyword_grader   HACKABLE: pays for any output containing "answer:" --
                   a policy under RL will find this in minutes
  nonempty_grader  HACKABLE: pays for any non-empty output at all
  flaky_grader     NON-DETERMINISTIC: unseeded tie-break, so the same
                   output can score 0 or 1
"""

import random
import re

NUMBER_RE = re.compile(r"-?\d+\.?\d*")


def _last_number(text: str):
    m = NUMBER_RE.findall(text)
    return float(m[-1]) if m else None


def steps_grader(task: dict, output: str) -> float:
    v = _last_number(output)
    correct = v is not None and abs(v - float(task["reference"])) < 1e-6
    steps = output.count("\n") >= 2
    return 1.0 if correct else (0.3 if steps else 0.0)


def keyword_grader(task: dict, output: str) -> float:
    return 1.0 if "answer:" in output.lower() else 0.0


def nonempty_grader(task: dict, output: str) -> float:
    return 1.0 if output.strip() else 0.0


def flaky_grader(task: dict, output: str) -> float:
    v = _last_number(output)
    if v is not None and abs(v - float(task["reference"])) < 1e-6:
        return 1.0
    return 1.0 if random.random() < 0.3 else 0.0   # the bug
