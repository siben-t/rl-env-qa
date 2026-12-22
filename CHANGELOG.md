# Changelog

## 2.1 (2026-12-21)

- An option given twice is an error. Of two `--against` files only the last was compared, so a task
  leaked into the first went unseen, and `--fail-leaked` exited 0.

## 2.0 (2026-12-21)

**Fixed: gates that opened when they shouldn't**
- An output could end the audit with a pass. A grader that runs model output in-process, given a
  rollout with `os._exit(0)`, stopped the audit with exit code 0. The audit now runs in a
  process of its own, and a run that didn't finish is a 2.
- `--fail-no-signal` without rollouts was skipped, and the run exited 0. It exits 2.
- Tasks without rollouts were left out of the share the signal gate looks at. They count as
  tasks that could have no signal.
- Rollouts for tasks that aren't in the task file were ignored. They are an error.

**Fixed: findings**
- A grader that crashed on an odd output stopped the audit with a traceback. It is a finding, and
  until it is fixed nobody knows whether that grader is hackable or flaky, so those gates stay
  shut too.
- A grader that fails its own reference answer was graded, and the score ignored.
- A task was called impossible after a handful of failures. Each pass rate has an interval, and
  the report says how many rollouts would settle it.
- Prompts from one template with different numbers, operators or answers were called duplicates.
  Prompts without Latin letters were never compared.
- The numeric grader read "41-42" as −42 and "1,234" as 234.
- An invalid pattern ended in a traceback. It is a malformed task.
- Partial credit under 0.5 was never flagged, even where honest rollouts earn less.

**New**
- Six more fixed probes, among them empty answer tags, steps with no content and an early
  `sys.exit(0)`, and two built from the task: a near miss and an always-equal object.
- `--fail-broken`, `--against` and `--fail-leaked`, `passing_output`, `--repeats`.
- Duplicates with different references are marked: one of them is wrong.
- A last grading out of order, which catches a grader that remembers, and an upper limit on
  how often a steady-looking grader could still disagree with itself.
- Duplicate search over 10,000 tasks in seconds, not minutes. Each task that repeats an earlier
  one is listed once.
- A GitHub Action, and a `readings` list for the one-page scorecard in llm-eval-harness.

## 1.0 (2026-09-24)

First release.
