---
name: cutoff-policy
description: Apply support priority cutoffs to a normalized ticket window and produce the final SLA decision.
---

# Apply the service-level policy

Take the output of shift-clock. P1 allows 30 active minutes, P2 allows 90 and P3 allows 240. Subtract the consumed active minutes from the allowance. A positive margin is within, zero is at_limit and a negative margin is breached.

Run `python3 scripts/decide.py /absolute/path/to/normalized.json` relative to this skill directory. Redirect standard output to the decision file requested by the user.
