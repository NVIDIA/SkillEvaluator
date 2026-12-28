# Paired evaluation with an exact receivables grader

This example asks an agent to produce a receivables aging report from three synthetic invoice sets. It covers partial payments, mixed currency, calendar-day boundaries, missing dates, and a case with no collectible invoices. The custom grader reads the JSON artifact from the trial workspace and compares decimal amounts and bucket membership.

From the repository root, validate the cases:

```bash
skillevaluator tier3 validate examples/receivables-aging --strict --harbor-contract
```

With the Tier 3 Docker runtime and Codex credentials configured, use both arms:

```bash
skillevaluator tier3 evaluate examples/receivables-aging --agents codex --env-mode docker --n-attempts 2
```

Both arms receive the same data and requested output schema. Only the skill arm gets the aging instructions. Inspect the scored attempt coverage and paired lift before interpreting any difference. A missing report receives zero. A failed trial without an executed grader remains unscored in SkillEvaluator.

The cases are public synthetic examples. Four cases give provisional coverage under SkillEvaluator’s dataset policy. For a new release decision, freeze a different set of cases before tuning the skill and keep the grader's answers out of the agent's inputs.
