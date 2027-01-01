# Paired evaluation with exact retention rates

This example asks an agent for gross revenue retention, net revenue retention and gross renewal rate from small sets of synthetic contract records. The custom grader reads the saved JSON report from the trial workspace and checks each rate to one decimal place. Each rate is reported as a custom metric, and `overall` is 1 only when all three are right.

From the repository root, validate the cases and replay the grader offline:

```bash
skillevaluator tier3 validate examples/revenue-retention --strict --harbor-contract
python -m pytest tests/test_revenue_retention_example.py -q
```

With the Tier 3 Docker runtime and Codex credentials configured, use both arms:

```bash
skillevaluator tier3 evaluate examples/revenue-retention --agents codex --env-mode docker --n-attempts 2
```

Both arms receive the same records, field meanings and output schema. Only the skill arm gets the definitions in `SKILL.md`. Companies define these rates in different ways, so the example measures whether an agent follows this set of definitions. A missing report receives zero. A failed trial without an executed grader remains unscored in SkillEvaluator.

The last case is an unrelated request. Its grader checks only the saved number, so a `custom_only` run cannot show whether the agent loaded the skill.

No model has been run on this example, so it makes no claim about skill lift or difficulty. The cases are public synthetic examples. Five cases give provisional coverage under SkillEvaluator’s dataset policy. For a release decision, freeze a different set of cases before tuning the skill.
