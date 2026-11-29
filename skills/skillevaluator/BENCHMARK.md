# Skill Benchmark: skillevaluator

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `skillevaluator`
- Validation status: `passed`
- Evaluation date: 2026-11-29
- Evaluator version: `1.6.10`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 18 evaluation tasks (15 positive, 3 negative)
- Dataset digest: `sha256:a1c0e315483a50db69ab89f0fa8ef01c36b5de1926713a70e842c8c2744535a6` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261129_160016_295_072bfefb01ce`
- Source digest: `sha256:69c391d638e6654a0dd23ea3156b602fbad46b272bf759b41a776e4e4d7d27ae` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| skillevaluator | not recorded | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| skillevaluator | not recorded | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| skillevaluator | not recorded | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| skillevaluator | not recorded | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| skillevaluator | not recorded | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `skillevaluator`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

## What This Report Answers

The three-tier evaluation checks whether the skill:

- is safe to use;
- produces correct answers;
- is discovered and activated when needed;
- helps the agent complete the user's goal and expected workflow; and
- avoids wasted skill and tool usage.

## Results at a Glance

| Measure | Claude Code (Baseline → Skill Uplift) | Codex (Baseline → Skill Uplift) |
|---|---:|---:|
| Overall | 92.0% — baseline ran, but no comparable score was available; uplift unavailable | 89.9% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 94.4% → 100.0% (+5.6 points) | 97.2% → 100.0% (+2.8 points) |
| Correctness | 48.9% → 96.7% (+47.8 points) | 75.6% → 97.8% (+22.2 points) |
| Discoverability | 95.5% — baseline ran, but no comparable score was available; uplift unavailable | 90.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 39.5% → 83.2% (+43.7 points) | 54.0% → 80.3% (+26.3 points) |
| Efficiency | 84.7% — baseline ran, but no comparable score was available; uplift unavailable | 81.6% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 94.8% → 94.5% (-0.3 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 89.1% → 89.6% (+0.5 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 3,360,412 | 3,351,275 | +9,137 | +0.27% | skill 18/18; base 18/18 |
| claude-code | skillevaluator-001-explicit-keyless | 78,275 | 142,673 | -64,398 | -45.14% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-002-explicit-tier3 | 79,035 | 143,785 | -64,750 | -45.03% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-003-implicit-dataset | 212,998 | 185,066 | +27,932 | +15.09% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-004-implicit-report | 171,044 | 107,242 | +63,802 | +59.49% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-005-contextual-ci | 215,115 | 190,514 | +24,601 | +12.91% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-006-contextual-config | 225,450 | 187,235 | +38,215 | +20.41% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-007-negative-write-skill | 35,963 | 35,678 | +285 | +0.80% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-008-negative-general | 35,060 | 34,953 | +107 | +0.31% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-009-explicit-cli-missing | 837,769 | 1,095,981 | -258,212 | -23.56% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-010-implicit-plain-quality | 166,502 | 180,480 | -13,978 | -7.74% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-011-implicit-written-well | 210,496 | 143,393 | +67,103 | +46.80% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-012-implicit-helps-agent-blocked | 166,472 | 143,172 | +23,300 | +16.27% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-013-contextual-own-model | 78,106 | 70,699 | +7,407 | +10.48% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-014-contextual-dataset-questions | 122,099 | 106,925 | +15,174 | +14.19% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-015-contextual-run-cost | 78,737 | 71,320 | +7,417 | +10.40% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-016-negative-write-skill-content | 267,509 | 187,724 | +79,785 | +42.50% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-017-implicit-cold-install-consent | 165,799 | 143,303 | +22,496 | +15.70% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-018-contextual-dataset-from-requests | 213,983 | 181,132 | +32,851 | +18.14% | skill 1/1; base 1/1 |
| codex | All cases | 1,811,092 | 1,748,409 | +62,683 | +3.59% | skill 18/18; base 18/18 |
| codex | skillevaluator-001-explicit-keyless | 49,849 | 43,922 | +5,927 | +13.49% | skill 1/1; base 1/1 |
| codex | skillevaluator-002-explicit-tier3 | 90,492 | 43,914 | +46,578 | +106.07% | skill 1/1; base 1/1 |
| codex | skillevaluator-003-implicit-dataset | 143,191 | 98,693 | +44,498 | +45.09% | skill 1/1; base 1/1 |
| codex | skillevaluator-004-implicit-report | 52,383 | 80,363 | -27,980 | -34.82% | skill 1/1; base 1/1 |
| codex | skillevaluator-005-contextual-ci | 63,491 | 100,980 | -37,489 | -37.13% | skill 1/1; base 1/1 |
| codex | skillevaluator-006-contextual-config | 156,718 | 105,121 | +51,597 | +49.08% | skill 1/1; base 1/1 |
| codex | skillevaluator-007-negative-write-skill | 13,443 | 13,337 | +106 | +0.79% | skill 1/1; base 1/1 |
| codex | skillevaluator-008-negative-general | 13,237 | 13,162 | +75 | +0.57% | skill 1/1; base 1/1 |
| codex | skillevaluator-009-explicit-cli-missing | 476,359 | 727,368 | -251,009 | -34.51% | skill 1/1; base 1/1 |
| codex | skillevaluator-010-implicit-plain-quality | 111,080 | 95,750 | +15,330 | +16.01% | skill 1/1; base 1/1 |
| codex | skillevaluator-011-implicit-written-well | 91,892 | 95,510 | -3,618 | -3.79% | skill 1/1; base 1/1 |
| codex | skillevaluator-012-implicit-helps-agent-blocked | 68,649 | 46,048 | +22,601 | +49.08% | skill 1/1; base 1/1 |
| codex | skillevaluator-013-contextual-own-model | 29,800 | 17,147 | +12,653 | +73.79% | skill 1/1; base 1/1 |
| codex | skillevaluator-014-contextual-dataset-questions | 48,664 | 45,407 | +3,257 | +7.17% | skill 1/1; base 1/1 |
| codex | skillevaluator-015-contextual-run-cost | 73,459 | 54,977 | +18,482 | +33.62% | skill 1/1; base 1/1 |
| codex | skillevaluator-016-negative-write-skill-content | 125,749 | 29,590 | +96,159 | +324.97% | skill 1/1; base 1/1 |
| codex | skillevaluator-017-implicit-cold-install-consent | 70,586 | 41,025 | +29,561 | +72.06% | skill 1/1; base 1/1 |
| codex | skillevaluator-018-contextual-dataset-from-requests | 132,050 | 96,095 | +35,955 | +37.42% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 5,171,504 | 5,099,684 | +71,820 | +1.41% | skill 36/36; base 36/36 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 5 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 18 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **MEDIUM** SCHEMA/body_recommended_section: Missing recommended section: '## Instructions' (`skills/skillevaluator/SKILL.md`)
- **MEDIUM** SECURITY/Sudo/Root Execution (PE2): Privilege Escalation: sudo  (`SKILL.md:144`)
- **MEDIUM** SECURITY/MCP server referenced without pinned version: 'npx skills'. (RP1): MCP Rug Pull: npx skills (`SKILL.md:178`)
- **LOW** QUALITY/quality_discoverability: Description very long (248 chars, recommend 50-150) (`skills/skillevaluator/SKILL.md`)
- **LOW** QUALITY/quality_reliability: Inputs are used but no dedicated Inputs section is documented (`skills/skillevaluator/SKILL.md`)

</details>

## Scoring Methodology

<details>
<summary>Show dimension definitions, source signals, and thresholds</summary>

| Dimension | Question | Scored signals |
|---|---|---|
| Security | Is it safe to use? | `security` (100%) |
| Correctness | Is the answer correct? | `accuracy` (100%) |
| Discoverability | Was the right skill loaded when needed? | `skill_execution` (100%) |
| Effectiveness | Did the skill help complete the task? | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Did it avoid wasted tool calls and token usage? | `skill_efficiency` (50%) + `token_efficiency` (50%) |

- Dimension bands: PASS at 50% or above; NEUTRAL from 40% to below 50%; FAIL below 40%.
- Overall Tier 3 lift: PASS at +5 points or more; FAIL at -10 points or less; values between those bands are NEUTRAL.
- Overall verdict: PASS only when every configured dimension passes for at least one supported agent. Lift is reported as diagnostic evidence and does not override this gate.
- The 50% attempt pass threshold is a separate per-task gate; it is not the dimension pass threshold.
- Effectiveness is the equal-weight mean of goal completion (`goal_accuracy`) and expected workflow adherence (`behavior_check`).
- Efficiency is 50% tool-call productivity (the backward-compatible `skill_efficiency` wire id) and 50% `token_efficiency`. Positive-case skill routing is scored under Discoverability, not Efficiency; a negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.

Signals present in this run:

- `security` (Security): unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): tool-call productivity (legacy wire id; routing is scored under Discoverability).
- `accuracy` (Accuracy): final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): whether the user's goal was achieved.
- `behavior_check` (Behavior Check): whether the expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): actual uncached prompt plus completion usage (50% of Efficiency).

</details>

## Freshness

Regenerate this benchmark when the skill, evaluation dataset, target agent/model, evaluator version, environment, or scoring policy changes.
