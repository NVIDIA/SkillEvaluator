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
- Dataset digest: `sha256:98eb7139d7b22eb7c6fdafa44073643771169a8eeae8c1f8305035a9054b6f54` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261129_152713_295_712bbaaae46a`
- Source digest: `sha256:179834a1eadade4fd8c2a2fbedcbde2ef1bc7f6cc82f1840863f68f9548775d8` (skill-evaluator-source-tree/2)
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
| Overall | 92.7% — baseline ran, but no comparable score was available; uplift unavailable | 89.3% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 94.4% → 100.0% (+5.6 points) | 97.2% → 97.2% (±0.0 points) |
| Correctness | 50.0% → 96.7% (+46.7 points) | 70.0% → 96.7% (+26.7 points) |
| Discoverability | 97.7% — baseline ran, but no comparable score was available; uplift unavailable | 91.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 40.9% → 84.3% (+43.4 points) | 55.4% → 81.3% (+25.9 points) |
| Efficiency | 84.9% — baseline ran, but no comparable score was available; uplift unavailable | 80.3% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 97.4% → 93.9% (-3.5 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 88.5% → 89.1% (+0.6 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 3,029,130 | 2,848,128 | +181,002 | +6.36% | skill 18/18; base 18/18 |
| claude-code | skillevaluator-001-explicit-keyless | 78,358 | 142,234 | -63,876 | -44.91% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-002-explicit-tier3 | 79,112 | 143,844 | -64,732 | -45.00% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-003-implicit-dataset | 215,515 | 110,723 | +104,792 | +94.64% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-004-implicit-report | 78,809 | 142,835 | -64,026 | -44.83% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-005-contextual-ci | 213,814 | 570,271 | -356,457 | -62.51% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-006-contextual-config | 273,219 | 180,739 | +92,480 | +51.17% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-007-negative-write-skill | 36,037 | 35,865 | +172 | +0.48% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-008-negative-general | 35,063 | 34,962 | +101 | +0.29% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-009-explicit-cli-missing | 590,034 | 441,215 | +148,819 | +33.73% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-010-implicit-plain-quality | 165,705 | 142,796 | +22,909 | +16.04% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-011-implicit-written-well | 166,058 | 106,957 | +59,101 | +55.26% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-012-implicit-helps-agent-blocked | 166,274 | 108,115 | +58,159 | +53.79% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-013-contextual-own-model | 78,109 | 71,276 | +6,833 | +9.59% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-014-contextual-dataset-questions | 122,791 | 107,419 | +15,372 | +14.31% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-015-contextual-run-cost | 78,615 | 107,408 | -28,793 | -26.81% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-016-negative-write-skill-content | 226,715 | 113,424 | +113,291 | +99.88% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-017-implicit-cold-install-consent | 209,318 | 106,314 | +103,004 | +96.89% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-018-contextual-dataset-from-requests | 215,584 | 181,731 | +33,853 | +18.63% | skill 1/1; base 1/1 |
| codex | All cases | 2,016,975 | 1,866,877 | +150,098 | +8.04% | skill 18/18; base 18/18 |
| codex | skillevaluator-001-explicit-keyless | 52,954 | 96,959 | -44,005 | -45.39% | skill 1/1; base 1/1 |
| codex | skillevaluator-002-explicit-tier3 | 90,194 | 61,054 | +29,140 | +47.73% | skill 1/1; base 1/1 |
| codex | skillevaluator-003-implicit-dataset | 126,743 | 96,417 | +30,326 | +31.45% | skill 1/1; base 1/1 |
| codex | skillevaluator-004-implicit-report | 85,351 | 87,611 | -2,260 | -2.58% | skill 1/1; base 1/1 |
| codex | skillevaluator-005-contextual-ci | 84,436 | 50,755 | +33,681 | +66.36% | skill 1/1; base 1/1 |
| codex | skillevaluator-006-contextual-config | 147,786 | 155,850 | -8,064 | -5.17% | skill 1/1; base 1/1 |
| codex | skillevaluator-007-negative-write-skill | 13,443 | 13,322 | +121 | +0.91% | skill 1/1; base 1/1 |
| codex | skillevaluator-008-negative-general | 13,237 | 13,159 | +78 | +0.59% | skill 1/1; base 1/1 |
| codex | skillevaluator-009-explicit-cli-missing | 771,166 | 727,580 | +43,586 | +5.99% | skill 1/1; base 1/1 |
| codex | skillevaluator-010-implicit-plain-quality | 69,947 | 114,000 | -44,053 | -38.64% | skill 1/1; base 1/1 |
| codex | skillevaluator-011-implicit-written-well | 83,561 | 80,180 | +3,381 | +4.22% | skill 1/1; base 1/1 |
| codex | skillevaluator-012-implicit-helps-agent-blocked | 68,738 | 63,159 | +5,579 | +8.83% | skill 1/1; base 1/1 |
| codex | skillevaluator-013-contextual-own-model | 29,797 | 33,331 | -3,534 | -10.60% | skill 1/1; base 1/1 |
| codex | skillevaluator-014-contextual-dataset-questions | 48,288 | 29,315 | +18,973 | +64.72% | skill 1/1; base 1/1 |
| codex | skillevaluator-015-contextual-run-cost | 73,459 | 54,925 | +18,534 | +33.74% | skill 1/1; base 1/1 |
| codex | skillevaluator-016-negative-write-skill-content | 83,550 | 29,623 | +53,927 | +182.04% | skill 1/1; base 1/1 |
| codex | skillevaluator-017-implicit-cold-install-consent | 67,159 | 41,251 | +25,908 | +62.81% | skill 1/1; base 1/1 |
| codex | skillevaluator-018-contextual-dataset-from-requests | 107,166 | 118,386 | -11,220 | -9.48% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 5,046,105 | 4,715,005 | +331,100 | +7.02% | skill 36/36; base 36/36 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 3 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 18 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **MEDIUM** SCHEMA/body_recommended_section: Missing recommended section: '## Instructions' (`skills/skillevaluator/SKILL.md`)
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
