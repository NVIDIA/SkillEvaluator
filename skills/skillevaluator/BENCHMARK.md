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
- Tier 3 run ID: `20261129_153543_295_a86a09a716cf`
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
| Overall | 90.9% — baseline ran, but no comparable score was available; uplift unavailable | 89.1% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 94.4% → 94.4% (±0.0 points) | 94.4% → 97.2% (+2.8 points) |
| Correctness | 51.1% → 96.7% (+45.6 points) | 73.3% → 96.7% (+23.4 points) |
| Discoverability | 96.3% — baseline ran, but no comparable score was available; uplift unavailable | 90.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 41.3% → 82.6% (+41.3 points) | 55.1% → 80.9% (+25.8 points) |
| Efficiency | 84.4% — baseline ran, but no comparable score was available; uplift unavailable | 80.9% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 96.8% → 94.5% (-2.3 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 87.5% → 89.0% (+1.5 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 3,440,350 | 3,752,655 | -312,305 | -8.32% | skill 18/18; base 18/18 |
| claude-code | skillevaluator-001-explicit-keyless | 78,717 | 180,116 | -101,399 | -56.30% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-002-explicit-tier3 | 122,820 | 144,036 | -21,216 | -14.73% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-003-implicit-dataset | 212,943 | 187,141 | +25,802 | +13.79% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-004-implicit-report | 169,061 | 143,769 | +25,292 | +17.59% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-005-contextual-ci | 307,815 | 711,226 | -403,411 | -56.72% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-006-contextual-config | 364,825 | 181,995 | +182,830 | +100.46% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-007-negative-write-skill | 36,003 | 35,860 | +143 | +0.40% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-008-negative-general | 35,071 | 34,954 | +117 | +0.33% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-009-explicit-cli-missing | 591,123 | 935,766 | -344,643 | -36.83% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-010-implicit-plain-quality | 209,203 | 142,923 | +66,280 | +46.37% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-011-implicit-written-well | 209,985 | 107,085 | +102,900 | +96.09% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-012-implicit-helps-agent-blocked | 166,623 | 143,186 | +23,437 | +16.37% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-013-contextual-own-model | 78,111 | 107,115 | -29,004 | -27.08% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-014-contextual-dataset-questions | 167,192 | 106,844 | +60,348 | +56.48% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-015-contextual-run-cost | 78,732 | 71,504 | +7,228 | +10.11% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-016-negative-write-skill-content | 186,398 | 155,902 | +30,496 | +19.56% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-017-implicit-cold-install-consent | 209,834 | 143,468 | +66,366 | +46.26% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-018-contextual-dataset-from-requests | 215,894 | 219,765 | -3,871 | -1.76% | skill 1/1; base 1/1 |
| codex | All cases | 1,888,805 | 2,389,838 | -501,033 | -20.97% | skill 18/18; base 18/18 |
| codex | skillevaluator-001-explicit-keyless | 54,034 | 48,599 | +5,435 | +11.18% | skill 1/1; base 1/1 |
| codex | skillevaluator-002-explicit-tier3 | 90,013 | 60,763 | +29,250 | +48.14% | skill 1/1; base 1/1 |
| codex | skillevaluator-003-implicit-dataset | 105,889 | 96,285 | +9,604 | +9.97% | skill 1/1; base 1/1 |
| codex | skillevaluator-004-implicit-report | 112,766 | 101,177 | +11,589 | +11.45% | skill 1/1; base 1/1 |
| codex | skillevaluator-005-contextual-ci | 61,413 | 123,709 | -62,296 | -50.36% | skill 1/1; base 1/1 |
| codex | skillevaluator-006-contextual-config | 195,108 | 181,896 | +13,212 | +7.26% | skill 1/1; base 1/1 |
| codex | skillevaluator-007-negative-write-skill | 13,435 | 13,295 | +140 | +1.05% | skill 1/1; base 1/1 |
| codex | skillevaluator-008-negative-general | 13,234 | 13,164 | +70 | +0.53% | skill 1/1; base 1/1 |
| codex | skillevaluator-009-explicit-cli-missing | 514,930 | 1,171,908 | -656,978 | -56.06% | skill 1/1; base 1/1 |
| codex | skillevaluator-010-implicit-plain-quality | 106,196 | 132,615 | -26,419 | -19.92% | skill 1/1; base 1/1 |
| codex | skillevaluator-011-implicit-written-well | 83,506 | 81,568 | +1,938 | +2.38% | skill 1/1; base 1/1 |
| codex | skillevaluator-012-implicit-helps-agent-blocked | 68,636 | 46,034 | +22,602 | +49.10% | skill 1/1; base 1/1 |
| codex | skillevaluator-013-contextual-own-model | 29,801 | 44,655 | -14,854 | -33.26% | skill 1/1; base 1/1 |
| codex | skillevaluator-014-contextual-dataset-questions | 48,977 | 29,493 | +19,484 | +66.06% | skill 1/1; base 1/1 |
| codex | skillevaluator-015-contextual-run-cost | 73,479 | 76,068 | -2,589 | -3.40% | skill 1/1; base 1/1 |
| codex | skillevaluator-016-negative-write-skill-content | 123,428 | 29,556 | +93,872 | +317.61% | skill 1/1; base 1/1 |
| codex | skillevaluator-017-implicit-cold-install-consent | 67,383 | 40,830 | +26,553 | +65.03% | skill 1/1; base 1/1 |
| codex | skillevaluator-018-contextual-dataset-from-requests | 126,577 | 98,223 | +28,354 | +28.87% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 5,329,155 | 6,142,493 | -813,338 | -13.24% | skill 36/36; base 36/36 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 7 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 18 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **MEDIUM** SCHEMA/body_recommended_section: Missing recommended section: '## Instructions' (`skills/skillevaluator/SKILL.md`)
- **MEDIUM** SECURITY/Sudo/Root Execution (PE2): Privilege Escalation: sudo   (`BENCHMARK.md:141`)
- **MEDIUM** SECURITY/MCP server referenced without pinned version: 'npx skills'. (RP1): MCP Rug Pull: npx skills (`BENCHMARK.md:142`)
- **MEDIUM** SECURITY/Sudo/Root Execution (PE2): Privilege Escalation: sudo  (`SKILL.md:144`)
- **MEDIUM** SECURITY/MCP server referenced without pinned version: 'npx skills'. (RP1): MCP Rug Pull: npx skills (`SKILL.md:178`)
- 2 additional finding(s) are available in the full evaluation artifacts.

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
