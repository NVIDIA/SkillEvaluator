# Skill Benchmark: skillevaluator

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `skillevaluator`
- Validation status: `passed`
- Evaluation date: 2026-11-28
- Evaluator version: `1.6.10`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 18 evaluation tasks (15 positive, 3 negative)
- Dataset digest: `sha256:98eb7139d7b22eb7c6fdafa44073643771169a8eeae8c1f8305035a9054b6f54` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| skillevaluator | nv_inference | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| skillevaluator | nv_inference | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| skillevaluator | nv_inference | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| skillevaluator | nv_inference | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| skillevaluator | nv_inference | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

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
| Overall | 91.6% — baseline ran, but no comparable score was available; uplift unavailable | 89.1% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 94.4% → 100.0% (+5.6 points) | 97.2% → 97.2% (±0.0 points) |
| Correctness | 45.6% → 95.6% (+50.0 points) | 72.2% → 97.8% (+25.6 points) |
| Discoverability | 95.3% — baseline ran, but no comparable score was available; uplift unavailable | 90.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 36.9% → 81.2% (+44.3 points) | 52.5% → 79.1% (+26.6 points) |
| Efficiency | 85.8% — baseline ran, but no comparable score was available; uplift unavailable | 81.3% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 96.6% → 94.7% (-1.9 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 88.8% → 89.6% (+0.8 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 3,199,435 | 2,779,603 | +419,832 | +15.10% | skill 18/18; base 18/18 |
| claude-code | skillevaluator-001-explicit-keyless | 78,091 | 142,143 | -64,052 | -45.06% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-002-explicit-tier3 | 78,808 | 107,768 | -28,960 | -26.87% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-003-implicit-dataset | 214,125 | 185,516 | +28,609 | +15.42% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-004-implicit-report | 78,703 | 142,982 | -64,279 | -44.96% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-005-contextual-ci | 169,187 | 233,988 | -64,801 | -27.69% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-006-contextual-config | 269,446 | 189,445 | +80,001 | +42.23% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-007-negative-write-skill | 36,070 | 35,810 | +260 | +0.73% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-008-negative-general | 35,062 | 34,964 | +98 | +0.28% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-009-explicit-cli-missing | 639,183 | 409,785 | +229,398 | +55.98% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-010-implicit-plain-quality | 209,024 | 142,846 | +66,178 | +46.33% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-011-implicit-written-well | 209,001 | 178,720 | +30,281 | +16.94% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-012-implicit-helps-agent-blocked | 165,919 | 178,820 | -12,901 | -7.21% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-013-contextual-own-model | 77,972 | 106,440 | -28,468 | -26.75% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-014-contextual-dataset-questions | 209,770 | 106,690 | +103,080 | +96.62% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-015-contextual-run-cost | 78,507 | 107,389 | -28,882 | -26.89% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-016-negative-write-skill-content | 226,282 | 151,414 | +74,868 | +49.45% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-017-implicit-cold-install-consent | 208,657 | 143,342 | +65,315 | +45.57% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-018-contextual-dataset-from-requests | 215,628 | 181,541 | +34,087 | +18.78% | skill 1/1; base 1/1 |
| codex | All cases | 1,691,036 | 2,217,508 | -526,472 | -23.74% | skill 18/18; base 18/18 |
| codex | skillevaluator-001-explicit-keyless | 53,684 | 43,899 | +9,785 | +22.29% | skill 1/1; base 1/1 |
| codex | skillevaluator-002-explicit-tier3 | 97,200 | 82,900 | +14,300 | +17.25% | skill 1/1; base 1/1 |
| codex | skillevaluator-003-implicit-dataset | 132,910 | 116,296 | +16,614 | +14.29% | skill 1/1; base 1/1 |
| codex | skillevaluator-004-implicit-report | 76,053 | 72,843 | +3,210 | +4.41% | skill 1/1; base 1/1 |
| codex | skillevaluator-005-contextual-ci | 61,483 | 84,821 | -23,338 | -27.51% | skill 1/1; base 1/1 |
| codex | skillevaluator-006-contextual-config | 136,967 | 135,562 | +1,405 | +1.04% | skill 1/1; base 1/1 |
| codex | skillevaluator-007-negative-write-skill | 13,420 | 13,377 | +43 | +0.32% | skill 1/1; base 1/1 |
| codex | skillevaluator-008-negative-general | 13,234 | 13,167 | +67 | +0.51% | skill 1/1; base 1/1 |
| codex | skillevaluator-009-explicit-cli-missing | 529,082 | 1,106,428 | -577,346 | -52.18% | skill 1/1; base 1/1 |
| codex | skillevaluator-010-implicit-plain-quality | 70,638 | 77,941 | -7,303 | -9.37% | skill 1/1; base 1/1 |
| codex | skillevaluator-011-implicit-written-well | 83,326 | 116,357 | -33,031 | -28.39% | skill 1/1; base 1/1 |
| codex | skillevaluator-012-implicit-helps-agent-blocked | 68,679 | 43,162 | +25,517 | +59.12% | skill 1/1; base 1/1 |
| codex | skillevaluator-013-contextual-own-model | 29,813 | 33,359 | -3,546 | -10.63% | skill 1/1; base 1/1 |
| codex | skillevaluator-014-contextual-dataset-questions | 48,263 | 29,288 | +18,975 | +64.79% | skill 1/1; base 1/1 |
| codex | skillevaluator-015-contextual-run-cost | 69,649 | 59,445 | +10,204 | +17.17% | skill 1/1; base 1/1 |
| codex | skillevaluator-016-negative-write-skill-content | 29,884 | 29,621 | +263 | +0.89% | skill 1/1; base 1/1 |
| codex | skillevaluator-017-implicit-cold-install-consent | 49,408 | 41,194 | +8,214 | +19.94% | skill 1/1; base 1/1 |
| codex | skillevaluator-018-contextual-dataset-from-requests | 127,343 | 117,848 | +9,495 | +8.06% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 4,890,471 | 4,997,111 | -106,640 | -2.13% | skill 36/36; base 36/36 |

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
