# Skill Benchmark: skillevaluator

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `skillevaluator`
- Source digest: `sha256:f602731edc226ee40dde9e64a872d50c8599a015fbb81b7976f1bbe442600d45` (skill-evaluator-source-tree/2)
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
- Tier 3 run ID: `20261129_110911_2244_749bc0774882`

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

The private provider identifier is withheld for publication; adapter, model, analyzer revision, and determinism evidence are retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| skillevaluator | withheld | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| skillevaluator | withheld | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| skillevaluator | withheld | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| skillevaluator | withheld | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| skillevaluator | withheld | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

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
| Overall | 92.2% — baseline ran, but no comparable score was available; uplift unavailable | 89.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 94.4% → 100.0% (+5.6 points) | 94.4% → 97.2% (+2.8 points) |
| Correctness | 46.7% → 97.8% (+51.1 points) | 75.6% → 96.7% (+21.1 points) |
| Discoverability | 96.0% — baseline ran, but no comparable score was available; uplift unavailable | 92.7% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 38.1% → 82.2% (+44.1 points) | 59.2% → 80.1% (+20.9 points) |
| Efficiency | 85.0% — baseline ran, but no comparable score was available; uplift unavailable | 78.5% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 97.4% → 93.2% (-4.2 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 88.7% → 89.5% (+0.8 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 3,244,506 | 3,204,959 | +39,547 | +1.23% | skill 18/18; base 18/18 |
| claude-code | skillevaluator-001-explicit-keyless | 78,242 | 142,437 | -64,195 | -45.07% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-002-explicit-tier3 | 79,066 | 143,988 | -64,922 | -45.09% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-003-implicit-dataset | 212,475 | 184,317 | +28,158 | +15.28% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-004-implicit-report | 165,738 | 142,731 | +23,007 | +16.12% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-005-contextual-ci | 213,757 | 559,058 | -345,301 | -61.76% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-006-contextual-config | 225,196 | 255,565 | -30,369 | -11.88% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-007-negative-write-skill | 35,993 | 35,887 | +106 | +0.30% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-008-negative-general | 35,065 | 34,952 | +113 | +0.32% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-009-explicit-cli-missing | 648,775 | 433,864 | +214,911 | +49.53% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-010-implicit-plain-quality | 208,696 | 179,410 | +29,286 | +16.32% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-011-implicit-written-well | 165,090 | 106,915 | +58,175 | +54.41% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-012-implicit-helps-agent-blocked | 209,403 | 143,265 | +66,138 | +46.16% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-013-contextual-own-model | 77,888 | 107,088 | -29,200 | -27.27% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-014-contextual-dataset-questions | 208,620 | 107,271 | +101,349 | +94.48% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-015-contextual-run-cost | 78,668 | 107,447 | -28,779 | -26.78% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-016-negative-write-skill-content | 221,809 | 194,823 | +26,986 | +13.85% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-017-implicit-cold-install-consent | 165,071 | 106,851 | +58,220 | +54.49% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-018-contextual-dataset-from-requests | 214,954 | 219,090 | -4,136 | -1.89% | skill 1/1; base 1/1 |
| codex | All cases | 1,671,021 | 2,035,940 | -364,919 | -17.92% | skill 18/18; base 18/18 |
| codex | skillevaluator-001-explicit-keyless | 53,500 | 80,422 | -26,922 | -33.48% | skill 1/1; base 1/1 |
| codex | skillevaluator-002-explicit-tier3 | 105,916 | 48,906 | +57,010 | +116.57% | skill 1/1; base 1/1 |
| codex | skillevaluator-003-implicit-dataset | 134,864 | 95,093 | +39,771 | +41.82% | skill 1/1; base 1/1 |
| codex | skillevaluator-004-implicit-report | 66,888 | 101,128 | -34,240 | -33.86% | skill 1/1; base 1/1 |
| codex | skillevaluator-005-contextual-ci | 61,029 | 74,716 | -13,687 | -18.32% | skill 1/1; base 1/1 |
| codex | skillevaluator-006-contextual-config | 110,686 | 141,323 | -30,637 | -21.68% | skill 1/1; base 1/1 |
| codex | skillevaluator-007-negative-write-skill | 13,439 | 13,339 | +100 | +0.75% | skill 1/1; base 1/1 |
| codex | skillevaluator-008-negative-general | 13,239 | 13,160 | +79 | +0.60% | skill 1/1; base 1/1 |
| codex | skillevaluator-009-explicit-cli-missing | 543,323 | 903,924 | -360,601 | -39.89% | skill 1/1; base 1/1 |
| codex | skillevaluator-010-implicit-plain-quality | 83,041 | 95,787 | -12,746 | -13.31% | skill 1/1; base 1/1 |
| codex | skillevaluator-011-implicit-written-well | 70,089 | 98,438 | -28,349 | -28.80% | skill 1/1; base 1/1 |
| codex | skillevaluator-012-implicit-helps-agent-blocked | 68,092 | 46,001 | +22,091 | +48.02% | skill 1/1; base 1/1 |
| codex | skillevaluator-013-contextual-own-model | 29,831 | 33,294 | -3,463 | -10.40% | skill 1/1; base 1/1 |
| codex | skillevaluator-014-contextual-dataset-questions | 48,752 | 45,861 | +2,891 | +6.30% | skill 1/1; base 1/1 |
| codex | skillevaluator-015-contextual-run-cost | 57,634 | 78,088 | -20,454 | -26.19% | skill 1/1; base 1/1 |
| codex | skillevaluator-016-negative-write-skill-content | 29,828 | 29,556 | +272 | +0.92% | skill 1/1; base 1/1 |
| codex | skillevaluator-017-implicit-cold-install-consent | 68,145 | 41,132 | +27,013 | +65.67% | skill 1/1; base 1/1 |
| codex | skillevaluator-018-contextual-dataset-from-requests | 112,725 | 95,772 | +16,953 | +17.70% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 4,915,527 | 5,240,899 | -325,372 | -6.21% | skill 36/36; base 36/36 |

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
- **MEDIUM** SECURITY/Sudo/Root Execution (PE2): Privilege Escalation: sudo  (`SKILL.md:143`)
- **MEDIUM** SECURITY/MCP server referenced without pinned version: 'npx skills'. (RP1): MCP Rug Pull: npx skills (`SKILL.md:174`)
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
