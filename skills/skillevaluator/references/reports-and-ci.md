# Reports and CI

## JSON fields to read

From `skillevaluator-output-<timestamp>-<run-id>.json` (or `skillevaluator-tier1.json`):

| Field | Meaning |
| --- | --- |
| `overall_passed`, `overall_status` | Command gate: `passed`, `failed`, `incomplete` |
| `publication_status` | `pass`, `neutral`, `fail`, `incomplete`; use for publishing |
| `quality_summary[].overall_score`, `.grade` | Quality 0-100 and A-F |
| `severity_counts` | `critical`, `high`, `medium`, `low` totals |
| `finding_groups[]` | One entry per unique finding (`finding_id` `SEF-...`) |
| `tier3.run_id` | Run identity for the Tier 3 section |

`overall_passed` can be true while an advisory tier did not run; require
`publication_status == "pass"` before claiming a skill is publishable.

`validate` on a skill also writes `BENCHMARK.md`: verdict first, the three
tier states, and `Baseline -> Skill Uplift` columns.

## CI

Guided GitHub setup from a checkout: `skillevaluator ci init` (then
`ci status`). Manual: copy the GitHub or GitLab template from the
repository's `ci/bundles/<version>/` folder.

Recommended keyless gate:

```bash
skillevaluator validate <skills-dir> --profile default --tiers 1 -c \
  -r json,markdown,sarif -o reports --min-score 70
```

Set `--min-score 80` for a stricter gate on every skill. If a downstream job
reads saved JSON, use the [recursive quality gate](https://docs.nvidia.com/skills/skillevaluator/ci-integration#parse-the-json).
Compare two saved JSON reports with `skillevaluator report-diff BASE NEW`; add `--fail-on-new` to fail when the newer report introduces findings. Severity is not part of a finding's identity, so a raised severity is listed under `changed` and does not fail `--fail-on-new`; gate on `changed` in the JSON to catch escalations.

Add `junit` to `-r` when the CI system shows native test reports (GitLab
`artifacts:reports:junit`, Jenkins, Azure Pipelines). `tier1` writes
`skillevaluator-tier1.junit.xml`; `validate` on a skills folder writes
`<skill>/skillevaluator-output-<timestamp>-<run-id>.junit.xml` per skill. JUnit
failures follow the same gate as the exit code.

Add `github` to `-r` when a GitHub Actions job runs the CLI itself and needs
inline annotations without uploading SARIF, for example `-r cli,github`.
The format prints to stdout and does not write a file. GitHub shows at most
10 error and 10 warning annotations per step; remaining findings are counted
on the closing notice.

Add `codequality` to `-r` for GitLab merge-request Code Quality reports
(`artifacts:reports:codequality`). The file is `<basename>.codequality.json`.
Unlike `github`, it writes a file, not stdout. GitLab's CodeClimate engine
template is deprecated; importing this JSON report is the supported path.

Add `badge` to `-r` to write a shields.io endpoint file,
`<basename>.badge.json` (`skillevaluator-quality.badge.json` from
`quality-check`, `skillevaluator-tier1.badge.json` from `tier1`). Publish that
file over https and point a README at `https://img.shields.io/endpoint?url=...`
with the URL encoded. shields.io refuses `github.com` hosts, so a branch copy
must use `https://raw.githubusercontent.com/OWNER/REPO/<branch>/<path>`. A
failing gate still writes the badge but ends the CI job, so publish it with
`if: always()` (GitHub) or `when: always` (GitLab), or run the badge step with
`|| true` first. The
message is `<score>/100 <grade>` (the lowest score, followed by `(N skills)`, when
several skills were scored), or `passed` / `failed` / `incomplete` when the run
has no quality score, or `not run` when every check was skipped or not
applicable. A failed run is red; an incomplete scan or `not run` is light grey.

Adopt progressively: run with `|| true` (advisory), then gate on Tier 1,
raise `--min-score`, add `--llm --tiers 1,2` with a masked provider secret,
and finally an advisory Tier 3 job (`--block-on-agent-eval` when ready).
Keep keys in CI secrets exposed through the job environment, never in the
repository. Pin policy with `--policy <policy.yaml>` so severity changes are
reviewed like code.
