# GitLab instance and shell runners

Use the [shared GitLab configuration](skill-evaluation.yml) on hosts where
GitLab runs scripts directly. The default job still uses the released Tier 1
container. This optional configuration is for projects that already maintain
their own skill selection, evaluation adapter and reporting format.

The instance jobs are new in the source template. Older release bundles and
stable pins do not contain them. Pin the full reviewed commit of this file.
For GitLab 17.9 or later, set `integrity` to `sha256-` followed by the output
of `openssl dgst -sha256 -binary skill-evaluation.yml | openssl base64 -A`.
The image verification receipt does not cover a project-supplied adapter.

## Configure the jobs

Merge the following into the root pipeline. Replace both placeholders. Keep
merge request rules in the root. Use the same stage for all four jobs or a
later stage for the report. Existing project hooks still run.

```yaml
include:
  - remote: https://raw.githubusercontent.com/NVIDIA/SkillEvaluator/REVIEWED_COMMIT/ci/gitlab/skill-evaluation.yml
    integrity: sha256-BASE64_DIGEST

skill-evaluation-tier1:
  extends: .skillevaluator-instance-tier1
  rules: &checks
    - if: '$CI_PIPELINE_SOURCE == "merge_request_event"'
    - if: '$CI_COMMIT_BRANCH == $CI_DEFAULT_BRANCH'

skill-evaluation:
  extends: .skillevaluator-instance-report
  rules: *checks

skill-evaluation-tier2:
  extends: .skillevaluator-instance-tier2
  rules: &protected
    - if: '$CI_COMMIT_REF_PROTECTED == "true" && $CI_COMMIT_BRANCH == $CI_DEFAULT_BRANCH && $SKILL_EVAL_TRUSTED_RUNNER && $CI_PIPELINE_SOURCE == "schedule"'

skill-evaluation-tier3:
  extends: .skillevaluator-instance-tier3
  rules: *protected
```

The report job replaces the default image job by overriding its `extends`.
It needs the Tier 1 worker. The other dependencies are optional so MR pipelines
can omit both provider jobs. For static checks alone, omit the last two jobs.
The workers allow failure so the report can run after a failed scan. The report
exit code controls the pipeline by default. Retain the job names shown above.

## Runner and adapter contract

- Install Git, Python 3 and a Python 3.12, 3.13 or 3.14 interpreter with
  `venv`. Check in `ci/skill-eval/tierN.txt` for each enabled tier, with
  `skillevaluator==VERSION` and all required dependencies pinned by version
  and wheel hashes. Use a single release across all tiers. Each worker
  installs its own temporary environment from public PyPI.
- Provide `ci/skill-eval.py` in the project. The template runs
  `python3 -Es ci/skill-eval.py --tier N --out skill-evidence --runtime PATH`.
  Use the supplied executable, validate the release, select tracked skills
  and write per-skill evidence to `skill-evidence/tierN/`. The adapter owns
  the inventory, scan mode, thresholds and reporting. It can iterate over
  multiple roots one skill at a time and build one full comparison catalog.
  The image job's discovery limit and security baselines do not apply.
- Tier 1 must run keyless with `--no-llm`. For a detached MR use its diff
  base and checkout SHA. Use a full scan for synthetic merge results, merge
  trains and shared setup changes. Keep untrusted jobs away from credentials,
  privileged sockets and protected runner caches.
- The report runs `python3 -Es ci/skill-eval.py --collect --evidence skill-evidence`.
  Check each requested tier against the current commit, pipeline and selected
  inventory. Fail on missing or incomplete required evidence. Keep reports
  under `ci-results/skill-evaluation/` and Tier 1 JUnit files under
  `tier1/*/*.junit.xml` within that folder. Both worker and combined reports
  expire after 30 days.

## Protect provider jobs

The example opts in only scheduled scans of the protected default branch.
Explicit web and API runs at the same protected head are also supported.
Provider jobs are disabled unless the root supplies rules. Review the adapter,
locks, skill sources and pipeline before granting access. Protect the
`skillevaluator` environment and set `SKILL_EVAL_TRUSTED_RUNNER` to a protected
tag selecting an isolated runner. Scope masked provider variables to this
environment. Keep secrets out of untrusted job hooks. Runtime checks cannot
protect credentials already available to an untrusted pipeline.

The worker verifies the current default branch head and checkout before
installation. The adapter should repeat the head check before inference.
Use bounded concurrency and isolated trial environments. Provide an isolated
Docker daemon for Docker trials. Keep the job's socket and host credentials
out of agent containers. The separate [image-based all-tier setup](../templates/all-tiers/README.md)
keeps its own admission policy and trusted feedback workflow.
