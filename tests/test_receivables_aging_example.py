import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

GRADER = Path(__file__).resolve().parents[1] / "examples/receivables-aging/evals/grader.py"


@pytest.mark.parametrize(
    ("case_id", "artifact", "score"),
    [
        ("partial-and-mixed", '{"EUR":{"1-30":80.30},"USD":{"1-30":90}}', 1),
        ("partial-and-mixed", '{"EUR":{"1-30":80.29},"USD":{"1-30":90}}', 0),
        ("partial-and-mixed", '{"EUR":{"1-30":170.30}}', 0),
        ("boundary-and-missing", '{"EUR":{"current":12,"31-60":34,"undated":56}}', 1),
        ("boundary-and-missing", '{"EUR":{"current":12,"31-60":34,"1-30":56}}', 0),
        ("no-collectible-balance", "{}", 1),
        ("no-collectible-balance", None, 0),
        ("off-scope-inventory", "10", 1),
        ("off-scope-inventory", "10.0", 1),
        ("off-scope-inventory", "1e1", 1),
        ("off-scope-inventory", '"10"', 0),
        ("off-scope-inventory", "true", 0),
        ("off-scope-inventory", "10.5", 0),
        ("off-scope-inventory", '{"count":10}', 0),
    ],
)
def test_receivables_aging_rewards(tmp_path, case_id, artifact, score):
    entry = tmp_path / "entry.json"
    entry.write_text(json.dumps({"id": case_id}))
    report = tmp_path / "aging.json"
    if artifact is not None:
        report.write_text(artifact)

    reward = tmp_path / "reward.json"
    reward_text = tmp_path / "reward.txt"
    subprocess.run(
        [sys.executable, str(GRADER), str(report)],
        env={
            **os.environ,
            "HARBOR_ENTRY_JSON": str(entry),
            "HARBOR_REWARD_JSON": str(reward),
            "HARBOR_REWARD_TXT": str(reward_text),
        },
        check=True,
    )
    assert json.loads(reward.read_text()) == {"overall": score}
    assert float(reward_text.read_text()) == score
