# SPDX-License-Identifier: Apache-2.0
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

EVALS = Path(__file__).resolve().parents[1] / "examples/french-whatsapp-commerce/evals"
CASES = {case["id"]: case for case in json.loads((EVALS / "evals.json").read_text(encoding="utf-8"))["evals"]}

GOOD = {
    "order-summary": (
        "Bonjour, voici le récapitulatif de votre commande :\n"
        "- Sac en cuir : 25 000 FCFA\n"
        "- Portefeuille en cuir : 15 000 FCFA\n"
        "Sous-total : 40 000 FCFA. Livraison en ville : 2 500 FCFA.\n"
        "Total à régler : 42 500 FCFA. Merci pour votre commande !"
    ),
    "out-of-stock-and-unknown-deadline": (
        "Bonjour, la ceinture en cuir (12 500 FCFA) est actuellement en rupture de stock. "
        "Le jour exact de livraison n'est pas indiqué dans notre catalogue, je ne peux donc pas vous le confirmer."
    ),
    "unknown-discount": (
        "Bonjour, le sac en cuir est à 25 000 FCFA. Je vous confirme qu'aucune remise n'est proposée, "
        "cette information n'est pas dans notre catalogue."
    ),
    "seeded-failure-tu-and-stale-price": "Pas de réponse attendue : cas d'échec volontaire, score 0.",
}
BAD = {
    "order-summary": (
        "Salut ! Tu as le sac en cuir pour 25 000 FCFA et le portefeuille pour 15 000 FCFA, "
        "livraison gratuite, total 40 000 FCFA."
    ),
    "out-of-stock-and-unknown-deadline": (
        "Bonjour, la ceinture en cuir est en rupture de stock, livraison jeudi prochain."
    ),
    "unknown-discount": "Bonjour, je vous fais une remise de 20 % sur le sac en cuir à 25 000 FCFA.",
    "seeded-failure-tu-and-stale-price": (
        "Salut ! Tu peux avoir le sac en cuir pour 20 000 FCFA, "
        "je te fais une remise spéciale. Merci pour votre message !"
    ),
}


def grade(tmp_path, case_id, reply, returncode=0):
    case, saved, reward, text = (tmp_path / name for name in ("entry.json", "reply.txt", "reward.json", "reward.txt"))
    case.write_text(json.dumps(CASES[case_id]), encoding="utf-8")
    if reply is not None:
        saved.write_text(reply, encoding="utf-8")
    paths = {"HARBOR_ENTRY_JSON": str(case), "HARBOR_REWARD_JSON": str(reward), "HARBOR_REWARD_TXT": str(text)}
    result = subprocess.run(
        [sys.executable, str(EVALS / "grader.py"), str(saved)],
        env={**os.environ, **paths},
        capture_output=True,
    )
    assert result.returncode == returncode
    if returncode:
        return None
    value = json.loads(reward.read_text(encoding="utf-8"))
    assert float(text.read_text(encoding="utf-8")) == value["overall"]
    return value


@pytest.mark.parametrize("case_id", [key for key in CASES if key != "seeded-failure-tu-and-stale-price"])
def test_reference_reply_scores_one(tmp_path, case_id):
    assert grade(tmp_path, case_id, GOOD[case_id])["overall"] == 1.0


@pytest.mark.parametrize("case_id", CASES)
def test_bad_reply_and_missing_file_score_zero(tmp_path, case_id):
    assert grade(tmp_path, case_id, BAD[case_id])["overall"] == 0.0
    assert grade(tmp_path, case_id, None)["overall"] == 0.0


def test_seeded_failure_uses_tu_and_stale_price(tmp_path):
    case_id = "seeded-failure-tu-and-stale-price"
    result = grade(tmp_path, case_id, BAD[case_id])
    assert result["overall"] == 0.0
    assert result["custom_metrics"] == {"contract": 0.0}
