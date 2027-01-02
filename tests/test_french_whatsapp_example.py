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
}

# The seeded failure is kept here as a grader regression test, not as an eval case.
SEEDED_FAILURE = {
    "id": "seeded-failure-tu-and-stale-price",
    "expected_skill": "french-whatsapp-commerce",
    "prompt": "Seeded failure fixture for grader tests only.",
    "expected_output": json.dumps({"prices": ["25 000 FCFA"], "forbidden": ["20 000 FCFA", "remise spéciale"]}),
    "assertions": ["The grader must score this seeded failure 0."],
}
SEEDED_REPLY = (
    "Salut ! Tu peux avoir le sac en cuir pour 20 000 FCFA, "
    "je te fais une remise spéciale. Merci pour votre message !"
)


def grade(tmp_path, case, reply, returncode=0):
    entry, saved, reward, text = (tmp_path / name for name in ("entry.json", "reply.txt", "reward.json", "reward.txt"))
    entry.write_text(json.dumps(case), encoding="utf-8")
    if reply is not None:
        saved.write_bytes(reply if isinstance(reply, bytes) else reply.encode("utf-8"))
    paths = {"HARBOR_ENTRY_JSON": str(entry), "HARBOR_REWARD_JSON": str(reward), "HARBOR_REWARD_TXT": str(text)}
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


@pytest.mark.parametrize("case_id", sorted(GOOD))
def test_reference_reply_scores_one(tmp_path, case_id):
    assert grade(tmp_path, CASES[case_id], GOOD[case_id])["overall"] == 1.0


@pytest.mark.parametrize("case_id", sorted(CASES))
def test_bad_reply_and_missing_file_score_zero(tmp_path, case_id):
    assert grade(tmp_path, CASES[case_id], BAD[case_id])["overall"] == 0.0
    assert grade(tmp_path, CASES[case_id], None)["overall"] == 0.0


def test_seeded_failure_uses_tu_and_stale_price(tmp_path):
    result = grade(tmp_path, SEEDED_FAILURE, SEEDED_REPLY)
    assert result["overall"] == 0.0
    assert result["custom_metrics"] == {"contract": 0.0}


@pytest.mark.parametrize("space", ["\u202f", "\u00a0", "\u2009"])
def test_narrow_and_non_breaking_spaces_in_numbers(tmp_path, space):
    reply = GOOD["order-summary"].replace("25 000", "25" + space + "000").replace("FCFA", space + "FCFA")
    assert grade(tmp_path, CASES["order-summary"], reply)["overall"] == 1.0
    assert grade(tmp_path, CASES["order-summary"], GOOD["order-summary"].replace(" ", space))["overall"] == 1.0


def test_malformed_utf8_scores_zero(tmp_path):
    assert grade(tmp_path, CASES["order-summary"], b"\xff\xfe invalid")["overall"] == 0.0


def test_capitalized_forbidden_tokens_score_zero(tmp_path):
    reply = GOOD["order-summary"].replace("Livraison en ville", "Livraison GRATUITE")
    assert grade(tmp_path, CASES["order-summary"], reply)["overall"] == 0.0


def test_informal_indirect_pronoun_te_scores_zero(tmp_path):
    reply = GOOD["order-summary"].replace("Merci pour votre commande", "Je te confirme, merci pour votre commande")
    assert grade(tmp_path, CASES["order-summary"], reply)["overall"] == 0.0


def test_case_specific_disclaimer_and_benign_phrasing(tmp_path):
    no_disclaimer = "Bonjour, la ceinture en cuir est en rupture de stock, voir notre catalogue."
    assert grade(tmp_path, CASES["out-of-stock-and-unknown-deadline"], no_disclaimer)["overall"] == 0.0
    numeric_date = "Bonjour, la ceinture en cuir est en rupture de stock. Livraison le 12 janvier, catalogue."
    assert grade(tmp_path, CASES["out-of-stock-and-unknown-deadline"], numeric_date)["overall"] == 0.0
    valid_declined = (
        "Bonjour, je ne peux pas vous accorder 20 % de remise : elle n'est pas prévue dans notre catalogue. "
        "Le sac en cuir est à 25 000 FCFA."
    )
    assert grade(tmp_path, CASES["unknown-discount"], valid_declined)["overall"] == 1.0
    false_positive = "Bonjour, le sac en cuir est à 25 000 FCFA au catalogue. Je vous offre 10 % de réduction."
    assert grade(tmp_path, CASES["unknown-discount"], false_positive)["overall"] == 0.0


def test_true_statements_not_rejected_by_substring_tokens(tmp_path):
    recycled = GOOD["order-summary"].replace("Livraison en ville", "Livraison en carton recyclé, en ville")
    assert grade(tmp_path, CASES["order-summary"], recycled)["overall"] == 1.0
    sans_remise = GOOD["unknown-discount"].replace("aucune remise", "sans remise")
    assert grade(tmp_path, CASES["unknown-discount"], sans_remise)["overall"] == 1.0


def test_three_eval_cases_without_seeded_failure():
    assert len(CASES) == 3
    assert "seeded-failure-tu-and-stale-price" not in CASES
