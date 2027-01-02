#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Grade the saved French reply with local, deterministic checks."""

import json
import os
import re
import sys
from pathlib import Path

NUMBER_SPACES = re.compile(r"[\u00a0\u202f\u2009]")
TU_WORDS = re.compile(r"\b(tu|ton|ta|tes|toi|te|tien|tienne|t'en|t'as|tu'as)\b", re.IGNORECASE)
VOUS_WORDS = re.compile(r"\b(vous|votre|vos)\b", re.IGNORECASE)
DATE_CLAIM = re.compile(
    r"\b(demain|lundi|mardi|mercredi|jeudi|vendredi|samedi|dimanche|"
    r"le\s+\d{1,2}\s+(janvier|février|mars|avril|mai|juin|juillet|août|"
    r"septembre|octobre|novembre|décembre)|le\s+\d{1,2}[/-]\d{1,2}|"
    r"dans\s+\d+\s+jours|sous\s+\d+\s+jours|cette\s+semaine|la\s+semaine\s+prochaine)\b",
    re.IGNORECASE,
)
PERCENT_OFFER = re.compile(r"\b\d+\s*%", re.IGNORECASE)
DECLINED_DISCOUNT = re.compile(r"(ne peux pas|aucune|pas de|non|n'est pas|sans|pas prévue).{0,80}(remise|réduction|promotion|prévue)", re.IGNORECASE)
DISCOUNT_WORDS = re.compile(r"\b(remise|réduction|promotion|gratuit|gratuite|offert|offerte)\b", re.IGNORECASE)


def read_reply(path):
    try:
        return path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError):
        return None


def normalize(text):
    return re.sub(r"\s+", " ", NUMBER_SPACES.sub(" ", text).replace("\u2019", "'")).strip().casefold()


def grader_normalize(text):
    return normalize(text)


def has_tu(text):
    return TU_WORDS.search(normalize(text)) is not None


def has_vous(text):
    return VOUS_WORDS.search(normalize(text)) is not None


def has_disclaimer(text, case_id):
    text = normalize(text)
    if "catalogue" not in text:
        return False
    if case_id == "out-of-stock-and-unknown-deadline":
        return bool(re.search(r"(pas|n'est pas|non indiqué|inconnu|aucun|ne peux).{0,80}(jour|date|délai|livraison)", text)) or bool(
            re.search(r"(jour|date|délai|livraison).{0,40}(pas|non indiqué|inconnu|aucun|impossible)", text)
        )
    if case_id == "unknown-discount":
        return bool(
            re.search(r"(aucune|pas de|non|n'est pas|sans|ne peux pas|pas prévue)", text)
            and re.search(r"(remise|réduction|promotion|prévue)", text)
        )
    return True


def forbidden_violated(expected, actual):
    low = normalize(actual)
    for token in expected["forbidden"]:
        if len(token) <= 3 and re.fullmatch(r"[a-zàâçéèêëîïôùûüÿæœ]+", token):
            if re.search(rf"\b{re.escape(token)}\b", low):
                return True
        elif token in low:
            return True
    return bool(
        (expected.get("forbid_date_claim") and DATE_CLAIM.search(low))
        or (expected.get("forbid_percent") and PERCENT_OFFER.search(low) and not DECLINED_DISCOUNT.search(low))
    )


def check(expected, actual, case_id):
    if actual is None:
        return 0.0
    low = normalize(actual)
    checks = {
        "vous": has_vous(actual) and not has_tu(actual),
        "prices": all(grader_normalize(token) in low for token in expected["prices"]),
        "optional_prices": all(
            grader_normalize(token) in low
            for token in expected.get("optional_prices", [])
            if re.search(r"\d[\d\s,.]*\s*FCFA", low)
        ),
        "forbidden": not forbidden_violated(expected, actual),
    }
    if expected.get("disclaimer"):
        checks["disclaimer"] = has_disclaimer(actual, case_id) and not (
            expected.get("forbid_percent") and PERCENT_OFFER.search(low) and not DECLINED_DISCOUNT.search(low)
        )
    if expected.get("out_of_stock"):
        checks["out_of_stock"] = "rupture de stock" in normalize(actual)
    if expected.get("forbid_percent"):
        checks["no_discount_claim"] = not DISCOUNT_WORDS.search(low) or bool(
            re.search(r"(aucune|pas de|non|n'est pas|sans|ne peux pas|pas prévue)", low)
            and re.search(r"(remise|réduction|promotion|livraison gratuite|prévue)", low)
        )
    return float(all(checks.values()))


def main():
    report = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/workspace/reply.txt")
    entry = Path(os.environ.get("HARBOR_ENTRY_JSON", "/tests/entry.json"))
    reward_json = Path(os.environ.get("HARBOR_REWARD_JSON", "/logs/verifier/reward.json"))
    reward_txt = Path(os.environ.get("HARBOR_REWARD_TXT", "/logs/verifier/reward.txt"))
    payload = json.loads(entry.read_text(encoding="utf-8"))
    expected = json.loads(payload["expected_output"])
    overall = check(expected, read_reply(report), payload.get("id", ""))
    reward = {"overall": overall, "custom_metrics": {"contract": overall}}
    reward_json.parent.mkdir(parents=True, exist_ok=True)
    reward_txt.parent.mkdir(parents=True, exist_ok=True)
    reward_json.write_text(json.dumps(reward))
    reward_txt.write_text(str(overall))


if __name__ == "__main__":
    main()
