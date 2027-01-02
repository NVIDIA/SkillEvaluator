# French WhatsApp commerce example

A small, self-contained French-language skill and three synthetic evaluation
cases for drafting WhatsApp replies for a leather goods shop. All shop data,
prices (FCFA), stock and customer messages are invented. No real customer data,
phone numbers or credentials are included.

The skill checks language consistency (**vous** vs **tu**), exact catalogue
prices and order totals, out-of-stock handling, and refusing to invent
discounts or delivery deadlines. The grader also has a **seeded failure**
regression test in `tests/test_french_whatsapp_example.py` that mixes *tu* and
*vous* and quotes a stale price; its expected score is 0.

From the repository root, validate the cases offline:

```bash
skillevaluator tier3 validate examples/french-whatsapp-commerce --strict --harbor-contract
python -m pytest tests/test_french_whatsapp_example.py -q
```

The grader reads `/workspace/reply.txt` and the case's `expected_output`, then
writes the Harbor reward files. Passing means the saved text satisfies the
case's contract checks. A missing or malformed file scores 0.

**Evidence status:** offline contract checks only. No model or agent has been
run on these cases, so this is a public synthetic fixture and not a live Tier 3
benchmark or a claim about skill lift, difficulty or release readiness.
