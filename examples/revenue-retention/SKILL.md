---
name: revenue-retention
description: Calculate gross revenue retention, net revenue retention and gross renewal rate from customer contract records.
---

# Revenue retention

Use exact decimal arithmetic on recurring revenue. Leave one-off fees out of every figure. Work out each rate from sums across customers, never as an average of customer percentages.

**Gross and net revenue retention** share one group: customers with recurring revenue at the start of the period. Divide by that group's starting recurring revenue. Customers who joined during the period are in neither the numerator nor the denominator.

- Gross: add up each customer's ending recurring revenue, capped at that customer's starting amount. Downgrades and churn lower it. Upgrades and price rises never raise it.
- Net: add up the same customers' ending recurring revenue without the cap.

**Gross renewal rate** has a different base: only contracts whose original due date falls in the period, at their value entering the period. The signing date does not move a contract into or out of the period. Leave out contracts due in another period, including multi-year contracts. Add up the renewed value, capping each contract at its value entering the period. A due contract that was not renewed counts as zero.

Count churn when a contract ends without renewal, not when the customer gives notice.

A missing input makes every rate that needs it `not assessed`. Do not count it as zero, drop the customer or fill in a likely value. Judge each rate on its own inputs:

- An existing customer with no starting amount leaves both retention rates not assessed.
- A contract with no due date leaves the renewal rate not assessed, because its base is unknown.

Still report the rates that have all their inputs. Use the output path and keys requested by the task. Leave source data unchanged.
