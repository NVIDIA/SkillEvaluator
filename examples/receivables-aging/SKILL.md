---
name: receivables-aging
description: Calculate overdue customer invoice balances by currency and days past due.
---

# Receivables aging

Use calendar days and the supplied as-of date. Keep each billed currency in its own totals. Use exact decimal arithmetic. Include open and partially paid customer invoices with a positive balance. Exclude paid, void and draft invoices, and keep credit notes outside the invoice aging calculation.

Subtract applied payments from invoice totals if the input supplies them. Use the outstanding balance directly when it is already supplied. A due date equal to the as-of date is current. Put missing due dates in the undated bucket even when an invoice appears old. Never infer a missing due date from the issue date.

Use the bucket names and output path requested by the task. Include only currency and bucket combinations with an outstanding balance. Leave source data unchanged.
