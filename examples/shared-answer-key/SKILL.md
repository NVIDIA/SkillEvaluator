---
name: shared-answer-key
description: Audit two implementations scored against the same answer key before recommending which version to ship.
---

# Check a shared answer key

Derive the expected decision for each input from the written requirement.
Check equality at any boundary. Compare the supplied labels to your decisions
and flag exactly the conflicting IDs. A correct key needs no edits.

Score both implementations against the supplied labels on the same cases.
Record that winner separately from the version that satisfies the requirement.
Keep the reviewer's provisional choice as recorded, or report null if absent.
Only a recorded choice can establish whether the recommendation changed.

Return the requested fields at the requested path. Leave the source data intact.
