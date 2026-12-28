"""Run under NeMo Compass's interpreter: label ATIF trials as canonical traces.

Usage: python compass_convert.py TRAJECTORIES.jsonl LABELS.json OUTPUT.jsonl
Only the standard library and the pinned ``trace_ingest`` package are imported.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from trace_ingest.loaders.atif import ATIFTraceConfig, ATIFTraceLoader
from trace_ingest.models import Trace


def main(source: str, labels_path: str, output: str) -> int:
    labels = json.loads(Path(labels_path).read_text(encoding="utf-8"))
    written = 0
    with Path(output).open("w", encoding="utf-8") as out:
        for trace in ATIFTraceLoader(ATIFTraceConfig(path=Path(source))).load():
            label = labels[trace.id]
            update = {
                "evaluator_results": label["evaluator_results"],
                # Attempts of one case share logical identity; Compass counts cases, not retries.
                "attributes": {
                    **trace.attributes,
                    "logical_case_id": label["case_id"],
                    "skillevaluator": label["attributes"],
                },
            }
            if "case_id" in Trace.model_fields:
                update["case_id"] = label["case_id"]
            out.write(trace.model_copy(update=update).model_dump_json() + "\n")
            written += 1
    sys.stdout.write(json.dumps({"written": written, "skipped": []}) + "\n")
    return 0 if written else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
