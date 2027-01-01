# SPDX-License-Identifier: Apache-2.0

"""Find repeated ATIF steps across a local grader suite, including re-exports."""

import argparse
import hashlib
import json
from pathlib import Path

from skillevaluator.tier3.grader_validation import _relative, load_suite


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def _invalid_number(_):
    raise ValueError("non-finite JSON number")


def _number(token):
    # Keep the token, even for decimals that round to the same float.
    return (token,)


def _encode(value):
    if isinstance(value, dict):
        return {key: _encode(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_encode(item) for item in value]
    # Tag leaves so a number token cannot match a string, array or normalized ID.
    return [type(value).__name__, value]


def _normalize_ids(steps):
    # Resolve references against the complete call table before changing any ID.
    calls, results = [], []
    for step in steps:
        observation = step.get("observation")
        if observation is not None and not isinstance(observation, dict):
            return
        for items, target in ((step.get("tool_calls"), calls), ((observation or {}).get("results"), results)):
            if items is not None:
                if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
                    return
                target.extend(items)
    ids = {}
    for call in calls:
        name = call.get("tool_call_id")
        if not isinstance(name, str) or not name.strip() or name in ids:
            return
        ids[name] = len(ids)
    for result in results:
        name = result.get("source_call_id")
        if name is not None and (not isinstance(name, str) or name not in ids):
            return
    for call in calls:
        call["tool_call_id"] = ids[call["tool_call_id"]]
    for result in results:
        if result.get("source_call_id") is not None:
            result["source_call_id"] = ids[result["source_call_id"]]


def _step_digest(data):
    steps = json.loads(
        data, object_pairs_hook=_unique_object, parse_int=_number, parse_float=_number, parse_constant=_invalid_number
    )["steps"]
    _normalize_ids(steps)
    return hashlib.sha256(json.dumps(_encode(steps), sort_keys=True).encode()).digest()


def audit(directory):
    """Return case IDs by split and the number of byte variants per repeated step sequence."""
    root = Path(directory).resolve()
    groups = {}
    for case in load_suite(root)["cases"]:
        if case["trajectory"] is None:
            continue
        data = _relative(root, case["trajectory"]).read_bytes()
        try:
            key = _step_digest(data)
        except ValueError as exc:
            raise ValueError(f"{case['id']}: {exc}") from exc
        group = groups.setdefault(key, {"assessment": [], "tuning": [], "variants": set()})
        group[case["split"]].append(case["id"])
        group["variants"].add(hashlib.sha256(data).digest())
    return [
        {**group, "variants": len(group["variants"])}
        for group in groups.values()
        if len(group["assessment"]) + len(group["tuning"]) > 1
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(audit(args.directory), indent=2))
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
