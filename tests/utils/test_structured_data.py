# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import tracemalloc
from collections.abc import Callable
from pathlib import Path

import pytest
from tests.yaml_alias_fixtures import scalar_alias_fan_yaml

from skillevaluator.utils import structured_data
from skillevaluator.utils.structured_data import (
    StructuredDataLimitError,
    StructuredDataSyntaxError,
    load_bounded_json,
    load_bounded_yaml,
    preflight_json_structure,
    read_bounded_file,
    require_bounded_string,
)


def _alias_dag(levels: int) -> str:
    lines = ["seed: &a0 [safe, safe]"]
    lines.extend(f"a{i}: &a{i} [*a{i - 1}, *a{i - 1}]" for i in range(1, levels + 1))
    lines.append(f"value: *a{levels}")
    return "\n".join(lines)


def test_bounded_yaml_rejects_deep_nesting_without_recursion_error() -> None:
    raw = "value: " + ("[" * 1_500) + "safe" + ("]" * 1_500)

    with pytest.raises(StructuredDataLimitError, match=r"depth|complex|limit"):
        load_bounded_yaml(raw)


def test_bounded_yaml_counts_alias_graph_occurrences() -> None:
    with pytest.raises(StructuredDataLimitError, match=r"node|edge|alias|complex|limit"):
        load_bounded_yaml(_alias_dag(20))


def test_bounded_yaml_rejects_duplicate_mapping_keys() -> None:
    with pytest.raises(StructuredDataSyntaxError, match=r"YAML|valid|syntax"):
        load_bounded_yaml("name: first\nname: second\n")


def test_bounded_yaml_can_keep_the_last_duplicate_key_like_frontmatter_readers() -> None:
    assert load_bounded_yaml("name: first\nname: second\n", last_key_wins=True) == {"name": "second"}
    with pytest.raises(StructuredDataLimitError, match=r"scalar"):
        load_bounded_yaml("name: " + "x" * 70_000, last_key_wins=True)


def _merge_alias_dag(levels: int) -> str:
    lines = ["seed: &a0 {name: safe}"]
    lines.extend(f"a{i}: &a{i} {{<<: [*a{i - 1}, *a{i - 1}]}}" for i in range(1, levels + 1))
    return "\n".join(lines)


@pytest.mark.parametrize("last_key_wins", [False, True])
def test_bounded_yaml_rejects_merge_expansion_before_allocating_its_pairs(last_key_wins: bool) -> None:
    # Only one key survives each merge, but flattening the aliases first copies
    # over a million pairs. Neither event counts nor the final dict catch it.
    raw = _merge_alias_dag(20)

    def parse() -> None:
        with pytest.raises(StructuredDataLimitError, match=r"merge"):
            load_bounded_yaml(raw, last_key_wins=last_key_wins)

    assert _traced_peak_bytes(parse) < 2_000_000


@pytest.mark.parametrize("last_key_wins", [False, True])
def test_bounded_yaml_preserves_a_merge_with_distinct_keys(last_key_wins: bool) -> None:
    raw = "defaults: &defaults {enabled: true}\nvalue: {<<: *defaults, name: demo}"

    assert load_bounded_yaml(raw, last_key_wins=last_key_wins) == {
        "defaults": {"enabled": True},
        "value": {"enabled": True, "name": "demo"},
    }


def test_bounded_yaml_preserves_merge_precedence_and_duplicate_key_policy() -> None:
    raw = (
        "first: &first {name: first, enabled: true}\n"
        "second: &second {name: second, count: 2}\n"
        "value: {<<: [*first, *second], count: 3}"
    )

    # Own keys override merged ones and an earlier merge source wins, so
    # neither overlap is a duplicate key, in either mode.
    for last_key_wins in (False, True):
        assert load_bounded_yaml(raw, last_key_wins=last_key_wins)["value"] == {
            "name": "first",
            "enabled": True,
            "count": 3,
        }
    with pytest.raises(StructuredDataSyntaxError):
        load_bounded_yaml(raw + "\nrepeated: {<<: *first, count: 1, count: 2}")


def test_bounded_yaml_lets_own_keys_override_a_merge_in_unique_key_mode() -> None:
    raw = "defaults: &defaults\n  timeout: 10\n  retries: 2\nservice:\n  <<: *defaults\n  timeout: 30\n"

    assert load_bounded_yaml(raw)["service"] == {"timeout": 30, "retries": 2}


def test_bounded_yaml_checks_own_keys_of_a_mapping_flattened_as_a_merge_source_first() -> None:
    # The outer mapping flattens ``inner`` (merging ``base`` into it) before
    # ``inner`` itself is constructed; its own keys still decide duplicates.
    raw = "base: &base {timeout: 10}\nouter: {inner: &inner {<<: *base, timeout: 30}, <<: *inner}"

    assert load_bounded_yaml(raw)["outer"] == {"inner": {"timeout": 30}, "timeout": 30}
    with pytest.raises(StructuredDataSyntaxError):
        load_bounded_yaml("base: &base {a: 1}\nouter: {inner: &inner {<<: *base, b: 1, b: 2}, <<: *inner}")


@pytest.mark.parametrize("last_key_wins", [False, True])
def test_bounded_yaml_bounds_total_merge_work_across_individually_small_mappings(last_key_wins: bool) -> None:
    seed = ", ".join(f"k{i}: {i}" for i in range(128))
    raw = "seed: &seed {" + seed + "}\n"
    raw += "\n".join(f"a{i}: {{<<: *seed}}" for i in range(200))

    with pytest.raises(StructuredDataLimitError, match=r"merge"):
        load_bounded_yaml(raw, last_key_wins=last_key_wins)


def test_bounded_json_rejects_deep_nesting_and_non_json_syntax() -> None:
    raw = '{"value":' + ("[" * 1_500) + "0" + ("]" * 1_500) + "}"
    with pytest.raises(StructuredDataLimitError, match=r"depth|complex|limit"):
        load_bounded_json(raw)

    with pytest.raises(StructuredDataSyntaxError, match=r"JSON|syntax|valid"):
        load_bounded_json("name: yaml-only")


@pytest.mark.parametrize(
    "escape",
    [r"\u0041", r"\n", r"\\", r"\"", r"\ud83d\ude00"],
    ids=["unicode", "newline", "backslash", "quote", "surrogate-pair"],
)
def test_json_preflight_counts_each_escape_as_one_character(escape: str) -> None:
    preflight_json_structure('["' + escape * 4 + '"]', max_string_chars=4)

    with pytest.raises(StructuredDataLimitError, match=r"string length exceeds 4"):
        preflight_json_structure('["' + escape * 5 + '"]', max_string_chars=4)


def test_json_preflight_does_not_treat_an_escaped_backslash_as_an_escape_prefix() -> None:
    # ``\\u0041`` decodes to six characters: a backslash and "u0041".
    preflight_json_structure(r'["\\u0041"]', max_string_chars=6)

    with pytest.raises(StructuredDataLimitError, match=r"string length exceeds 5"):
        preflight_json_structure(r'["\\u0041"]', max_string_chars=5)


def test_json_preflight_bounds_an_unterminated_string() -> None:
    with pytest.raises(StructuredDataLimitError, match=r"string length exceeds 3"):
        preflight_json_structure('["abcd', max_string_chars=3)


def _traced_peak_bytes(callback: Callable[[], object]) -> int:
    """Return the most memory *callback* held at once, as tracemalloc sees it."""
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        before, _peak = tracemalloc.get_traced_memory()
        callback()
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()
    return peak - before


def test_json_preflight_scans_a_string_of_escapes_in_memory_linear_in_its_size() -> None:
    # A 256 KiB string value made only of escapes. A backtracking repeat kept regex
    # state for every escape (about 80 bytes per input byte, so an 8 MiB lockfile
    # peaked at 655 MiB); the scan may hold only a few copies of the input.
    raw = '{"a": "' + '\\"' * 131_072 + '"}'

    def scan() -> None:
        with pytest.raises(StructuredDataLimitError, match=r"string length exceeds 65536"):
            preflight_json_structure(raw)

    assert _traced_peak_bytes(scan) < 16 * len(raw)


def test_json_preflight_refuses_a_string_far_past_the_limit_without_decoding_its_escapes() -> None:
    # One decoded character takes at most twelve input characters (an escaped
    # surrogate pair), so a 1 MiB body cannot fit 65,536 characters; decoding it
    # would hold bookkeeping for each of its 524,288 escapes.
    raw = '{"a": "' + '\\"' * 524_288 + '"}'

    def scan() -> None:
        with pytest.raises(StructuredDataLimitError, match=r"string length exceeds 65536"):
            preflight_json_structure(raw)

    assert _traced_peak_bytes(scan) < 2 * len(raw)


@pytest.mark.parametrize(
    ("body", "max_string_chars"),
    [
        # Twelve input characters decode to one: the bound is exact.
        ("\\ud83d\\ude00" * 4, 4),
        ("\\u0041" * 4, 4),
        ("a" * 4, 4),
    ],
)
def test_json_preflight_decodes_a_body_within_twelve_characters_per_allowed_character(
    body: str, max_string_chars: int
) -> None:
    preflight_json_structure(f'["{body}"]', max_string_chars=max_string_chars)

    with pytest.raises(StructuredDataLimitError, match=rf"string length exceeds {max_string_chars - 1}"):
        preflight_json_structure(f'["{body}"]', max_string_chars=max_string_chars - 1)


@pytest.mark.parametrize(
    ("raw", "max_string_chars", "max_tokens"),
    [
        ('["a\\"b"]', 3, 2),
        ('["a\\\\", "b"]', 2, 4),
        ('["\\"\\"\\""]', 3, 2),
        ('["x", "y\\\\", {"k": "v\\u00e9"}]', 2, 8),
    ],
)
def test_json_preflight_reads_strings_with_escapes_as_whole_tokens(
    raw: str, max_string_chars: int, max_tokens: int
) -> None:
    preflight_json_structure(raw, max_string_chars=max_string_chars, max_tokens=max_tokens)

    with pytest.raises(StructuredDataLimitError, match=r"string length exceeds"):
        preflight_json_structure(raw, max_string_chars=max_string_chars - 1, max_tokens=max_tokens)
    with pytest.raises(StructuredDataLimitError, match=r"token count exceeds"):
        preflight_json_structure(raw, max_string_chars=max_string_chars, max_tokens=max_tokens - 1)


def test_json_preflight_leaves_a_trailing_lone_backslash_outside_an_unterminated_string() -> None:
    # The string body stops before a backslash that has no character to escape.
    preflight_json_structure('["ab\\', max_string_chars=2)

    with pytest.raises(StructuredDataLimitError, match=r"string length exceeds 1"):
        preflight_json_structure('["ab\\', max_string_chars=1)


@pytest.mark.parametrize(
    ("raw", "limits", "message"),
    [
        ("[1, 2, 3]", {"max_collection_items": 2}, r"collection size exceeds 2"),
        ("[[1, 2, 3]]", {"max_collection_items": 2}, r"collection size exceeds 2"),
        ("[1, 2, ]", {"max_collection_items": 2}, r"collection size exceeds 2"),
        ('{"a": 1, "b": 2}', {"max_mapping_items": 1}, r"collection size exceeds 1"),
        ("[[[0]]]", {"max_depth": 2}, r"nesting depth exceeds 2"),
        ('["a", "b"]', {"max_tokens": 3}, r"token count exceeds 3"),
        ("[1, 2, 3]", {"max_tokens": 2}, r"token count exceeds 2"),
        # On the same separator the collection size is reported before the token count.
        ("[1, 2, 3]", {"max_tokens": 2, "max_collection_items": 2}, r"collection size exceeds 2"),
    ],
)
def test_json_preflight_enforces_each_limit(raw: str, limits: dict[str, int], message: str) -> None:
    with pytest.raises(StructuredDataLimitError, match=message):
        preflight_json_structure(raw, **limits)


@pytest.mark.parametrize(
    ("raw", "limits"),
    [
        ("[1, 2]", {"max_collection_items": 2}),
        ("[1, 2 ]", {"max_collection_items": 2}),
        ('{"a": [1, 2, 3]}', {"max_mapping_items": 1, "max_collection_items": 3}),
        ("[[0]]", {"max_depth": 2}),
        ('["a", "b"]', {"max_tokens": 4}),
        # Separators outside any array or object are not tokens.
        ("1, 2, 3", {"max_tokens": 0}),
        ('"[{,}]"', {"max_tokens": 1, "max_depth": 1}),
    ],
)
def test_json_preflight_accepts_input_at_each_limit(raw: str, limits: dict[str, int]) -> None:
    preflight_json_structure(raw, **limits)


@pytest.mark.parametrize("value", [["unsafe"], {"unsafe": True}, 3, True])
def test_require_bounded_string_never_stringifies_containers(value: object) -> None:
    with pytest.raises(ValueError, match=r"field.*string"):
        require_bounded_string(value, "field", max_chars=32)


def test_require_bounded_string_enforces_length_and_nonempty() -> None:
    with pytest.raises(ValueError, match=r"field.*limit|too long|32"):
        require_bounded_string("x" * 33, "field", max_chars=32)
    with pytest.raises(ValueError, match=r"field.*non-empty"):
        require_bounded_string("   ", "field", max_chars=32)
    assert require_bounded_string(" safe ", "field", max_chars=32) == " safe "


def test_bounded_json_syntax_errors_name_the_parser_reason_and_the_constant() -> None:
    """The shared loader words syntax errors as the npm lockfile loader it replaced did."""
    with pytest.raises(StructuredDataSyntaxError, match=r"^Input is not valid JSON: Expecting value: line 1 column 1"):
        load_bounded_json("name: yaml-only")
    with pytest.raises(StructuredDataSyntaxError, match=r"^Input is not strict JSON \(NaN\)$"):
        load_bounded_json("[NaN]")


def test_bounded_json_limit_overrides_apply_to_the_preflight_and_the_parsed_graph() -> None:
    wide = "[" + ",".join(["1"] * 2_000) + "]"
    with pytest.raises(StructuredDataLimitError, match=r"collection size exceeds 1024"):
        load_bounded_json(wide)
    assert len(load_bounded_json(wide, max_collection_items=2_000)) == 2_000

    with pytest.raises(StructuredDataLimitError, match=r"token count exceeds 1000"):
        load_bounded_json(wide, max_tokens=1_000, max_collection_items=2_000)

    # 600 one-item arrays: 1,200 preflight tokens (opening brackets and separators), 1,201 parsed values.
    nested = "[" + ",".join(["[1]"] * 600) + "]"
    assert len(load_bounded_json(nested, max_nodes=1_201)) == 600
    with pytest.raises(StructuredDataLimitError, match=r"node or edge count exceeds 1200"):
        load_bounded_json(nested, max_nodes=1_200)


def test_bounded_json_string_limit_and_unique_keys_are_opt_in() -> None:
    long = '["' + "x" * 70_000 + '"]'
    with pytest.raises(StructuredDataLimitError):
        load_bounded_json(long)
    assert load_bounded_json(long, max_string_chars=70_000) == ["x" * 70_000]

    assert load_bounded_json('{"a": 1, "a": 2}') == {"a": 2}
    with pytest.raises(StructuredDataSyntaxError, match="Duplicate JSON object member"):
        load_bounded_json('{"a": 1, "a": 2}', unique_keys=True)


def test_read_bounded_file_rejects_non_files_and_oversized_files(tmp_path: Path) -> None:
    path = tmp_path / "report.json"
    path.write_bytes(b"12345678")
    assert read_bounded_file(path, max_bytes=8) == b"12345678"
    with pytest.raises(ValueError, match=r"^larger than 7 bytes$"):
        read_bounded_file(path, max_bytes=7)
    with pytest.raises(ValueError, match=r"^not a regular file$"):
        read_bounded_file(tmp_path, max_bytes=8)
    with pytest.raises(OSError):
        read_bounded_file(tmp_path / "missing.json", max_bytes=8)


@pytest.mark.parametrize("last_key_wins", [False, True])
def test_bounded_yaml_reads_a_plain_equals_key_as_a_string(last_key_wins: bool) -> None:
    assert load_bounded_yaml("=: 1\nother: {=: 2, <<: {b: 3}}", last_key_wins=last_key_wins) == {
        "=": 1,
        "other": {"=": 2, "b": 3},
    }


@pytest.mark.parametrize("last_key_wins", [False, True])
def test_bounded_yaml_bounds_a_set_like_a_mapping(last_key_wins: bool) -> None:
    # A !!set is written as a mapping, so the composed-node preflight bounds it.
    assert load_bounded_yaml("skills: !!set {a, b}", last_key_wins=last_key_wins) == {"skills": {"a", "b"}}
    raw = "skills: !!set\n" + "".join(f"  ? k{i}\n" for i in range(1_025))

    with pytest.raises(StructuredDataLimitError, match=r"mapping size exceeds 1024"):
        load_bounded_yaml(raw, last_key_wins=last_key_wins)


@pytest.mark.parametrize(
    "scalar",
    ["0x" + "f" * 4_000, "0b" + "1" * 16_000, "0" + "7" * 6_000, "1" + ":59" * 3_000],
    ids=["hex", "binary", "octal", "sexagesimal"],
)
def test_bounded_yaml_rejects_integers_too_large_to_format(scalar: str) -> None:
    with pytest.raises(StructuredDataLimitError, match=r"integer size exceeds"):
        load_bounded_yaml(f"version: {scalar}")


def test_bounded_yaml_accepts_an_integer_at_the_size_limit() -> None:
    value = load_bounded_yaml("version: 0x" + "f" * 3_500)["version"]

    assert value.bit_length() == 14_000
    assert len(str(value)) == 4_215


@pytest.mark.parametrize("last_key_wins", [False, True])
@pytest.mark.parametrize(
    "raw",
    [
        'version: !!int ""',
        'version: !!int "-"',
        'version: !!int "+"',
        'version: !!int "_"',
        'version: !!float ""',
        'version: !!float "__"',
        'enabled: !!bool ""',
        "enabled: !!bool nope",
        'released: !!timestamp ""',
        "released: !!timestamp later",
    ],
)
def test_bounded_yaml_reports_invalid_tagged_scalars_as_syntax_errors(raw: str, last_key_wins: bool) -> None:
    with pytest.raises(StructuredDataSyntaxError, match=r"not valid YAML"):
        load_bounded_yaml(raw, last_key_wins=last_key_wins)


def test_bounded_yaml_budgets_the_characters_reached_through_aliases() -> None:
    # 65 KB of YAML, 7,776 visits of one 65,000-character scalar: under the node, alias and scalar
    # limits, but ``str()`` of it is 505 MB. Only the walk is run here; the test never stringifies.
    raw = scalar_alias_fan_yaml(levels=4, fan=6, size=65_000)

    with pytest.raises(StructuredDataLimitError, match=r"expanded text exceeds 4194304 characters"):
        load_bounded_yaml(raw)


def test_bounded_yaml_expanded_character_budget_is_a_parameter() -> None:
    raw = 'a: &a "' + "x" * 600 + '"\nb: *a\n'

    assert load_bounded_yaml(raw)["b"] == "x" * 600
    with pytest.raises(StructuredDataLimitError, match=r"expanded text exceeds 1000 characters"):
        load_bounded_yaml(raw, max_expanded_chars=1_000)


def test_bounded_yaml_allows_exactly_four_times_the_input_length_above_the_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(structured_data, "MAX_YAML_EXPANDED_CHARS", 1)
    scalar = "x" * 300

    def document(uses: int) -> str:
        return f'a: &a "{scalar}"\n' + "".join(f"k{i}: *a\n" for i in range(uses))

    def reached(uses: int) -> int:
        # Each key and each value the walk visits: the anchor's own key and value, then a key and an alias per use.
        return len("a") + len(scalar) + sum(len(f"k{i}") + len(scalar) for i in range(uses))

    # The most uses that stay within four times the document's own length.
    uses = 0
    while reached(uses + 1) <= structured_data.YAML_EXPANDED_CHARS_PER_INPUT_CHAR * len(document(uses + 1)):
        uses += 1
    assert 1 < uses < 40

    assert len(load_bounded_yaml(document(uses))) == uses + 1
    with pytest.raises(StructuredDataLimitError, match=r"expanded text exceeds"):
        load_bounded_yaml(document(uses + 1))


def test_bounded_yaml_counts_the_decimal_digits_of_an_integer_reached_through_aliases() -> None:
    # An integer of 14,000 bits counts as about 4,700 characters, so 1,000 references pass a 4.2 MB
    # budget as 3,500-character strings but not as integers of the same hexadecimal length.
    as_string = 'n: &n "' + "f" * 3_500 + '"\n' + "".join(f"k{i}: *n\n" for i in range(1_000))
    as_integer = "n: &n 0x" + "f" * 3_500 + "\n" + "".join(f"k{i}: *n\n" for i in range(1_000))

    assert len(load_bounded_yaml(as_string)) == 1_001
    with pytest.raises(StructuredDataLimitError, match=r"expanded text exceeds"):
        load_bounded_yaml(as_integer)


def test_bounded_yaml_counts_the_decoded_bytes_of_a_binary_scalar_reached_through_aliases() -> None:
    # 64,000 base64 characters decode to 48,000 bytes: 80 references fit the budget, 100 do not.
    def document(uses: int) -> str:
        return "b: &b !!binary " + "QUFB" * 16_000 + "\n" + "".join(f"k{i}: *b\n" for i in range(uses))

    assert len(load_bounded_yaml(document(80))) == 81
    with pytest.raises(StructuredDataLimitError, match=r"expanded text exceeds"):
        load_bounded_yaml(document(100))


def test_bounded_yaml_accepts_a_document_without_aliases_at_the_per_scalar_limit() -> None:
    raw = "".join(f'k{i}: "{"y" * 65_000}"\n' for i in range(8))

    assert len(load_bounded_yaml(raw)) == 8


def test_bounded_json_has_no_expanded_character_budget() -> None:
    # JSON has no aliases, so its expanded size is its input size.
    raw = "[" + ",".join(['"' + "z" * 60_000 + '"'] * 80) + "]"

    assert len(load_bounded_json(raw, max_nodes=200)) == 80


def test_bounded_yaml_walks_the_members_of_a_set() -> None:
    # A set member is a scalar like any other: a 5,000-digit integer in it would make ``str()`` raise.
    with pytest.raises(StructuredDataLimitError, match=r"integer size exceeds"):
        load_bounded_yaml("skills: !!set {0x" + "f" * 5_000 + "}")
    assert load_bounded_yaml("skills: !!set {a, b}") == {"skills": {"a", "b"}}


@pytest.mark.usefixtures("default_int_digit_limit")
@pytest.mark.parametrize("last_key_wins", [False, True])
@pytest.mark.parametrize(
    "raw",
    ["%YAML 1." + "1" * 4_301 + "\n---\na: 1\n", 'a: "\\UFFFFFFFF"\n', 'a: "\\U00110000"\n'],
    ids=["yaml-directive-digits", "escape-above-a-c-int", "escape-above-unicode"],
)
def test_bounded_yaml_reports_a_scanner_value_error_as_a_syntax_error(raw: str, last_key_wins: bool) -> None:
    # PyYAML's scanner converts these itself and raises a plain ValueError, not a YAMLError.
    with pytest.raises(StructuredDataSyntaxError, match=r"not valid YAML"):
        load_bounded_yaml(raw, last_key_wins=last_key_wins)


def test_bounded_yaml_reports_a_scanner_overflow_error_as_a_syntax_error(monkeypatch: pytest.MonkeyPatch) -> None:
    # Python 3.12's ``chr()`` raises OverflowError, not ValueError, for a code point above a C int.
    # Simulate it, so the case does not depend on the interpreter running the tests.
    def overflow(*args: object, **kwargs: object) -> object:
        raise OverflowError("Python int too large to convert to C int")

    monkeypatch.setattr(structured_data.yaml, "parse", overflow)

    with pytest.raises(StructuredDataSyntaxError, match=r"not valid YAML") as caught:
        load_bounded_yaml("a: 1\n")
    assert isinstance(caught.value.__cause__, OverflowError)


def test_bounded_yaml_rejects_the_reported_alias_graph_at_its_reported_size() -> None:
    # Nine levels of nine-way fan-out in a few hundred bytes. Only the loader runs here, and it
    # never stringifies the graph, so this stays cheap if the limit regresses.
    from tests.yaml_alias_fixtures import REPORTED_LEVELS, alias_bomb_frontmatter

    with pytest.raises(StructuredDataLimitError, match=r"expanded node or edge count"):
        load_bounded_yaml(alias_bomb_frontmatter(REPORTED_LEVELS), last_key_wins=True)
