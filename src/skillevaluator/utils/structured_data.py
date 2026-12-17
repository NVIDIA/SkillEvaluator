# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complexity-bounded parsing and scalar validation for untrusted manifests."""

from __future__ import annotations

import json
import re
import stat
from collections.abc import Iterator, Mapping, Sequence, Set
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import yaml
from yaml.constructor import ConstructorError
from yaml.events import (
    AliasEvent,
    CollectionEndEvent,
    CollectionStartEvent,
    Event,
    ScalarEvent,
)
from yaml.nodes import MappingNode, Node, SequenceNode

if TYPE_CHECKING:
    from pathlib import Path

MAX_STRUCTURED_DEPTH = 100
MAX_STRUCTURED_NODES = 20_000
MAX_STRUCTURED_COLLECTION_ITEMS = 1_024
MAX_YAML_ALIAS_REFERENCES = 1_024
MAX_STRUCTURED_SCALAR_CHARS = 65_536
# About 4,215 decimal digits: Python formats ints up to 4,300 digits by default.
MAX_STRUCTURED_INT_BITS = 14_000
# A YAML alias shares one node, so a consumer that stringifies the expanded graph
# (``str()``, ``repr()``, ``json.dumps``) reads one 64 KiB scalar once per alias:
# a 64 KiB file can then yield hundreds of megabytes, and gigabytes where ``repr``
# escapes each character. The graph walk therefore also budgets the characters it
# reaches, aliases included. The floor is 64 full-size scalars, which covers any
# frontmatter (a skill description is at most 1,024 characters) and the evals
# config byte cap; a longer document may expand to four times its own length,
# which a document without aliases never does. The count is of decoded characters; ``repr``
# escapes some of them, so a rendering can be several times wider.
MAX_YAML_EXPANDED_CHARS = 4_194_304
YAML_EXPANDED_CHARS_PER_INPUT_CHAR = 4
_YAML_MERGE_TAG = "tag:yaml.org,2002:merge"
_YAML_VALUE_TAG = "tag:yaml.org,2002:value"


class StructuredDataError(ValueError):
    """Base class for normalized structured-data parse failures."""


class StructuredDataSyntaxError(StructuredDataError):
    """The input does not conform to the requested serialization syntax."""


class StructuredDataLimitError(StructuredDataError):
    """The input exceeds a parser or object-graph complexity ceiling."""


class ScalarConstructionError(ConstructorError):
    """A parsed YAML scalar could not be converted to its native value."""


class _MergeBoundedSafeLoader(yaml.SafeLoader):
    """Check merge expansion on composed nodes before constructing any values."""

    def compose_document(self) -> Node:
        node = super().compose_document()
        _preflight_yaml_merge_work(node)
        return node

    def fetch_more_tokens(self) -> None:
        try:
            super().fetch_more_tokens()
        except (ValueError, OverflowError) as exc:
            raise yaml.scanner.ScannerError(None, None, f"invalid YAML value: {exc}", self.get_mark()) from exc

    def construct_object(self, node: Node, deep: bool = False) -> Any:
        try:
            return super().construct_object(node, deep=deep)
        except StructuredDataError:
            raise
        except (ValueError, OverflowError, IndexError, KeyError, AttributeError, TypeError) as exc:
            value = node.value[:80] if isinstance(node.value, str) else ""
            kind = node.tag.rsplit(":", 1)[-1]
            raise ScalarConstructionError(None, None, f"invalid {kind} value {value!r}", node.start_mark) from exc


class _UniqueKeySafeLoader(_MergeBoundedSafeLoader):
    """SafeLoader variant that rejects a mapping repeating one of its own keys.

    A merged key is not a duplicate: as in YAML 1.1, the mapping's own keys
    override merged ones and an earlier merge source overrides a later one.
    """

    def __init__(self, stream: str) -> None:
        super().__init__(stream)
        self._own_keys_checked: set[int] = set()

    def flatten_mapping(self, node: MappingNode) -> None:
        # Flattening puts the merged pairs in front of the node's own pairs, so
        # check the own keys before the first flattening, which can come from a
        # mapping that merges this node before the node itself is constructed.
        if id(node) not in self._own_keys_checked:
            self._own_keys_checked.add(id(node))
            seen: set[object] = set()
            for key_node, _ in node.value:
                if key_node.tag == _YAML_MERGE_TAG:
                    continue
                if key_node.tag == _YAML_VALUE_TAG:
                    # A plain ``=`` key; flatten_mapping makes it a string too.
                    key_node.tag = "tag:yaml.org,2002:str"
                key = self.construct_object(key_node)
                try:
                    duplicate = key in seen
                except TypeError as exc:
                    raise ConstructorError(
                        "while constructing a mapping", node.start_mark, "unhashable key", key_node.start_mark
                    ) from exc
                if duplicate:
                    raise ConstructorError(
                        "while constructing a mapping", node.start_mark, "duplicate mapping key", key_node.start_mark
                    )
                seen.add(key)
        super().flatten_mapping(node)


def _limit(message: str) -> StructuredDataLimitError:
    return StructuredDataLimitError(f"Structured data complexity limit exceeded: {message}")


def _preflight_yaml_merge_work(root: Node) -> None:
    """Bound flattened pairs, including duplicate keys that construction discards.

    PyYAML flattens merges into lists before constructing dictionaries. Count
    the projected lists on the composed node graph with memoized merge sizes;
    never expand aliases or mutate the nodes used by the real constructor.
    """
    mappings: dict[int, tuple[int, list[int]]] = {}
    seen: set[int] = set()
    pending = [root]
    while pending:
        node = pending.pop()
        identity = id(node)
        if identity in seen:
            continue
        seen.add(identity)
        if isinstance(node, MappingNode):
            own_pairs = 0
            merges = []
            for key, value in node.value:
                pending.extend((key, value))
                if key.tag != _YAML_MERGE_TAG:
                    own_pairs += 1
                elif isinstance(value, MappingNode):
                    merges.append(id(value))
                elif isinstance(value, SequenceNode):
                    # Invalid merge operands retain the constructor's syntax
                    # error; only mapping operands can multiply pair lists.
                    merges.extend(id(item) for item in value.value if isinstance(item, MappingNode))
            mappings[identity] = own_pairs, merges
        elif isinstance(node, SequenceNode):
            pending.extend(node.value)

    sizes: dict[int, int] = {}
    active: set[int] = set()
    total_work = 0
    for identity in mappings:
        stack = [(identity, False)]
        while stack:
            current, ready = stack.pop()
            if current in sizes:
                continue
            own_pairs, merges = mappings[current]
            if not ready:
                if current in active:
                    raise _limit("cyclic YAML merge")
                active.add(current)
                stack.append((current, True))
                stack.extend((merged, False) for merged in merges)
                continue
            active.remove(current)
            size = own_pairs
            for merged in merges:
                size += sizes[merged]
                if size > MAX_STRUCTURED_COLLECTION_ITEMS:
                    break
            if size > MAX_STRUCTURED_COLLECTION_ITEMS:
                raise _limit(f"YAML merge-expanded mapping size exceeds {MAX_STRUCTURED_COLLECTION_ITEMS}")
            total_work += size
            if total_work > MAX_STRUCTURED_NODES:
                raise _limit(f"YAML merge expansion work exceeds {MAX_STRUCTURED_NODES}")
            sizes[current] = size


def iter_bounded_yaml_events(raw: str) -> Iterator[Event]:
    """Yield YAML events under the parser limits. Exhaust the iterator to check the entire stream."""
    depth = 0
    nodes = 0
    aliases = 0
    try:
        for event in yaml.parse(raw, Loader=_UniqueKeySafeLoader):
            if isinstance(event, CollectionStartEvent):
                depth += 1
                if depth > MAX_STRUCTURED_DEPTH:
                    raise _limit(f"nesting depth exceeds {MAX_STRUCTURED_DEPTH}")
                nodes += 1
            elif isinstance(event, CollectionEndEvent):
                depth -= 1
            elif isinstance(event, ScalarEvent):
                nodes += 1
                if len(event.value) > MAX_STRUCTURED_SCALAR_CHARS:
                    raise _limit(f"scalar length exceeds {MAX_STRUCTURED_SCALAR_CHARS}")
            elif isinstance(event, AliasEvent):
                nodes += 1
                aliases += 1
                if aliases > MAX_YAML_ALIAS_REFERENCES:
                    raise _limit(f"alias reference count exceeds {MAX_YAML_ALIAS_REFERENCES}")
            if nodes > MAX_STRUCTURED_NODES:
                raise _limit(f"parsed node count exceeds {MAX_STRUCTURED_NODES}")
            yield event
    except StructuredDataLimitError:
        raise
    except RecursionError as exc:
        raise _limit("parser recursion") from exc
    except (yaml.YAMLError, ValueError, OverflowError) as exc:
        # The scanner converts ``%YAML`` version digits and ``\U`` escapes itself, so an over-long
        # number or an out-of-range code point raises a plain ValueError, or on Python 3.12 an
        # OverflowError for a code point above a C int. All of them are invalid YAML.
        raise StructuredDataSyntaxError("Input is not valid YAML") from exc


def _preflight_yaml(raw: str) -> None:
    for _ in iter_bounded_yaml_events(raw):
        pass


def _validate_graph(
    value: object,
    *,
    max_nodes: int = MAX_STRUCTURED_NODES,
    max_collection_items: int = MAX_STRUCTURED_COLLECTION_ITEMS,
    max_expanded_chars: int | None = None,
    max_scalar_chars: int = MAX_STRUCTURED_SCALAR_CHARS,
) -> None:
    stack: list[tuple[object, int]] = [(value, 0)]
    visits = 0
    chars = 0
    while stack:
        current, depth = stack.pop()
        visits += 1
        if visits > max_nodes:
            raise _limit(f"expanded node or edge count exceeds {max_nodes}")
        if depth > MAX_STRUCTURED_DEPTH:
            raise _limit(f"expanded nesting depth exceeds {MAX_STRUCTURED_DEPTH}")

        if isinstance(current, Mapping):
            if len(current) > max_collection_items:
                raise _limit(f"mapping size exceeds {max_collection_items}")
            for key, item in current.items():
                stack.append((item, depth + 1))
                stack.append((key, depth + 1))
        elif isinstance(current, Set):
            # ``!!set`` members are scalars, but a member can be as large as any other value. YAML
            # writes a set as a mapping, which the composed-node preflight already bounds.
            stack.extend((item, depth + 1) for item in current)
        elif isinstance(current, Sequence) and not isinstance(current, (str, bytes, bytearray)):
            if len(current) > max_collection_items:
                raise _limit(f"sequence size exceeds {max_collection_items}")
            stack.extend((item, depth + 1) for item in current)
        elif isinstance(current, (str, bytes, bytearray)):
            if len(current) > max_scalar_chars:
                raise _limit(f"scalar length exceeds {max_scalar_chars}")
            chars += len(current)
        elif isinstance(current, int):
            if current.bit_length() > MAX_STRUCTURED_INT_BITS:
                # Hexadecimal, binary, octal and sexagesimal YAML integers skip the
                # decimal digit limit of int(), and str() would then raise.
                raise _limit(f"integer size exceeds {MAX_STRUCTURED_INT_BITS} bits")
            chars += current.bit_length() // 3 + 1  # an upper bound on its decimal digits
        if max_expanded_chars is not None and chars > max_expanded_chars:
            raise _limit(f"expanded text exceeds {max_expanded_chars} characters")


def load_bounded_yaml(raw: str, *, last_key_wins: bool = False, max_expanded_chars: int | None = None) -> Any:
    """Parse one YAML document after bounded event and graph validation.

    A duplicate mapping key is a syntax error, unless ``last_key_wins`` keeps
    the last value, as agent clients do when they read Markdown frontmatter.
    ``max_expanded_chars`` bounds the text reachable by walking the expanded
    graph, aliases included; it defaults to :data:`MAX_YAML_EXPANDED_CHARS` or
    four times ``len(raw)``, whichever is larger.
    """
    _preflight_yaml(raw)
    try:
        value = yaml.load(raw, Loader=_MergeBoundedSafeLoader if last_key_wins else _UniqueKeySafeLoader)
    except StructuredDataLimitError:
        raise
    except (RecursionError, OverflowError) as exc:
        raise _limit("constructor recursion or numeric range") from exc
    except (yaml.YAMLError, ValueError, IndexError, KeyError, AttributeError, TypeError) as exc:
        # SafeLoader's scalar constructors raise the lookup and attribute errors
        # for explicitly tagged values such as ``!!int ""`` or ``!!bool nope``.
        raise StructuredDataSyntaxError("Input is not valid YAML") from exc
    if max_expanded_chars is None:
        max_expanded_chars = max(MAX_YAML_EXPANDED_CHARS, YAML_EXPANDED_CHARS_PER_INPUT_CHAR * len(raw))
    _validate_graph(value, max_expanded_chars=max_expanded_chars)
    return value


def _reject_json_constant(value: str) -> object:
    raise StructuredDataSyntaxError(f"Input is not strict JSON ({value})")


# One preflight step: a whole string (an unterminated one runs to the end of
# the input) or one bracket. Everything between two steps is numbers,
# literals, colons, commas, and whitespace, handled as one run. The string
# repeats are possessive: nothing after them can fail, so they never need to
# backtrack, and a greedy repeat would keep backtracking state for every
# escape (about 80 bytes per input byte, far more than the input).
_JSON_STEP = re.compile(r'"(?P<body>[^"\\]*+(?:\\.[^"\\]*+)*+)(?P<closed>")?|[\[\]{}]', re.DOTALL)
# An escaped UTF-16 surrogate pair decodes to one character, like any other escape.
_JSON_ESCAPE = re.compile(
    r"\\u[dD][89abAB][0-9a-fA-F]{2}\\u[dD][c-fC-F][0-9a-fA-F]{2}|\\u[0-9a-fA-F]{4}|\\.", re.DOTALL
)
# The most input characters one decoded character takes: an escaped surrogate pair.
_MAX_INPUT_CHARS_PER_CHARACTER = 12
_JSON_ITEM_CHARACTER = re.compile(r"[^\s:]")


def _json_string_length(body: str) -> int:
    """Return the decoded length of a JSON string body: one character per escape sequence."""
    if "\\" not in body:
        return len(body)
    unescaped, escapes = _JSON_ESCAPE.subn("", body)
    return len(unescaped) + escapes


@dataclass
class _JsonCollection:
    """Item bookkeeping for one open JSON array or object."""

    item_limit: int
    separators: int = 0
    has_trailing_item: bool = False

    @property
    def items(self) -> int:
        return self.separators + int(self.has_trailing_item)


class _JsonPreflight:
    """Lexical JSON bounds; strings, collections, and item separators are tokens."""

    def __init__(
        self,
        *,
        max_depth: int,
        max_tokens: int,
        max_collection_items: int,
        max_mapping_items: int | None,
        max_string_chars: int,
    ) -> None:
        self.max_depth = max_depth
        self.max_tokens = max_tokens
        self.max_collection_items = max_collection_items
        self.max_mapping_items = max_collection_items if max_mapping_items is None else max_mapping_items
        self.max_string_chars = max_string_chars
        self.open_collections: list[_JsonCollection] = []
        self.tokens = 0

    def _count_tokens(self, count: int) -> None:
        self.tokens += count
        if self.tokens > self.max_tokens:
            raise _limit(f"JSON token count exceeds {self.max_tokens}")

    def _mark_item(self) -> None:
        if self.open_collections:
            self.open_collections[-1].has_trailing_item = True

    def run(self, raw: str, start: int, end: int) -> None:
        """Account for the numbers, literals, colons, and commas in ``raw[start:end]``."""
        if not self.open_collections or start == end:
            return
        collection = self.open_collections[-1]
        separators = raw.count(",", start, end)
        if separators:
            # Report the limit that the separators reach first, in input order;
            # on the same separator the collection size is reported first.
            to_item_limit = collection.item_limit - collection.separators
            to_token_limit = self.max_tokens - self.tokens + 1
            if to_item_limit <= separators and to_item_limit <= to_token_limit:
                raise _limit(f"JSON collection size exceeds {collection.item_limit}")
            self._count_tokens(separators)
            collection.separators += separators
            collection.has_trailing_item = False
            start = raw.rindex(",", start, end) + 1
        if _JSON_ITEM_CHARACTER.search(raw, start, end):
            collection.has_trailing_item = True

    def _exceeds_string_limit(self, body: str) -> bool:
        """Return whether *body* decodes to more than ``max_string_chars`` characters.

        A decoded character takes one to twelve input characters, so only a
        body between those bounds is decoded; a longer one is refused without
        holding bookkeeping for each of its escapes.
        """
        if len(body) <= self.max_string_chars:
            return False
        if len(body) > _MAX_INPUT_CHARS_PER_CHARACTER * self.max_string_chars:
            return True
        return _json_string_length(body) > self.max_string_chars

    def string(self, body: str, *, closed: bool) -> None:
        self._mark_item()
        if self._exceeds_string_limit(body):
            raise _limit(f"JSON string length exceeds {self.max_string_chars}")
        if closed:
            self._count_tokens(1)

    def open(self, bracket: str) -> None:
        self._mark_item()
        limit = self.max_mapping_items if bracket == "{" else self.max_collection_items
        self.open_collections.append(_JsonCollection(limit))
        if len(self.open_collections) > self.max_depth:
            raise _limit(f"JSON nesting depth exceeds {self.max_depth}")
        self._count_tokens(1)

    def close(self) -> None:
        if not self.open_collections:
            return
        collection = self.open_collections.pop()
        if collection.items > collection.item_limit:
            raise _limit(f"JSON collection size exceeds {collection.item_limit}")


def preflight_json_structure(
    raw: str,
    *,
    max_depth: int = MAX_STRUCTURED_DEPTH,
    max_tokens: int = MAX_STRUCTURED_NODES,
    max_collection_items: int = MAX_STRUCTURED_COLLECTION_ITEMS,
    max_mapping_items: int | None = None,
    max_string_chars: int = MAX_STRUCTURED_SCALAR_CHARS,
) -> None:
    """Lexically bound JSON before ``json.loads`` materializes nested pairs.

    Tokens are strings, opened arrays and objects, and item separators. A
    string's length counts each escape sequence as the one character it
    decodes to. ``max_mapping_items`` bounds objects (``max_collection_items``
    when unset). The scan takes one step per string, bracket, or run of other
    input, never one step per character.
    """
    preflight = _JsonPreflight(
        max_depth=max_depth,
        max_tokens=max_tokens,
        max_collection_items=max_collection_items,
        max_mapping_items=max_mapping_items,
        max_string_chars=max_string_chars,
    )
    position = 0
    for step in _JSON_STEP.finditer(raw):
        preflight.run(raw, position, step.start())
        position = step.end()
        body = step.group("body")
        if body is not None:
            preflight.string(body, closed=step.group("closed") is not None)
        elif step.group() in "[{":
            preflight.open(step.group())
        else:
            preflight.close()
    preflight.run(raw, position, len(raw))


def reject_duplicate_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build an object while rejecting ambiguous duplicate members."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON object member")
        result[key] = value
    return result


def load_bounded_json(
    raw: str,
    *,
    max_tokens: int = MAX_STRUCTURED_NODES,
    max_collection_items: int = MAX_STRUCTURED_COLLECTION_ITEMS,
    max_nodes: int = MAX_STRUCTURED_NODES,
    max_string_chars: int = MAX_STRUCTURED_SCALAR_CHARS,
    unique_keys: bool = False,
) -> Any:
    """Parse strict JSON and validate its expanded object graph iteratively.

    The lexical preflight (:func:`preflight_json_structure`) allows
    ``max_tokens`` tokens; the parsed graph allows ``max_nodes`` values and
    keys; both allow ``max_collection_items`` items in one array or object and
    ``max_string_chars`` characters in one string. A caller with larger
    documents (npm lockfiles, saved reports) raises them. ``unique_keys``
    rejects an object that repeats a member name. A syntax error names the
    parser's reason and position, or the rejected constant (``NaN``).
    """
    preflight_json_structure(
        raw, max_tokens=max_tokens, max_collection_items=max_collection_items, max_string_chars=max_string_chars
    )
    try:
        value = json.loads(
            raw,
            parse_constant=_reject_json_constant,
            object_pairs_hook=reject_duplicate_object_pairs if unique_keys else None,
        )
    except StructuredDataSyntaxError:
        raise
    except (RecursionError, OverflowError) as exc:
        raise _limit("JSON parser recursion or numeric range") from exc
    except (json.JSONDecodeError, ValueError) as exc:
        raise StructuredDataSyntaxError(f"Input is not valid JSON: {exc}") from exc
    _validate_graph(
        value, max_nodes=max_nodes, max_collection_items=max_collection_items, max_scalar_chars=max_string_chars
    )
    return value


def read_bounded_file(path: Path, *, max_bytes: int) -> bytes:
    """Read a regular file of at most ``max_bytes`` bytes.

    ``stat`` and ``open`` failures raise ``OSError``. A path that is not a
    regular file, or holds more than ``max_bytes`` bytes, raises ``ValueError``
    with a short reason. The read itself is bounded, so a file that grows after
    the ``stat`` check still stops at the cap.
    """
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("not a regular file")
    if info.st_size > max_bytes:
        raise ValueError(f"larger than {max_bytes} bytes")
    with path.open("rb") as stream:
        data = stream.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"larger than {max_bytes} bytes")
    return data


def require_bounded_string(
    value: object,
    field: str,
    *,
    max_chars: int,
    allow_empty: bool = False,
) -> str:
    """Return a real bounded string without coercing attacker-controlled objects."""
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")
    if not allow_empty and not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    if len(value) > max_chars:
        raise ValueError(f"{field} exceeds the {max_chars}-character limit")
    return value
