"""Action DSL, GBNF grammar, JSON Schema, and incremental stream parsers."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any

OPS = (
    "CLICK_AX", "DBLCLICK_AX", "CLICK_XY", "TYPE", "PRESS", "HOTKEY", "SCROLL", "FOCUS",
    "WAIT", "ASK", "DONE",
)

# Grammar from SPECS.md. Continuation lines are joined at import time so every rule is on
# a single line: the Fireworks grammar backend rejects multi-line continuation rules (HTTP 400).
_GBNF_SPEC = r'''root        ::= action ("\n" action){0,7} "\n"?
action      ::= click-ax | dbl-ax | click-xy | type-cmd | press-cmd
              | hotkey-cmd | scroll-cmd | focus-cmd | wait-cmd | ask-cmd | done-cmd
click-ax    ::= "CLICK_AX " id
dbl-ax      ::= "DBLCLICK_AX " id
click-xy    ::= "CLICK_XY " coord " " coord
type-cmd    ::= "TYPE " quoted
press-cmd   ::= "PRESS " key
hotkey-cmd  ::= "HOTKEY " mod ("+" mod){0,2} "+" key
scroll-cmd  ::= "SCROLL " coord " " coord " " delta
focus-cmd   ::= "FOCUS " quoted
wait-cmd    ::= "WAIT " ms
ask-cmd     ::= "ASK " quoted
done-cmd    ::= "DONE " quoted

id          ::= [1-9] [0-9]{0,2}
coord       ::= "1000" | [1-9] [0-9]{0,2} | "0"
delta       ::= "-"? [1-9] [0-9]?
ms          ::= [1-9] [0-9]{1,3}
mod         ::= "cmd" | "ctrl" | "alt" | "shift"
key         ::= "return" | "tab" | "escape" | "space" | "delete" | "backspace"
              | "up" | "down" | "left" | "right" | [a-z0-9]
quoted      ::= "\"" ([^"\\\n\r] | "\\\"" | "\\\\"){1,160} "\""
'''


def _join_rule_continuations(spec: str) -> str:
    out: list[str] = []
    for line in spec.splitlines():
        if line.lstrip().startswith("|") and out:
            out[-1] = out[-1].rstrip() + " " + line.strip()
        else:
            out.append(line)
    return "\n".join(out).strip() + "\n"


GBNF_GRAMMAR = _join_rule_continuations(_GBNF_SPEC)

ACTION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["actions"],
    "properties": {
        "actions": {
            "type": "array",
            "minItems": 1,
            "maxItems": 8,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["op"],
                "properties": {
                    "op": {"type": "string", "enum": list(OPS)},
                    "id": {"type": "integer", "minimum": 1, "maximum": 999},
                    "x": {"type": "integer", "minimum": 0, "maximum": 1000},
                    "y": {"type": "integer", "minimum": 0, "maximum": 1000},
                    "delta": {"type": "integer", "minimum": -99, "maximum": 99},
                    "text": {"type": "string", "maxLength": 160},
                    "key": {"type": "string", "maxLength": 24},
                    "ms": {"type": "integer", "minimum": 50, "maximum": 5000},
                },
            },
        }
    },
}


class ProtocolError(ValueError):
    """Raised when model output cannot be parsed into valid actions."""


MODIFIERS = frozenset({"cmd", "ctrl", "alt", "shift"})
NAMED_KEYS = frozenset(
    {"return", "tab", "escape", "space", "delete", "backspace", "up", "down", "left", "right"}
)
ALLOWED_FIELDS: dict[str, set[str]] = {
    "CLICK_AX": {"op", "id"}, "DBLCLICK_AX": {"op", "id"},
    "CLICK_XY": {"op", "x", "y"}, "SCROLL": {"op", "x", "y", "delta"},
    "TYPE": {"op", "text"}, "FOCUS": {"op", "text"}, "ASK": {"op", "text"},
    "DONE": {"op", "text"}, "PRESS": {"op", "key"}, "HOTKEY": {"op", "key"},
    "WAIT": {"op", "ms"},
}


def _validate_op_fields(op: str, fields: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize the payload fields for a single action."""
    if op not in OPS:
        raise ProtocolError(f"unknown op: {op!r}")
    out: dict[str, Any] = {"op": op}

    def _int(name: str, lo: int, hi: int) -> int:
        val = fields.get(name)
        if val is None:
            raise ProtocolError(f"{op}: missing field {name!r}")
        if isinstance(val, bool) or not isinstance(val, int):
            raise ProtocolError(f"{op}: field {name!r} must be an integer")
        if not lo <= val <= hi:
            raise ProtocolError(f"{op}: field {name!r}={val} out of range [{lo}, {hi}]")
        return val

    def _text() -> str:
        val = fields.get("text")
        if not isinstance(val, str) or not (1 <= len(val) <= 160):
            raise ProtocolError(f"{op}: 'text' must be 1..160 chars")
        if any(c in val for c in "\n\r"):
            raise ProtocolError(f"{op}: 'text' must not contain newlines")
        return val

    def _key() -> str:
        val = fields.get("key")
        if not isinstance(val, str) or len(val) > 24:
            raise ProtocolError(f"{op}: invalid key {val!r}")
        if op == "HOTKEY":
            parts = val.split("+")
            if not 2 <= len(parts) <= 4:
                raise ProtocolError(f"HOTKEY: invalid key combo {val!r}")
            *mods, final = parts
            if not mods or any(m not in MODIFIERS for m in mods):
                raise ProtocolError(f"HOTKEY: invalid modifiers in {val!r}")
            if final in NAMED_KEYS or re.fullmatch(r"[a-z0-9]", final):
                return val
            raise ProtocolError(f"HOTKEY: invalid final key in {val!r}")
        if val in NAMED_KEYS or re.fullmatch(r"[a-z0-9]", val):
            return val
        raise ProtocolError(f"PRESS: invalid key {val!r}")

    if op in ("CLICK_AX", "DBLCLICK_AX"):
        out["id"] = _int("id", 1, 999)
    elif op == "CLICK_XY":
        out["x"], out["y"] = _int("x", 0, 1000), _int("y", 0, 1000)
    elif op == "SCROLL":
        out["x"], out["y"] = _int("x", 0, 1000), _int("y", 0, 1000)
        out["delta"] = _int("delta", -99, 99)
        if out["delta"] == 0:
            raise ProtocolError("SCROLL: delta must be non-zero")
    elif op in ("TYPE", "FOCUS", "ASK", "DONE"):
        out["text"] = _text()
    elif op in ("PRESS", "HOTKEY"):
        out["key"] = _key()
    elif op == "WAIT":
        out["ms"] = _int("ms", 50, 5000)
    return out


@dataclass(frozen=True)
class Action:
    op: str
    id: int | None = None
    x: int | None = None
    y: int | None = None
    delta: int | None = None
    text: str | None = None
    key: str | None = None
    ms: int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Action:
        if not isinstance(data, dict):
            raise ProtocolError("action must be a JSON object")
        op = data.get("op")
        if not isinstance(op, str) or op not in ALLOWED_FIELDS:
            raise ProtocolError(f"unknown or missing op: {op!r}")
        extra = set(data) - ALLOWED_FIELDS[op]
        if extra:
            raise ProtocolError(f"{op}: unexpected fields {sorted(extra)}")
        return cls(**_validate_op_fields(op, data))

    @classmethod
    def from_line(cls, line: str) -> Action:
        line = line.strip(" \t\r")
        if not line:
            raise ProtocolError("empty action line")
        op, sep, rest = line.partition(" ")
        if not sep:
            raise ProtocolError(f"missing argument in line: {line!r}")
        if op not in OPS:
            raise ProtocolError(f"unknown op: {op!r}")

        def _int_arg(raw: str, name: str) -> int:
            if not re.fullmatch(r"0|-?[1-9][0-9]{0,3}", raw):
                raise ProtocolError(f"{op}: malformed integer {name}={raw!r}")
            return int(raw)

        def _quoted_arg(raw: str) -> str:
            if len(raw) < 2 or raw[0] != '"' or raw[-1] != '"':
                raise ProtocolError(f"{op}: expected quoted string")
            body, chars, i = raw[1:-1], [], 0
            while i < len(body):
                c = body[i]
                if c == "\\":
                    if i + 1 >= len(body) or body[i + 1] not in ('"', "\\"):
                        raise ProtocolError(f"{op}: invalid escape in quoted string")
                    chars.append(body[i + 1])
                    i += 2
                    continue
                if c == '"' or c in "\n\r":
                    raise ProtocolError(f"{op}: illegal character in quoted string")
                chars.append(c)
                i += 1
            return "".join(chars)

        fields: dict[str, Any] = {"op": op}
        if op in ("CLICK_AX", "DBLCLICK_AX"):
            fields["id"] = _int_arg(rest, "id")
        elif op == "CLICK_XY":
            parts = rest.split(" ")
            if len(parts) != 2:
                raise ProtocolError(f"CLICK_XY expects 2 coords: {line!r}")
            fields["x"], fields["y"] = (_int_arg(p, "x") for p in parts)
        elif op == "SCROLL":
            parts = rest.split(" ")
            if len(parts) != 3:
                raise ProtocolError(f"SCROLL expects x y delta: {line!r}")
            fields["x"], fields["y"], fields["delta"] = (
                _int_arg(parts[0], "x"), _int_arg(parts[1], "y"), _int_arg(parts[2], "delta")
            )
        elif op in ("TYPE", "FOCUS", "ASK", "DONE"):
            fields["text"] = _quoted_arg(rest)
        elif op in ("PRESS", "HOTKEY"):
            fields["key"] = rest
        elif op == "WAIT":
            fields["ms"] = _int_arg(rest, "ms")
        return cls(**_validate_op_fields(op, fields))

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}

    def to_line(self) -> str:
        d = self.to_dict()
        op = d["op"]
        if op in ("CLICK_AX", "DBLCLICK_AX"):
            return f"{op} {d['id']}"
        if op == "CLICK_XY":
            return f"{op} {d['x']} {d['y']}"
        if op == "SCROLL":
            return f"{op} {d['x']} {d['y']} {d['delta']}"
        if op in ("TYPE", "FOCUS", "ASK", "DONE"):
            escaped = d["text"].replace("\\", "\\\\").replace('"', '\\"')
            return f'{op} "{escaped}"'
        if op in ("PRESS", "HOTKEY"):
            return f"{op} {d['key']}"
        if op == "WAIT":
            return f"{op} {d['ms']}"
        raise ProtocolError(f"unknown op: {op!r}")


def parse_action_line(line: str) -> Action:
    """Parse one newline-terminated DSL action line."""
    return Action.from_line(line)


def parse_actions_text(text: str) -> list[Action]:
    """Parse a full DSL response (1..8 newline-separated actions)."""
    lines = [ln for ln in text.replace("\r\n", "\n").split("\n") if ln.strip() != ""]
    if not 1 <= len(lines) <= 8:
        raise ProtocolError(f"expected 1..8 action lines, got {len(lines)}")
    return [parse_action_line(ln) for ln in lines]


def parse_actions_json(text: str) -> list[Action]:
    """Parse a full JSON-schema response into validated actions."""
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ProtocolError(f"invalid JSON: {exc}") from exc
    if not isinstance(obj, dict) or set(obj) != {"actions"}:
        raise ProtocolError("JSON must be an object with exactly key 'actions'")
    items = obj["actions"]
    if not isinstance(items, list) or not 1 <= len(items) <= 8:
        raise ProtocolError("'actions' must be an array of 1..8 items")
    return [Action.from_dict(item) for item in items]


class LineStreamParser:
    """Incremental DSL parser: emits each Action as soon as its newline arrives."""

    def __init__(self, *, strict: bool = True) -> None:
        self._buf = ""
        self.count = 0
        self.strict = strict
        self.malformed_count = 0

    def _parse_one(self, line: str) -> Action | None:
        try:
            action = parse_action_line(line)
        except ProtocolError:
            self.malformed_count += 1
            if self.strict:
                raise
            return None
        if self.count >= 8:
            self.malformed_count += 1
            if self.strict:
                raise ProtocolError("more than 8 actions in one response")
            return None
        self.count += 1
        return action

    def feed(self, text: str) -> list[Action]:
        self._buf += text
        emitted: list[Action] = []
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if line.strip() == "":
                continue
            action = self._parse_one(line)
            if action is not None:
                emitted.append(action)
        return emitted

    def finish(self) -> list[Action]:
        remainder, self._buf = self._buf, ""
        if remainder.strip() == "":
            return []
        action = self._parse_one(remainder)
        return [action] if action is not None else []


class JsonActionsStreamParser:
    """Incremental JSON extractor: emits each item in ``"actions": [...]`` at its ``}``."""

    # States: 0='{', 1='"actions"', 2=':', 3='[', 4=first item, 5=',' or ']',
    #         6='}', 7=next item after ',', 8=done.
    _EXPECT = {0: ("{", 1), 2: (":", 3), 3: ("[", 4), 6: ("}", 8)}

    def __init__(self, *, strict: bool = True) -> None:
        self._buf = ""
        self._pos = 0
        self._state = 0
        self._failed = False
        self.count = 0
        self.strict = strict
        self.malformed_count = 0

    def _fail(self, msg: str) -> None:
        self.malformed_count += 1
        self._failed = True
        if self.strict:
            raise ProtocolError(msg)

    def _skip_ws(self) -> int:
        n, i = len(self._buf), self._pos
        while i < n and self._buf[i] in " \t\r\n":
            i += 1
        self._pos = i
        return i

    def _scan_object(self, start: int) -> int | None:
        depth, in_str, esc = 0, False, False
        i, n = start, len(self._buf)
        while i < n:
            c = self._buf[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            elif c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return i
            i += 1
        return None

    def feed(self, text: str) -> list[Action]:
        if self._failed:
            return []
        self._buf += text
        emitted: list[Action] = []
        while not self._failed:
            i = self._skip_ws()
            if i >= len(self._buf):
                break
            ch = self._buf[i]
            if self._state in self._EXPECT:
                want, nxt = self._EXPECT[self._state]
                if ch != want:
                    self._fail(f"expected {want!r} in JSON actions stream, got {ch!r}")
                    break
                self._pos, self._state = i + 1, nxt
            elif self._state == 1:
                rem, target = self._buf[i:], '"actions"'
                if len(rem) < len(target):
                    if not target.startswith(rem):
                        self._fail(f"expected '\"actions\"' key, got {rem!r}")
                    break
                if not rem.startswith(target):
                    self._fail(f"expected '\"actions\"' key, got {rem[: len(target)]!r}")
                    break
                self._pos, self._state = i + len(target), 2
            elif self._state in (4, 7):
                if ch == "]" and self._state == 4:
                    self._pos, self._state = i + 1, 6
                    self.malformed_count += 1
                    if self.strict:
                        self._failed = True
                        raise ProtocolError("'actions' must contain at least 1 item")
                    continue
                if ch != "{":
                    self._fail(f"unexpected character in actions array: {ch!r}")
                    break
                end = self._scan_object(i)
                if end is None:
                    break
                raw = self._buf[i : end + 1]
                self._pos, self._state = end + 1, 5
                try:
                    action = Action.from_dict(json.loads(raw))
                except (json.JSONDecodeError, ProtocolError) as exc:
                    self.malformed_count += 1
                    if self.strict:
                        self._failed = True
                        raise ProtocolError(f"invalid action JSON: {exc}") from exc
                    continue
                if self.count >= 8:
                    self.malformed_count += 1
                    if self.strict:
                        self._failed = True
                        raise ProtocolError("more than 8 actions in one response")
                    continue
                self.count += 1
                emitted.append(action)
            elif self._state == 5:
                if ch in (",", "]"):
                    self._pos, self._state = i + 1, 7 if ch == "," else 6
                else:
                    self._fail(f"expected ',' or ']' in actions array, got {ch!r}")
                    break
            else:
                self._fail(f"unexpected trailing character after JSON object: {ch!r}")
                break
        if self._pos:
            self._buf, self._pos = self._buf[self._pos :], 0
        return emitted

    def finish(self) -> list[Action]:
        if self._failed:
            return []
        self._skip_ws()
        if self._state in (0, 8) and self._pos >= len(self._buf):
            return []
        self._fail("truncated JSON actions stream")
        return []


# Public incremental parser aliases.
IncrementalDSLParser = LineStreamParser
IncrementalJSONActionParser = JsonActionsStreamParser


def validate_against_ax(actions: list[Action], ax_ids: set[int], width: int, height: int) -> bool:
    """Local validity check: AX IDs exist and normalized coords are in bounds."""
    for a in actions:
        if a.op in ("CLICK_AX", "DBLCLICK_AX") and a.id not in ax_ids:
            return False
        if a.op in ("CLICK_XY", "SCROLL"):
            if a.x is None or a.y is None or not (0 <= a.x <= 1000 and 0 <= a.y <= 1000):
                return False
            if width <= 0 or height <= 0:
                return False
    return True
