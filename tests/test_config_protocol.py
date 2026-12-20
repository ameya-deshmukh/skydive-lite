"""Tests for open-weights model allowlist, cost estimation, GBNF/JSON schemas, and DSL parsers."""

import json

import pytest

from skydive_lite.config import (
    MODEL_CATALOG,
    ModelNotAllowedError,
    assert_open_weights_model,
    estimate_cost_usd,
)
from skydive_lite.protocol import (
    ACTION_JSON_SCHEMA,
    GBNF_GRAMMAR,
    Action,
    JsonActionsStreamParser,
    LineStreamParser,
    ProtocolError,
    parse_action_line,
    parse_actions_json,
    parse_actions_text,
    validate_against_ax,
)

# --- config: open-weights allowlist ---


@pytest.mark.parametrize(
    "model_id",
    [
        "auto",
        "accounts/fireworks/routers/deepseek-v4p1-flash-1214-ultrafast",
        "accounts/fireworks/routers/deepseek-v4p1-flash-1017-ultrafast",
        "accounts/fireworks/models/deepseek-v4p1-flash-1214",
        "accounts/fireworks/routers/kimi-k3p1-pro-ultrafast",
        "accounts/fireworks/models/glm-5p3-flash",
        "accounts/fireworks/routers/glm-flash-latest",
        "accounts/fireworks/models/qwen3-vl-235b",
        "accounts/fireworks/models/nemotron-nano-12b",
    ],
)
def test_assert_open_weights_accepts_allowed(model_id):
    assert assert_open_weights_model(model_id) == model_id


@pytest.mark.parametrize(
    "model_id",
    [
        "",
        "   ",
        "claude-sonnet-4-5",
        "gpt-4o",
        "accounts/anthropic/models/claude-3",
        "accounts/fireworks/models/claude-3-5-sonnet",
        "accounts/fireworks/models/gpt-4o",
        "accounts/fireworks/models/gemini-2.5-pro",
        "accounts/fireworks/models/llama-3-70b",
        "accounts/fireworks/models/mixtral-8x7b",
        "deepseek-v4p1-flash-1214-ultrafast",  # missing accounts/fireworks prefix
        "https://api.openai.com/v1/chat/completions",
        "auto/gpt-4o",
    ],
)
def test_assert_open_weights_rejects_disallowed(model_id):
    with pytest.raises(ModelNotAllowedError):
        assert_open_weights_model(model_id)


def test_model_catalog_ids_all_allowed():
    for spec in MODEL_CATALOG.values():
        assert_open_weights_model(spec.model_id)
        for fb in spec.fallbacks:
            assert_open_weights_model(fb)


def test_estimate_cost_usd():
    spec = MODEL_CATALOG["standard"]
    cost = estimate_cost_usd(
        spec, prompt_tokens=1_000_000, cached_tokens=500_000, completion_tokens=0
    )
    assert cost == pytest.approx(0.5 * 0.15 + 0.5 * 0.075)


# --- protocol: schemas ---


def test_grammar_contains_required_rules():
    for rule in (
        "root        ::=",
        'click-ax    ::= "CLICK_AX " id',
        'hotkey-cmd  ::= "HOTKEY " mod ("+" mod){0,2} "+" key',
        'quoted      ::= "\\""',
        'action      ::= click-ax | dbl-ax | click-xy | type-cmd | press-cmd | hotkey-cmd | '
        "scroll-cmd | focus-cmd | wait-cmd | ask-cmd | done-cmd",
        'key         ::= "return" | "tab" | "escape" | "space" | "delete" | "backspace" | '
        '"up" | "down" | "left" | "right" | [a-z0-9]',
    ):
        assert rule in GBNF_GRAMMAR


def test_grammar_rules_are_single_line():
    # Fireworks' grammar backend rejects continuation lines starting with '|'.
    for line in GBNF_GRAMMAR.splitlines():
        assert not line.lstrip().startswith("|")


def test_json_schema_shape():
    assert ACTION_JSON_SCHEMA["additionalProperties"] is False
    assert ACTION_JSON_SCHEMA["required"] == ["actions"]
    items = ACTION_JSON_SCHEMA["properties"]["actions"]["items"]
    assert items["properties"]["op"]["enum"][0] == "CLICK_AX"
    assert len(items["properties"]["op"]["enum"]) == 11
    assert items["properties"]["id"]["maximum"] == 999
    assert items["properties"]["x"]["maximum"] == 1000
    assert items["properties"]["delta"]["minimum"] == -99
    assert items["properties"]["text"]["maxLength"] == 160
    assert items["properties"]["ms"]["maximum"] == 5000


# --- protocol: line DSL ---


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("CLICK_AX 7", Action(op="CLICK_AX", id=7)),
        ("DBLCLICK_AX 12", Action(op="DBLCLICK_AX", id=12)),
        ("CLICK_XY 0 1000", Action(op="CLICK_XY", x=0, y=1000)),
        ("SCROLL 500 400 -5", Action(op="SCROLL", x=500, y=400, delta=-5)),
        ('TYPE "hello world"', Action(op="TYPE", text="hello world")),
        ('TYPE "say \\"hi\\" \\\\ bye"', Action(op="TYPE", text='say "hi" \\ bye')),
        ("PRESS return", Action(op="PRESS", key="return")),
        ("PRESS a", Action(op="PRESS", key="a")),
        ("HOTKEY cmd+shift+delete", Action(op="HOTKEY", key="cmd+shift+delete")),
        ("HOTKEY cmd+a", Action(op="HOTKEY", key="cmd+a")),
        ('FOCUS "Search Notes"', Action(op="FOCUS", text="Search Notes")),
        ("WAIT 250", Action(op="WAIT", ms=250)),
        ('ASK "Delete this file?"', Action(op="ASK", text="Delete this file?")),
        ('DONE "saved"', Action(op="DONE", text="saved")),
    ],
)
def test_parse_action_line_valid(line, expected):
    assert parse_action_line(line) == expected
    assert parse_action_line(expected.to_line()) == expected


@pytest.mark.parametrize(
    "line",
    [
        "",
        "CLICK_AX",
        "CLICK_AX 0",
        "CLICK_AX 1000",
        "CLICK_AX abc",
        "CLICK_XY 1001 10",
        "CLICK_XY 10",
        "SCROLL 10 20 0",
        "SCROLL 10 20 -100",
        "TYPE unquoted",
        'TYPE ""',
        'TYPE "line\nbreak"',
        'TYPE "bad \\n escape"',
        "PRESS shift",
        "HOTKEY a",
        "HOTKEY cmd+",
        "WAIT 49",
        "WAIT 5001",
        "UNKNOWN 1",
        'DONE "x" trailing',
    ],
)
def test_parse_action_line_invalid(line):
    with pytest.raises(ProtocolError):
        parse_action_line(line)


def test_parse_actions_text_limits():
    actions = parse_actions_text('CLICK_AX 1\nTYPE "hi"\nDONE "ok"\n')
    assert [a.op for a in actions] == ["CLICK_AX", "TYPE", "DONE"]
    assert len(parse_actions_text("\n".join(["WAIT 100"] * 8))) == 8
    with pytest.raises(ProtocolError):
        parse_actions_text("\n".join(["WAIT 100"] * 9))
    with pytest.raises(ProtocolError):
        parse_actions_text("   \n  ")


def test_line_stream_parser_emits_on_newline():
    parser = LineStreamParser()
    assert parser.feed("CLICK_") == []
    assert parser.feed("AX 7") == []
    emitted = parser.feed('\nTYPE "Stand')
    assert emitted == [Action(op="CLICK_AX", id=7)]
    emitted = parser.feed('up"\nDONE "ok"')
    assert emitted == [Action(op="TYPE", text="Standup")]
    assert parser.finish() == [Action(op="DONE", text="ok")]
    assert parser.finish() == []


# --- protocol: JSON schema parsing & incremental extraction ---


def test_parse_actions_json_valid():
    payload = {
        "actions": [
            {"op": "CLICK_AX", "id": 7},
            {"op": "CLICK_XY", "x": 100, "y": 200},
            {"op": "SCROLL", "x": 10, "y": 20, "delta": -3},
            {"op": "TYPE", "text": "hello"},
            {"op": "HOTKEY", "key": "cmd+shift+s"},
            {"op": "WAIT", "ms": 250},
            {"op": "DONE", "text": "done"},
        ]
    }
    actions = parse_actions_json(json.dumps(payload))
    assert len(actions) == 7
    assert actions[0] == Action(op="CLICK_AX", id=7)
    assert actions[3] == Action(op="TYPE", text="hello")


@pytest.mark.parametrize(
    "payload",
    [
        {"actions": []},
        {"actions": [{"op": "CLICK_AX"}]},
        {"actions": [{"op": "CLICK_AX", "id": 1000}]},
        {"actions": [{"op": "CLICK_AX", "id": 1, "x": 5}]},
        {"actions": [{"op": "NOPE"}]},
        {"actions": [{"op": "WAIT", "ms": 10}]},
        {"actions": [{"op": "TYPE", "text": ""}]},
        {"actions": [{"op": "TYPE", "text": "a" * 161}]},
        {"actions": [{"op": "DONE", "text": "x"}], "extra": 1},
    ],
)
def test_parse_actions_json_invalid(payload):
    with pytest.raises(ProtocolError):
        parse_actions_json(json.dumps(payload))


def test_parse_actions_json_bad_json():
    with pytest.raises(ProtocolError):
        parse_actions_json("not json")
    with pytest.raises(ProtocolError):
        parse_actions_json('{"actions": [}')


def test_json_stream_parser_emits_on_closing_brace():
    parser = JsonActionsStreamParser()
    chunks = [
        '{"act',
        'ions": [',
        '{"op": "CLICK_AX", "id": 7}',
        ', {"op": "TY',
        'PE", "text": "a } b"}',
        ", ",
        '{"op": "DONE", "text": "ok"}',
        "]}",
    ]
    emitted = []
    for chunk in chunks:
        emitted.extend(parser.feed(chunk))
    assert emitted == [
        Action(op="CLICK_AX", id=7),
        Action(op="TYPE", text="a } b"),
        Action(op="DONE", text="ok"),
    ]
    assert parser.count == 3


def test_json_stream_parser_rejects_unknown_op():
    parser = JsonActionsStreamParser()
    with pytest.raises(ProtocolError):
        parser.feed('{"actions": [{"op": "FLY"}]}')


def test_validate_against_ax():
    actions = [Action(op="CLICK_AX", id=7), Action(op="CLICK_XY", x=500, y=500)]
    assert validate_against_ax(actions, {7}, 1280, 800)
    assert not validate_against_ax([Action(op="CLICK_AX", id=8)], {7}, 1280, 800)
    assert not validate_against_ax([Action(op="CLICK_XY", x=1001, y=0)], set(), 1280, 800)
