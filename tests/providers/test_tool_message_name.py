from unittest.mock import patch

from nanobot.providers.openai_compat_provider import OpenAICompatProvider


def _provider() -> OpenAICompatProvider:
    with patch("nanobot.providers.openai_compat_provider.AsyncOpenAI"):
        return OpenAICompatProvider(api_key="test")


def test_tool_message_name_is_dropped_from_the_wire_request() -> None:
    """``name`` on a tool message must not reach the provider.

    google-interactions, OpenAI Responses and anthropic-messages all reject a
    named participant with 400 "cannot preserve named conversation
    participants", which wedges any tool-using run on those lanes.
    ``tool_call_id`` is the correlation key, so the field is redundant.
    """
    messages = [
        {"role": "system", "content": "you are terse"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call_1", "type": "function",
                           "function": {"name": "read_file", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "call_1", "name": "read_file",
         "content": "file contents"},
    ]

    wire = _provider()._sanitize_messages(messages, model="test-model")

    tool = next(row for row in wire if row.get("role") == "tool")
    assert "name" not in tool
    assert tool["tool_call_id"] == "call_1"
    assert tool["content"] == "file contents"


def test_dropping_the_name_does_not_mutate_the_caller_transcript() -> None:
    messages = [
        {"role": "tool", "tool_call_id": "call_1", "name": "read_file",
         "content": "file contents"},
    ]

    _provider()._sanitize_messages(messages, model="test-model")

    assert messages[0]["name"] == "read_file"


def test_non_tool_messages_keep_their_name() -> None:
    messages = [
        {"role": "system", "content": "you are terse", "name": "orchestrator"},
        {"role": "user", "content": "review this", "name": "tom"},
    ]

    wire = _provider()._sanitize_messages(messages, model="test-model")

    assert [row.get("name") for row in wire] == ["orchestrator", "tom"]