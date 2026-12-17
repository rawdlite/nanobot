"""Per-subagent profiles: scoping helpers, child-run integration, tool and config surface."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from agent.session_helpers import make_agent_loop, stop_loop
from nanobot.agent.loop import _subagent_profile_for_turn
from nanobot.agent.subagent import (
    SUBAGENT_PROFILE_META,
    SubagentControlError,
    profile_disabled_mcp_tools,
    profile_disabled_tools,
    profile_skill_exclude,
    resolve_profile,
)
from nanobot.agent.tools.base import Tool
from nanobot.agent.tools.context import RequestContext, request_context
from nanobot.agent.tools.mcp import MCPToolWrapper
from nanobot.agent.tools.mcp_metadata import MCPServerInfo
from nanobot.agent.tools.registry import ToolRegistry
from nanobot.agent.tools.subagent import SubagentTool
from nanobot.bus.events import InboundMessage
from nanobot.bus.queue import MessageBus
from nanobot.config.live_settings import SettingsStore
from nanobot.config.loader import load_config
from nanobot.config.schema import AgentDefaults, Config, ModelPresetConfig, SubagentProfile
from nanobot.providers.base import LLMProvider, LLMResponse, ToolCallRequest

_ACTIVE_STATES = {"queued", "running"}


class _FakeTool(Tool):
    def __init__(self, name: str) -> None:
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return f"fake {self._name}"

    @property
    def parameters(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}}

    async def execute(self, **kwargs: Any) -> str:
        return "ok"


class _ScriptedProvider(LLMProvider):
    """Minimal scripted provider capturing calls."""

    def __init__(self, handler: Any) -> None:
        super().__init__(api_key=None, api_base=None, provider_name="test")
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    def get_default_model(self) -> str:
        return "test-model"

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        reasoning_effort: str | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> LLMResponse:
        call = {
            "messages": messages,
            "tools": tools,
            "model": model,
            "temperature": temperature,
        }
        self.calls.append(call)
        result = self._handler(call)
        if asyncio.iscoroutine(result):
            return await result
        return result


def _mcp_wrapper(server: str, tool: str, session: Any = None, *, remote_name: str | None = None) -> MCPToolWrapper:
    tool_def = SimpleNamespace(
        name=tool,
        description=f"{server} {tool}",
        inputSchema={"type": "object", "properties": {}},
    )
    return MCPToolWrapper(
        session if session is not None else SimpleNamespace(),
        server,
        tool_def,
        # MCP servers report their own name, which need not match the config key.
        server_info=MCPServerInfo(remote_name or f"{server}-remote"),
    )


def _mcp_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(_mcp_wrapper("home-assistant", "get_state"))
    registry.register(_mcp_wrapper("kiwi", "search"))
    return registry


def _is_child_call(call: dict[str, Any], task: str) -> bool:
    for message in call["messages"]:
        content = message.get("content")
        if not isinstance(content, str):
            continue
        if "[Subagent" in content:
            return False
        if message.get("role") == "user" and task in content:
            return True
    return False


def _child_calls(provider: _ScriptedProvider, task: str) -> list[dict[str, Any]]:
    return [call for call in provider.calls if _is_child_call(call, task)]


def _definition_names(tools: list[dict[str, Any]] | None) -> set[str]:
    return {schema["function"]["name"] for schema in (tools or [])}


def _system_text(call: dict[str, Any]) -> str:
    return "\n".join(
        message["content"] for message in call["messages"]
        if message.get("role") == "system" and isinstance(message.get("content"), str)
    )


async def _wait_settled(loop: Any, parent_key: str, *, timeout: float = 10.0) -> list[dict[str, Any]]:
    for _ in range(int(timeout / 0.05)):
        tasks = await loop.subagents.alist_for_parent(parent_key)
        if tasks and all(task["state"] not in _ACTIVE_STATES for task in tasks):
            return tasks
        await asyncio.sleep(0.05)
    raise AssertionError(f"subagent tasks did not settle within {timeout}s")


# --- scoping helpers -----------------------------------------------------------


def test_resolve_profile_without_name_returns_none() -> None:
    assert resolve_profile({"assistant": SubagentProfile()}, None) is None


def test_unknown_profile_error_lists_configured_profiles() -> None:
    with pytest.raises(SubagentControlError) as excinfo:
        resolve_profile({"assistant": SubagentProfile(), "coder": SubagentProfile()}, "missing")
    message = str(excinfo.value)
    assert "unknown subagent profile 'missing'" in message
    assert "assistant" in message and "coder" in message


def test_profile_without_allowlist_keeps_all_builtin_tools() -> None:
    registry = ToolRegistry()
    for name in ("read_file", "write_file", "web_search"):
        registry.register(_FakeTool(name))
    assert profile_disabled_tools(registry, SubagentProfile()) == frozenset()


def test_profile_tool_allowlist_matches_names_and_wildcards() -> None:
    registry = ToolRegistry()
    for name in ("read_file", "web_search", "web_fetch", "exec"):
        registry.register(_FakeTool(name))
    profile = SubagentProfile(tools=["read_file", "web_*"])
    assert profile_disabled_tools(registry, profile) == frozenset({"exec"})


def test_profile_mcp_matching_uses_config_key_not_remote_server_name() -> None:
    # Both entries report the same remote name, so only the config key can tell them apart.
    registry = ToolRegistry()
    registry.register(_mcp_wrapper("kiwi-hopfen", "search", remote_name="kiwi"))
    registry.register(_mcp_wrapper("kiwi-team", "search", remote_name="kiwi"))
    profile = SubagentProfile(mcp_servers=["kiwi-hopfen"])
    disabled = profile_disabled_mcp_tools(registry, "assistant", profile)
    assert {name.partition("_")[2] for name in disabled} == {"kiwi-team_search"}


def test_profile_mcp_servers_accept_wildcards() -> None:
    registry = _mcp_registry()
    profile = SubagentProfile(mcp_servers=["home-*"])
    disabled = profile_disabled_mcp_tools(registry, "assistant", profile)
    assert disabled == frozenset(name for name in registry.tool_names if "kiwi" in name)


def test_profile_without_mcp_servers_hides_all_mcp_tools() -> None:
    registry = _mcp_registry()
    disabled = profile_disabled_mcp_tools(registry, "coder", SubagentProfile())
    assert disabled == frozenset(registry.tool_names)


def test_profile_skill_exclude_filters_by_allowlist() -> None:
    skills = SimpleNamespace(
        list_skills=lambda filter_unavailable=True, **kw: [{"name": name} for name in ("alpha", "beta", "gamma")],
    )
    assert profile_skill_exclude(skills, "assistant", SubagentProfile(skills=["alpha*"])) == frozenset({"beta", "gamma"})
    # An empty allowlist hides nothing.
    assert profile_skill_exclude(skills, "assistant", SubagentProfile()) == frozenset()


def test_runtime_profile_lookup_tolerates_removed_profile() -> None:
    defaults = AgentDefaults(subagent_profiles={"assistant": SubagentProfile()})
    settings = SettingsStore.from_defaults(defaults).current
    msg = InboundMessage(
        channel="system", sender_id="subagent_spawn", chat_id="subagent:x",
        content="work", metadata={SUBAGENT_PROFILE_META: "gone"},
    )
    name, spec = _subagent_profile_for_turn(settings, msg)
    assert name == "gone" and spec is None


# --- child-run integration -----------------------------------------------------


@pytest.mark.asyncio
async def test_child_run_scopes_tools_to_profile(tmp_path: Path) -> None:
    child_done = asyncio.Event()

    def handle(call: dict[str, Any]) -> LLMResponse:
        if _is_child_call(call, "Collect facts"):
            child_done.set()
            return LLMResponse(content="done")
        return LLMResponse(content="ok")

    provider = _ScriptedProvider(handle)
    loop = make_agent_loop(
        workspace=tmp_path, bus=MessageBus(), provider=provider,
        subagent_profiles={"coder": SubagentProfile(tools=["read_file", "write_file"])},
    )
    parent_key = "websocket:parent-1"
    parent = await loop.sessions.state.get_header(parent_key)
    await loop.sessions.state.update_metadata(parent_key, {"webui": True})

    worker = asyncio.create_task(loop.run())
    try:
        await loop.subagents.create(
            "Collect facts", parent_key=parent_key,
            parent_generation=parent.generation, profile="coder",
        )
        await asyncio.wait_for(child_done.wait(), timeout=10.0)
        child = _child_calls(provider, "Collect facts")[0]
        assert _definition_names(child["tools"]) == {"read_file", "write_file"}
    finally:
        await stop_loop(loop, worker, timeout=10.0)


@pytest.mark.asyncio
async def test_unprofiled_child_keeps_default_tool_scope(tmp_path: Path) -> None:
    child_done = asyncio.Event()

    def handle(call: dict[str, Any]) -> LLMResponse:
        if _is_child_call(call, "Collect facts"):
            child_done.set()
            return LLMResponse(content="done")
        return LLMResponse(content="ok")

    provider = _ScriptedProvider(handle)
    loop = make_agent_loop(workspace=tmp_path, bus=MessageBus(), provider=provider)
    expected = set(loop.tools.tool_names)
    parent_key = "websocket:parent-1"
    parent = await loop.sessions.state.get_header(parent_key)
    await loop.sessions.state.update_metadata(parent_key, {"webui": True})

    worker = asyncio.create_task(loop.run())
    try:
        await loop.subagents.create(
            "Collect facts", parent_key=parent_key, parent_generation=parent.generation,
        )
        await asyncio.wait_for(child_done.wait(), timeout=10.0)
        child = _child_calls(provider, "Collect facts")[0]
        assert _definition_names(child["tools"]) == expected
    finally:
        await stop_loop(loop, worker, timeout=10.0)


@pytest.mark.asyncio
async def test_profile_mcp_scoping_reaches_child_run(tmp_path: Path) -> None:
    child_done = asyncio.Event()

    def handle(call: dict[str, Any]) -> LLMResponse:
        if _is_child_call(call, "Collect facts"):
            child_done.set()
            return LLMResponse(content="done")
        return LLMResponse(content="ok")

    provider = _ScriptedProvider(handle)
    loop = make_agent_loop(
        workspace=tmp_path, bus=MessageBus(), provider=provider, tool_registry=_mcp_registry(),
        subagent_profiles={"assistant": SubagentProfile(mcp_servers=["home-assistant"])},
    )
    parent_key = "websocket:parent-1"
    parent = await loop.sessions.state.get_header(parent_key)
    await loop.sessions.state.update_metadata(parent_key, {"webui": True})

    worker = asyncio.create_task(loop.run())
    try:
        await loop.subagents.create(
            "Collect facts", parent_key=parent_key,
            parent_generation=parent.generation, profile="assistant",
        )
        await asyncio.wait_for(child_done.wait(), timeout=10.0)
        child = _child_calls(provider, "Collect facts")[0]
        names = _definition_names(child["tools"])
        # Deferred MCP stays behind the discovery bridge; only the named server is reachable.
        assert {"tool_search", "call_tool"} <= names
        assert not any(name.startswith("mcp_") for name in names)
        system = _system_text(child)
        assert "home-assistant-remote" in system
        assert "kiwi-remote" not in system
    finally:
        await stop_loop(loop, worker, timeout=10.0)


@pytest.mark.asyncio
async def test_profile_without_mcp_servers_gives_child_no_discovery(tmp_path: Path) -> None:
    child_done = asyncio.Event()

    def handle(call: dict[str, Any]) -> LLMResponse:
        if _is_child_call(call, "Collect facts"):
            child_done.set()
            return LLMResponse(content="done")
        return LLMResponse(content="ok")

    provider = _ScriptedProvider(handle)
    loop = make_agent_loop(
        workspace=tmp_path, bus=MessageBus(), provider=provider, tool_registry=_mcp_registry(),
        subagent_profiles={"coder": SubagentProfile()},
    )
    default_tools = set(loop.tools.tool_names) - {name for name in loop.tools.tool_names if name.startswith("mcp_")}
    parent_key = "websocket:parent-1"
    parent = await loop.sessions.state.get_header(parent_key)
    await loop.sessions.state.update_metadata(parent_key, {"webui": True})

    worker = asyncio.create_task(loop.run())
    try:
        await loop.subagents.create(
            "Collect facts", parent_key=parent_key,
            parent_generation=parent.generation, profile="coder",
        )
        await asyncio.wait_for(child_done.wait(), timeout=10.0)
        child = _child_calls(provider, "Collect facts")[0]
        names = _definition_names(child["tools"])
        assert names == default_tools
        assert "tool_search" not in names and "call_tool" not in names
    finally:
        await stop_loop(loop, worker, timeout=10.0)


@pytest.mark.asyncio
async def test_profile_max_iterations_caps_child_run(tmp_path: Path) -> None:
    registry = ToolRegistry()
    registry.register(_FakeTool("noop"))
    child_calls = 0

    def handle(call: dict[str, Any]) -> LLMResponse:
        nonlocal child_calls
        if not _is_child_call(call, "Collect facts"):
            return LLMResponse(content="ok")
        child_calls += 1
        if child_calls <= 2:
            return LLMResponse(
                content=None,
                tool_calls=[ToolCallRequest(id=f"call_{child_calls}", name="noop", arguments={})],
            )
        return LLMResponse(content="budget exhausted")

    provider = _ScriptedProvider(handle)
    loop = make_agent_loop(
        workspace=tmp_path, bus=MessageBus(), provider=provider, tool_registry=registry,
        subagent_profiles={"coder": SubagentProfile(max_iterations=2)},
    )
    parent_key = "websocket:parent-1"
    parent = await loop.sessions.state.get_header(parent_key)
    await loop.sessions.state.update_metadata(parent_key, {"webui": True})

    worker = asyncio.create_task(loop.run())
    try:
        await loop.subagents.create(
            "Collect facts", parent_key=parent_key,
            parent_generation=parent.generation, profile="coder",
        )
        tasks = await _wait_settled(loop, parent_key)
        assert tasks[0]["state"] == "incomplete"
        assert tasks[0]["stop_reason"] == "max_iterations"
        assert child_calls >= 2
    finally:
        await stop_loop(loop, worker, timeout=10.0)


def _skill_dir(root: Path, name: str, description: str) -> None:
    skill = root / "skills" / name / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text(f"---\ndescription: {description}\n---\nBody", encoding="utf-8")


@pytest.mark.asyncio
async def test_profile_system_suffix_and_skill_allowlist_reach_child_prompt(tmp_path: Path) -> None:
    _skill_dir(tmp_path, "alpha-skill", "alpha work")
    _skill_dir(tmp_path, "beta-skill", "beta work")
    child_done = asyncio.Event()

    def handle(call: dict[str, Any]) -> LLMResponse:
        if _is_child_call(call, "Collect facts"):
            child_done.set()
            return LLMResponse(content="done")
        return LLMResponse(content="ok")

    provider = _ScriptedProvider(handle)
    loop = make_agent_loop(
        workspace=tmp_path, bus=MessageBus(), provider=provider,
        subagent_profiles={"assistant": SubagentProfile(skills=["alpha-*"], system_suffix="Use the house tools.")},
    )
    parent_key = "websocket:parent-1"
    parent = await loop.sessions.state.get_header(parent_key)
    await loop.sessions.state.update_metadata(parent_key, {"webui": True})

    worker = asyncio.create_task(loop.run())
    try:
        await loop.subagents.create(
            "Collect facts", parent_key=parent_key,
            parent_generation=parent.generation, profile="assistant",
        )
        await asyncio.wait_for(child_done.wait(), timeout=10.0)
        child = _child_calls(provider, "Collect facts")[0]
        system = _system_text(child)
        assert "Use the house tools." in system
        assert "alpha-skill" in system
        assert "beta-skill" not in system
    finally:
        await stop_loop(loop, worker, timeout=10.0)


# --- service surface -----------------------------------------------------------


@pytest.mark.asyncio
async def test_unknown_profile_is_rejected_without_starting_a_task(tmp_path: Path) -> None:
    provider = _ScriptedProvider(lambda call: LLMResponse(content="ok"))
    loop = make_agent_loop(
        workspace=tmp_path, bus=MessageBus(), provider=provider,
        subagent_profiles={"assistant": SubagentProfile()},
    )
    parent_key = "websocket:parent-1"
    await loop.sessions.state.get_header(parent_key)

    with pytest.raises(SubagentControlError) as excinfo:
        await loop.subagents.create("do work", parent_key=parent_key, profile="missing")
    message = str(excinfo.value)
    assert "unknown subagent profile 'missing'" in message
    assert "assistant" in message
    assert await loop.subagents.alist_for_parent(parent_key) == []


@pytest.mark.asyncio
async def test_profile_record_and_model_preset_precedence(tmp_path: Path) -> None:
    provider = _ScriptedProvider(lambda call: LLMResponse(content="ok"))
    loop = make_agent_loop(
        workspace=tmp_path, bus=MessageBus(), provider=provider,
        model_presets={"fast": ModelPresetConfig(model="fast-model"), "slow": ModelPresetConfig(model="slow-model")},
        subagent_profiles={"coder": SubagentProfile(model_preset="fast")},
    )
    parent_key = "websocket:parent-1"
    parent = await loop.sessions.state.get_header(parent_key)
    await loop.sessions.state.update_metadata(parent_key, {"webui": True})

    worker = asyncio.create_task(loop.run())
    try:
        await loop.subagents.create(
            "Profile task", parent_key=parent_key, parent_generation=parent.generation, profile="coder",
        )
        await loop.subagents.create(
            "Explicit preset task", parent_key=parent_key, parent_generation=parent.generation,
            profile="coder", model_preset="slow",
        )
        await loop.subagents.create(
            "Plain task", parent_key=parent_key, parent_generation=parent.generation,
        )
        tasks = {task["title"]: task for task in await _wait_settled(loop, parent_key)}

        assert tasks["Profile task"]["profile"] == "coder"
        assert tasks["Profile task"]["model_preset"] == "fast"
        # An explicit model_preset beats the profile's preset.
        assert tasks["Explicit preset task"]["model_preset"] == "slow"
        assert tasks["Plain task"]["profile"] is None
        assert tasks["Plain task"]["model_preset"] is None
    finally:
        await stop_loop(loop, worker, timeout=10.0)


# --- tool surface --------------------------------------------------------------


def test_subagent_tool_description_lists_configured_profiles() -> None:
    service = SimpleNamespace(profile_catalog=lambda: {"assistant": SubagentProfile(description="Home Assistant work")})
    description = SubagentTool(service).description  # type: ignore[arg-type]
    assert "'assistant'" in description
    assert "Home Assistant work" in description


def test_subagent_tool_description_has_no_profile_section_by_default() -> None:
    service = SimpleNamespace(profile_catalog=lambda: {})
    description = SubagentTool(service).description  # type: ignore[arg-type]
    assert "Configured profiles" not in description


@pytest.mark.asyncio
async def test_subagent_tool_forwards_profile() -> None:
    service = SimpleNamespace(create=AsyncMock(return_value="Subagent started (id: task-1)."))
    tool = SubagentTool(service)  # type: ignore[arg-type]
    with request_context(RequestContext(channel="websocket", chat_id="c1", session_key="websocket:c1")):
        result = await tool.execute(action="create", task="do work", profile="coder")
    assert "Subagent started" in result
    assert service.create.await_args.kwargs["profile"] == "coder"


# --- config surface ------------------------------------------------------------


def test_config_parses_camel_case_subagent_profiles() -> None:
    config = Config.model_validate({
        "agents": {
            "defaults": {
                "subagentProfiles": {
                    "assistant": {
                        "description": "Home Assistant work",
                        "tools": ["read_file"],
                        "skills": ["kiwi-*"],
                        "mcpServers": ["home-assistant"],
                        "modelPreset": "fast",
                        "maxIterations": 12,
                        "systemSuffix": "Be brief.",
                    },
                },
            },
        },
    })

    profile = config.agents.defaults.subagent_profiles["assistant"]
    assert profile.description == "Home Assistant work"
    assert profile.tools == ["read_file"]
    assert profile.skills == ["kiwi-*"]
    assert profile.mcp_servers == ["home-assistant"]
    assert profile.model_preset == "fast"
    assert profile.max_iterations == 12
    assert profile.system_suffix == "Be brief."


def test_config_round_trips_subagent_profiles(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text(
        '{"agents": {"defaults": {"subagentProfiles": {"coder": {"tools": ["exec"]}}}}}',
        encoding="utf-8",
    )

    config = load_config(path)

    assert config.agents.defaults.subagent_profiles["coder"].tools == ["exec"]
    assert "subagentProfiles" in config.model_dump(by_alias=True)["agents"]["defaults"]
