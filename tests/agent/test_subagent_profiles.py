import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from mcp import types as mcp_types

from nanobot.agent.memory import Consolidator
from nanobot.agent.runner import AgentRunResult
from nanobot.agent.subagent import SubagentManager, _ProfileSpec
from nanobot.agent.tools.context import (
    RequestContext,
    bind_request_context,
    reset_request_context,
)
from nanobot.agent.tools.mcp import MCPToolWrapper
from nanobot.agent.tools.mcp_metadata import MCPServerInfo
from nanobot.agent.tools.registry import ToolRegistry
from nanobot.agent.tools.subagent import SubagentTool
from nanobot.bus.queue import MessageBus
from nanobot.config.loader import load_config
from nanobot.config.schema import Config, SubagentProfile
from nanobot.providers.base import GenerationSettings, LLMProvider
from nanobot.utils.llm_runtime import LLMRuntime


def _runtime(provider: LLMProvider) -> LLMRuntime:
    provider.generation = GenerationSettings()
    return LLMRuntime.capture(provider, "test", context_window_tokens=128_000)


def _manager(
    tmp_path: Path,
    *,
    profiles: dict[str, SubagentProfile] | None = None,
    mcp_registry: ToolRegistry | None = None,
    profile_runtime_resolver=None,
) -> SubagentManager:
    return SubagentManager(
        workspace=tmp_path,
        bus=MessageBus(),
        max_tool_result_chars=16_000,
        consolidator=MagicMock(spec=Consolidator),
        profiles=profiles,
        mcp_registry=mcp_registry,
        profile_runtime_resolver=profile_runtime_resolver,
    )


def _text_content(text: str) -> mcp_types.TextContent:
    return mcp_types.TextContent(type="text", text=text)


def _mcp_wrapper(server: str, tool: str, session=None, *, remote_name: str | None = None) -> MCPToolWrapper:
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


def _spec(tmp_path: Path, **fields) -> _ProfileSpec:
    manager = _manager(tmp_path, profiles={"profile": SubagentProfile(**fields)})
    return manager._resolve_profile("profile")


def test_profile_without_allowlist_keeps_default_subagent_tools(tmp_path):
    manager = _manager(tmp_path, profiles={"coder": SubagentProfile()})

    plain = manager._build_tools()
    filtered = manager._build_tools(profile=_spec(tmp_path))

    assert set(plain.tool_names) == set(filtered.tool_names)


def test_profile_allowlist_keeps_named_tools_and_wildcards(tmp_path):
    manager = _manager(tmp_path, profiles={"coder": SubagentProfile()})

    tools = manager._build_tools(profile=_spec(tmp_path, tools=["read_file", "web_*"]))

    assert set(tools.tool_names) == {"read_file", "web_fetch", "web_search"}


def test_profile_exposes_only_named_mcp_servers(tmp_path):
    manager = _manager(
        tmp_path,
        profiles={"assistant": SubagentProfile()},
        mcp_registry=_mcp_registry(),
    )

    tools = manager._build_tools(profile=_spec(tmp_path, mcp_servers=["home-assistant"]))

    assert "tool_search" in tools.tool_names
    assert "call_tool" in tools.tool_names
    directory = {info.name for info in tools.server_directory()}
    assert directory == {"home-assistant-remote"}


def test_profile_mcp_matching_uses_config_key_not_remote_server_name(tmp_path):
    # Both entries report the same remote name, so only the config key can tell them apart.
    registry = ToolRegistry()
    registry.register(_mcp_wrapper("kiwi-hopfen", "search", remote_name="kiwi"))
    registry.register(_mcp_wrapper("kiwi-team", "search", remote_name="kiwi"))
    manager = _manager(
        tmp_path,
        profiles={"assistant": SubagentProfile()},
        mcp_registry=registry,
    )

    attached = ToolRegistry()
    manager._attach_mcp_tools(attached, _spec(tmp_path, mcp_servers=["kiwi-hopfen"]))

    assert set(attached.tool_names) == {"mcp_kiwi-hopfen_search"}


def test_profile_mcp_servers_accept_wildcards(tmp_path):
    manager = _manager(
        tmp_path,
        profiles={"assistant": SubagentProfile()},
        mcp_registry=_mcp_registry(),
    )

    tools = manager._build_tools(profile=_spec(tmp_path, mcp_servers=["*"], tools=["read_file"]))

    directory = {info.name for info in tools.server_directory()}
    assert directory == {"home-assistant-remote", "kiwi-remote"}
    assert "read_file" in tools.tool_names


def test_profile_without_mcp_servers_exposes_no_mcp_tools(tmp_path):
    manager = _manager(
        tmp_path,
        profiles={"coder": SubagentProfile()},
        mcp_registry=_mcp_registry(),
    )

    tools = manager._build_tools(profile=_spec(tmp_path, tools=["read_file"]))

    assert "tool_search" not in tools.tool_names
    assert set(tools.tool_names) == {"read_file"}


def test_default_profile_build_has_no_mcp_access(tmp_path):
    manager = _manager(tmp_path, mcp_registry=_mcp_registry())

    assert "tool_search" not in manager._build_tools().tool_names


@pytest.mark.asyncio
async def test_profile_mcp_tool_executes_through_discovery(tmp_path):
    session = SimpleNamespace(
        call_tool=AsyncMock(return_value=SimpleNamespace(content=[_text_content("21.5")])),
    )
    registry = ToolRegistry()
    registry.register(_mcp_wrapper("home-assistant", "get_state", session))
    manager = _manager(
        tmp_path,
        profiles={"assistant": SubagentProfile(mcp_servers=["home-assistant"])},
        mcp_registry=registry,
    )

    tools = manager._build_tools(profile=manager._resolve_profile("assistant"))
    found = json.loads(await tools.execute("tool_search", {"query": "get_state"}))
    name = found["tools"][0]["name"]

    assert await tools.execute("call_tool", {"name": name, "arguments": {}}) == "21.5"
    session.call_tool.assert_awaited_once_with("get_state", arguments={})


@pytest.mark.asyncio
async def test_unknown_profile_is_reported_without_starting_a_task(tmp_path):
    provider = MagicMock(spec=LLMProvider)
    provider.get_default_model.return_value = "test"
    manager = _manager(tmp_path, profiles={"assistant": SubagentProfile()})

    result = await manager.spawn(
        "do work",
        runtime=_runtime(provider),
        profile="missing",
    )

    assert "unknown subagent profile 'missing'" in str(result)
    assert "assistant" in str(result)
    assert manager._tasks == {}


@pytest.mark.asyncio
async def test_profile_applies_iterations_prompt_and_model_preset(tmp_path):
    provider = MagicMock(spec=LLMProvider)
    provider.get_default_model.return_value = "test"
    parent_runtime = _runtime(provider)
    preset_runtime = parent_runtime.with_generation_overrides(temperature=0.7)
    resolver = MagicMock(return_value=preset_runtime)
    manager = _manager(
        tmp_path,
        profiles={
            "assistant": SubagentProfile(
                system_suffix="Use the house tools.",
                model_preset="fast",
                max_iterations=7,
            ),
        },
        profile_runtime_resolver=resolver,
    )
    manager.runner.run = AsyncMock(
        return_value=AgentRunResult(final_content="ok", messages=[], stop_reason="completed"),
    )
    manager._announce_result = AsyncMock()

    await manager.spawn(
        "check the cellar",
        runtime=parent_runtime,
        profile="assistant",
    )
    await asyncio.gather(*manager._running_tasks.values(), return_exceptions=True)

    resolver.assert_called_once_with("fast")
    spec = manager.runner.run.call_args.args[0]
    assert spec.max_iterations == 7
    assert spec.runtime is preset_runtime
    system_prompt = spec.initial_messages[0]["content"]
    assert system_prompt.endswith("Use the house tools.")


@pytest.mark.asyncio
async def test_profile_without_preset_keeps_parent_runtime(tmp_path):
    provider = MagicMock(spec=LLMProvider)
    provider.get_default_model.return_value = "test"
    parent_runtime = _runtime(provider)
    manager = _manager(tmp_path, profiles={"coder": SubagentProfile()})
    manager.runner.run = AsyncMock(
        return_value=AgentRunResult(final_content="ok", messages=[], stop_reason="completed"),
    )
    manager._announce_result = AsyncMock()

    await manager.spawn("write code", runtime=parent_runtime, profile="coder")
    await asyncio.gather(*manager._running_tasks.values(), return_exceptions=True)

    spec = manager.runner.run.call_args.args[0]
    assert spec.runtime is parent_runtime
    assert spec.max_iterations == manager.settings_store.current.max_tool_iterations


@pytest.mark.asyncio
async def test_profile_status_is_observable(tmp_path):
    provider = MagicMock(spec=LLMProvider)
    provider.get_default_model.return_value = "test"
    manager = _manager(tmp_path, profiles={"coder": SubagentProfile()})
    manager.runner.run = AsyncMock(
        return_value=AgentRunResult(final_content="ok", messages=[], stop_reason="completed"),
    )
    manager._announce_result = AsyncMock()

    await manager.spawn("write code", runtime=_runtime(provider), profile="coder")
    await asyncio.gather(*manager._running_tasks.values(), return_exceptions=True)

    status = next(iter(manager._terminal_statuses.values()))
    assert status.as_dict()["profile"] == "coder"


def test_subagent_tool_description_lists_profiles(tmp_path):
    manager = _manager(
        tmp_path,
        profiles={
            "assistant": SubagentProfile(description="Home Assistant work"),
            "coder": SubagentProfile(),
        },
    )

    assert manager.profile_catalog() == (("assistant", "Home Assistant work"), ("coder", ""))
    description = SubagentTool(manager).description
    assert "assistant (Home Assistant work)" in description
    assert "; coder." in description


def test_subagent_tool_description_has_no_profile_section_by_default(tmp_path):
    description = SubagentTool(_manager(tmp_path)).description

    assert "Profiles for create" not in description


@pytest.mark.asyncio
async def test_subagent_tool_forwards_profile(tmp_path):
    provider = MagicMock(spec=LLMProvider)
    manager = _manager(tmp_path, profiles={"coder": SubagentProfile()})
    manager.spawn = AsyncMock(return_value="started")
    manager.run_inline = AsyncMock(return_value="started")
    token = bind_request_context(RequestContext(
        channel="websocket",
        chat_id="direct",
        session_key="websocket:direct",
        runtime=_runtime(provider),
        persist_session=True,
        log_content=True,
    ))
    try:
        await SubagentTool(manager).execute(action="create", task="write code", profile="coder")
    finally:
        reset_request_context(token)

    method = manager.run_inline if manager.run_inline.await_count else manager.spawn
    assert method.await_args.kwargs["profile"] == "coder"


def test_config_parses_camel_case_subagent_profiles():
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


def test_config_round_trips_subagent_profiles(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(
        '{"agents": {"defaults": {"subagentProfiles": {"coder": {"tools": ["exec"]}}}}}',
        encoding="utf-8",
    )

    config = load_config(path)

    assert config.agents.defaults.subagent_profiles["coder"].tools == ["exec"]
    assert "subagentProfiles" in config.model_dump(by_alias=True)["agents"]["defaults"]


def _skill_dir(root: Path, name: str, description: str) -> None:
    skill = root / "skills" / name / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text(f"---\ndescription: {description}\n---\nBody", encoding="utf-8")


def test_profile_skills_allowlist_filters_the_prompt(tmp_path):
    _skill_dir(tmp_path, "alpha-skill", "alpha work")
    _skill_dir(tmp_path, "beta-skill", "beta work")
    manager = _manager(tmp_path, profiles={"assistant": SubagentProfile()})

    plain = manager._build_subagent_prompt()
    scoped = manager._build_subagent_prompt(profile=_spec(tmp_path, skills=["alpha-*"]))

    assert "alpha-skill" in plain and "beta-skill" in plain
    assert "alpha-skill" in scoped
    assert "beta-skill" not in scoped
    # Built-in skills are filtered by the same allowlist.
    assert "skill-creator" not in scoped


def test_profile_without_skills_keeps_every_skill(tmp_path):
    _skill_dir(tmp_path, "alpha-skill", "alpha work")
    manager = _manager(tmp_path, profiles={"coder": SubagentProfile()})

    assert (
        manager._build_subagent_prompt(profile=_spec(tmp_path))
        == manager._build_subagent_prompt()
    )


def test_profile_with_unmatched_skills_allowlist_lists_no_workspace_skill(tmp_path):
    _skill_dir(tmp_path, "alpha-skill", "alpha work")
    manager = _manager(tmp_path, profiles={"coder": SubagentProfile()})

    prompt = manager._build_subagent_prompt(profile=_spec(tmp_path, skills=["missing-*"]))

    assert "alpha-skill" not in prompt


@pytest.mark.asyncio
async def test_profile_skills_apply_to_running_tasks(tmp_path):
    _skill_dir(tmp_path, "alpha-skill", "alpha work")
    _skill_dir(tmp_path, "beta-skill", "beta work")
    provider = MagicMock(spec=LLMProvider)
    provider.get_default_model.return_value = "test"
    manager = _manager(tmp_path, profiles={"assistant": SubagentProfile(skills=["alpha-*"])})
    manager.runner.run = AsyncMock(
        return_value=AgentRunResult(final_content="ok", messages=[], stop_reason="completed"),
    )
    manager._announce_result = AsyncMock()

    await manager.spawn("check", runtime=_runtime(provider), profile="assistant")
    await asyncio.gather(*manager._running_tasks.values(), return_exceptions=True)

    prompt = manager.runner.run.call_args.args[0].initial_messages[0]["content"]
    assert "alpha-skill" in prompt
    assert "beta-skill" not in prompt
