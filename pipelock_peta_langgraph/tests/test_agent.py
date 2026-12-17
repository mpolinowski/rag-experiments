"""The Phase 5 graph end-to-end, offline: scripted model, mock camera.

These tests prove the HITL contract through the real graph:

* read-only queries answer without pausing;
* a valid proposal pauses on ``interrupt()`` (``ApprovalPending``);
* approve executes against the mock camera, reject never writes;
* the gateway's set tool is never bound to the model;
* malformed, mismatched, or stale approvals are rejected, not executed.

The fake model mirrors the source suite's pattern: ``bind_tools`` returns a
``RunnableLambda`` serving canned ``AIMessage``s, so no Ollama is involved.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool

from peta_langgraph.agent import (
    MAX_PLAN_AGE_SECONDS,
    AgentState,
    ApprovalPending,
    actor_node,
    approval_node,
    arun_query,
    aresume_query,
    build_graph,
    make_propose_change_tool,
    run_query,
    resume_query,
)
from peta_langgraph.camera import DeviceSettings, device_settings_from_env, execute_plan
from peta_langgraph.gateway_write import _extract_text, build_gateway_executor

PLAN_ID_RE = re.compile(r"[0-9a-f]{12}")

VALID_FLAT_PLAN = json.dumps([{"command_id": "odattr", "params": {"enable": "1"}}])
INVALID_PLAN = json.dumps([{"command_id": "no_such_command", "params": {"enable": "1"}}])


class FakeChatModel:
    """Scripted chat model: one canned AIMessage per model invocation.

    ``bind_tools`` records what the model was allowed to see — the tests use
    that to prove the set tool is never bound.
    """

    def __init__(self, responses: list[AIMessage], repeat_last: bool = True):
        self.responses = list(responses)
        self.repeat_last = repeat_last
        self.calls = 0
        self.bound_names: list[str] = []

    def bind_tools(self, tools):
        self.bound_names = [t.name for t in tools]
        return RunnableLambda(self._invoke)

    def _invoke(self, messages):
        if self.repeat_last:
            index = min(self.calls, len(self.responses) - 1)
        else:
            index = self.calls
        self.calls += 1
        # A real model issues a fresh message id per response; add_messages
        # dedupes by id, so serving the same object would overwrite in place.
        return self.responses[index].model_copy(update={"id": f"lc_{uuid.uuid4()}"})


def _tool_call_message(changes_json: str, call_id: str = "call_1") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {"name": "propose_change", "id": call_id, "args": {"changes_json": changes_json}}
        ],
    )


def _text_message(text: str) -> AIMessage:
    return AIMessage(content=text)


def _read_tool(name: str = "instar-cInstar_get_-_10") -> object:
    @tool(name)
    def instar_get(cmd: str, area: str = "") -> str:
        """Read a camera setting."""
        return 'response="200";'

    return instar_get


def _set_tool() -> object:
    @tool("instar-cInstar_set_-_10")
    def instar_set(cmd: str, **kwargs) -> str:
        """Write a camera setting (must never reach the model)."""
        raise AssertionError("the set tool must never be invoked")

    return instar_set


def test_cli_selector_keeps_only_read_tools():
    """The CLI binds the gateway read tool; the set tool never reaches it."""
    from peta_langgraph.cli import _select_read_tools

    kept = _select_read_tools([_read_tool(), _set_tool()])

    assert [t.name for t in kept] == ["instar-cInstar_get_-_10"]


@pytest.fixture
def camera_agent_env(camera_env):
    """Device settings resolved from the camera_env fixture."""
    return device_settings_from_env()


# ---------------------------------------------------------------------------
# Read-only path
# ---------------------------------------------------------------------------


def test_read_query_answers_without_interrupting():
    fake = FakeChatModel([_text_message("Brightness is 50.")])
    graph = build_graph(model=fake, settings=DeviceSettings())

    result = run_query(graph, "what is the motion sensitivity?")

    assert result["messages"][-1].content == "Brightness is 50."
    assert fake.calls == 1


def test_model_never_sees_the_set_tool():
    fake = FakeChatModel([_text_message("ok")])
    graph = build_graph(
        model=fake,
        settings=DeviceSettings(),
        gateway_read_tool=_read_tool(),
    )

    run_query(graph, "hello")

    assert fake.bound_names == ["instar-cInstar_get_-_10", "propose_change"]


# ---------------------------------------------------------------------------
# Proposal -> interrupt -> decision
# ---------------------------------------------------------------------------


def test_valid_proposal_raises_approval_pending_with_normalized_plan():
    # Two scripted replies: the tool call, then the model's answer that the
    # graph delivers once the interrupt is raised (repeat_last keeps serving it).
    fake = FakeChatModel(
        [_tool_call_message(VALID_FLAT_PLAN), _text_message("awaiting your approval")]
    )
    graph = build_graph(model=fake, settings=DeviceSettings())

    with pytest.raises(ApprovalPending) as exc_info:
        run_query(graph, "turn on motion detection")

    payload = exc_info.value.plan
    assert payload["type"] == "device_configuration_approval"
    assert PLAN_ID_RE.fullmatch(payload["plan_id"])
    assert payload["expires_in_seconds"] == MAX_PLAN_AGE_SECONDS
    assert payload["changes"] == [
        {"command_id": "odattr", "key": None, "params": {"enable": "1"}}
    ]


def test_approve_executes_the_plan_against_the_camera(camera_agent_env, mock_camera):
    fake = FakeChatModel([_tool_call_message(VALID_FLAT_PLAN), _text_message("written")])
    device = camera_agent_env
    mock_camera.seed("odattr", enable="0")

    async def executor(changes):
        return execute_plan(device, changes)

    graph = build_graph(model=fake, settings=device, executor=executor)

    with pytest.raises(ApprovalPending) as exc_info:
        run_query(graph, "turn on motion detection")
    # Only the seeded state exists; the paused graph wrote nothing itself.
    assert mock_camera.store == {"odattr": {"enable": "0"}}

    result = resume_query(
        graph,
        {"decision": "approve", "plan_id": exc_info.value.plan["plan_id"]},
    )

    assert mock_camera.store.get("odattr", {}).get("enable") == "1"
    assert result["messages"][-1].content == "written"


def test_async_helpers_drive_the_same_flow_on_one_loop(camera_agent_env, mock_camera):
    """The CLI's pattern: one persistent loop, async helpers, approve writes."""
    fake = FakeChatModel([_tool_call_message(VALID_FLAT_PLAN), _text_message("written")])
    device = camera_agent_env
    mock_camera.seed("odattr", enable="0")

    async def executor(changes):
        return execute_plan(device, changes)

    graph = build_graph(model=fake, settings=device, executor=executor)

    async def scenario():
        with pytest.raises(ApprovalPending) as exc_info:
            await arun_query(graph, "turn on motion detection")
        assert mock_camera.store == {"odattr": {"enable": "0"}}
        return await aresume_query(
            graph, {"decision": "approve", "plan_id": exc_info.value.plan["plan_id"]}
        )

    result = asyncio.run(scenario())

    assert mock_camera.store.get("odattr", {}).get("enable") == "1"
    assert result["messages"][-1].content == "written"


def test_reject_writes_nothing(camera_agent_env, mock_camera):
    fake = FakeChatModel(
        [_tool_call_message(VALID_FLAT_PLAN), _text_message("nothing was written")]
    )
    device = camera_agent_env

    async def executor(changes):
        return execute_plan(device, changes)

    graph = build_graph(model=fake, settings=device, executor=executor)

    with pytest.raises(ApprovalPending) as exc_info:
        run_query(graph, "turn on motion detection")

    resume_query(graph, {"decision": "reject", "plan_id": exc_info.value.plan["plan_id"]})

    assert mock_camera.store == {}


def test_approve_with_mismatched_plan_id_writes_nothing(camera_agent_env, mock_camera):
    fake = FakeChatModel([_tool_call_message(VALID_FLAT_PLAN), _text_message("nope")])
    device = camera_agent_env

    async def executor(changes):
        return execute_plan(device, changes)

    graph = build_graph(model=fake, settings=device, executor=executor)

    with pytest.raises(ApprovalPending):
        run_query(graph, "turn on motion detection")

    resume_query(graph, {"decision": "approve", "plan_id": "000000000000"})

    assert mock_camera.store == {}


def test_plain_input_on_paused_thread_does_not_orphan_the_interrupt():
    """A stray query on a paused thread must not lose the pending approval."""
    fake = FakeChatModel([_tool_call_message(VALID_FLAT_PLAN), _text_message("written")])
    graph = build_graph(model=fake, settings=DeviceSettings())

    with pytest.raises(ApprovalPending):
        run_query(graph, "turn on motion detection")

    # A new plain question re-runs the graph but the interrupt stays pending…
    with pytest.raises(ApprovalPending):
        run_query(graph, "actually, forget it")

    # …and the thread is still resumable.
    # (No executor wired, so approval fails loudly instead of writing.)
    resume_query(graph, {"decision": "approve", "plan_id": "irrelevant"})


# ---------------------------------------------------------------------------
# Malformed and stale plans
# ---------------------------------------------------------------------------


def test_invalid_proposal_returns_error_string_and_completes():
    fake = FakeChatModel(
        [_tool_call_message(INVALID_PLAN), _text_message("I can't do that")]
    )
    graph = build_graph(model=fake, settings=DeviceSettings())

    result = run_query(graph, "change something impossible")

    # The model saw the validation failure as a tool result, then answered.
    assert result["messages"][-1].content == "I can't do that"
    assert fake.calls == 2


def test_malformed_propose_change_json_returns_error_string():
    fake = FakeChatModel([_tool_call_message("not json at all"), _text_message("sorry")])
    graph = build_graph(model=fake, settings=DeviceSettings())

    result = run_query(graph, "try again")

    assert fake.calls == 2  # tool error surfaced, model answered, no interrupt


def test_expired_plan_never_interrupts():
    state: AgentState = {
        "messages": [],
        "pending_plan": {
            "plan_id": "abcdef012345",
            "changes": [{"command_id": "odattr", "key": None, "params": {"enable": "1"}}],
            "created_at": time.time() - (MAX_PLAN_AGE_SECONDS + 10),
        },
        "approval_status": "pending",
    }

    result = asyncio.run(approval_node(state))

    assert result["approval_status"] == ""
    assert "No valid pending plan" in result["messages"][0].content


# ---------------------------------------------------------------------------
# The propose_change tool in isolation
# ---------------------------------------------------------------------------


class TestProposeChangeTool:
    def test_valid_plan_returns_approval_pending_envelope(self):
        propose = make_propose_change_tool()

        envelope = json.loads(propose.invoke({"changes_json": VALID_FLAT_PLAN}))

        assert envelope["ok"] is True
        assert envelope["status"] == "awaiting_user_approval"
        assert PLAN_ID_RE.fullmatch(envelope["plan"]["plan_id"])
        assert envelope["plan"]["changes"][0]["command_id"] == "odattr"

    def test_malformed_json_returns_error_string(self):
        propose = make_propose_change_tool()

        result = propose.invoke({"changes_json": "{broken"})

        assert "not valid JSON" in result

    def test_unknown_command_returns_error_string(self):
        propose = make_propose_change_tool()

        result = propose.invoke({"changes_json": INVALID_PLAN})

        assert "not allowed" in result


# ---------------------------------------------------------------------------
# Phase 6: the gateway write path (gateway_write.build_gateway_executor)
# ---------------------------------------------------------------------------

# The gateway's real set-tool parameter surface, as registered by
# register_camera_server.py. The fake pins this contract: if the gateway's
# declared surface changes, these tests must fail loudly - the executor's
# coverage gate trusts the schema, so a silent surface change would mean
# fields silently dropped at the gateway.
DECLARED_SET_PARAMS = (
    "cmd",
    "area",
    "enable",
    "rect",
    "s",
    "x",
    "y",
    "w",
    "h",
    "polyX",
    "polyY",
    "name",
)


class FakeGatewaySetTool:
    """In-process stand-in for the gateway's private set tool.

    Declares the gateway's real parameter surface and routes every call
    through MockCamera's pure ``handle_params`` - so the response-line
    contract, refusals, and state application behave exactly as the device's.
    ``reply``/``raises`` override the routing to simulate transport glitches.
    """

    def __init__(self, camera, declared=DECLARED_SET_PARAMS, reply=None, raises=None):
        self.args = {
            "type": "object",
            "properties": {name: {"type": "string"} for name in declared},
        }
        self.calls: list[dict[str, str]] = []
        self._camera = camera
        self._reply = reply
        self._raises = raises

    async def ainvoke(self, params):
        self.calls.append(dict(params))
        if self._raises is not None:
            raise self._raises
        if self._reply is not None:
            return self._reply(params) if callable(self._reply) else self._reply
        return self._camera.handle_params(params)


class FakeGatewayGetTool:
    """In-process stand-in for the gateway's read tool.

    The executor only ever calls it with ``{"cmd": "get<command>"}``, exactly
    as the CLI does over MCP; the body is MockCamera's rendering of its store.
    """

    def __init__(self, camera):
        self.calls: list[str] = []
        self._camera = camera

    async def ainvoke(self, args):
        self.calls.append(args.get("cmd", ""))
        return self._camera.handle_params(args)


def test_gateway_executor_writes_and_verifies_a_flat_change(mock_camera):
    mock_camera.seed("odattr", enable="0")
    set_tool = FakeGatewaySetTool(mock_camera)
    get_tool = FakeGatewayGetTool(mock_camera)
    executor = build_gateway_executor(set_tool, get_tool)

    result = asyncio.run(executor([{"command_id": "odattr", "params": {"enable": "1"}}]))

    assert result["ok"] is True
    assert isinstance(result["executed_at"], float)
    assert result["verification"]["odattr"]["verified"] is True
    # The write carried only declared parameters - never anything the
    # gateway's schema would silently drop.
    assert set_tool.calls == [{"cmd": "setodattr", "enable": "1"}]
    assert mock_camera.store["odattr"]["enable"] == "1"


def test_gateway_executor_writes_a_group_change_with_its_key(mock_camera):
    mock_camera.seed("mdattr", key="3", enable="0", s="50")
    set_tool = FakeGatewaySetTool(mock_camera)
    get_tool = FakeGatewayGetTool(mock_camera)
    executor = build_gateway_executor(set_tool, get_tool)

    plan = [{"command_id": "mdattr", "key": 3, "params": {"enable": "1"}}]
    result = asyncio.run(executor(plan))

    assert result["ok"] is True
    # The group key rides along as a declared parameter, and the untouched
    # registered field (s) is carried through from the read.
    assert set_tool.calls == [
        {"cmd": "setmdattr", "area": "3", "enable": "1", "s": "50"}
    ]
    assert mock_camera.store_groups["mdattr"]["3"]["enable"] == "1"
    assert mock_camera.store_groups["mdattr"]["3"]["s"] == "50"


def test_gateway_executor_aborts_whole_plan_before_any_write(mock_camera):
    """coverattr's colour field is not in the gateway's set surface: the
    gate must reject the ENTIRE plan - including the odattr change bundled
    with it - with zero reads and zero writes."""
    mock_camera.seed("odattr", enable="0")
    set_tool = FakeGatewaySetTool(mock_camera)
    get_tool = FakeGatewayGetTool(mock_camera)
    executor = build_gateway_executor(set_tool, get_tool)

    plan = [
        {"command_id": "odattr", "params": {"enable": "1"}},
        {"command_id": "coverattr", "key": 1, "params": {"enable": "1", "color": "112233"}},
    ]
    result = asyncio.run(executor(plan))

    assert result["ok"] is False
    assert "coverattr" in result["error"]
    assert "color" in result["error"]
    assert "Nothing was written" in result["error"]
    # The gate runs before the first read, let alone the first write.
    assert set_tool.calls == []
    assert get_tool.calls == []
    assert mock_camera.store == {"odattr": {"enable": "0"}}


def test_gateway_executor_fails_loudly_when_tool_schema_is_not_visible(mock_camera):
    """A set tool whose args schema is not a dict exposes no declared
    parameters; the coverage gate must reject rather than guess."""
    mock_camera.seed("odattr", enable="0")
    set_tool = FakeGatewaySetTool(mock_camera)
    set_tool.args = None
    get_tool = FakeGatewayGetTool(mock_camera)
    executor = build_gateway_executor(set_tool, get_tool)

    result = asyncio.run(executor([{"command_id": "odattr", "params": {"enable": "1"}}]))

    assert result["ok"] is False
    assert "does not declare" in result["error"]
    assert set_tool.calls == []


def test_gateway_executor_reports_camera_refusal_as_failure(mock_camera):
    mock_camera.seed("odattr", enable="0")
    mock_camera.refuse_ids.add("odattr")
    set_tool = FakeGatewaySetTool(mock_camera)
    get_tool = FakeGatewayGetTool(mock_camera)
    executor = build_gateway_executor(set_tool, get_tool)

    result = asyncio.run(executor([{"command_id": "odattr", "params": {"enable": "1"}}]))

    assert result["ok"] is False
    assert result["results"] == [
        {"command": "odattr", "applied": False, "error": "camera refused the write (response='301')"}
    ]
    assert "warning" in result
    # The refusal left the device state untouched.
    assert mock_camera.store["odattr"]["enable"] == "0"


def test_gateway_executor_fails_when_reply_lacks_status_line(mock_camera):
    """A missing status line counts as failure, not success: a broken relay
    that answers with prose must not look like a written setting."""
    mock_camera.seed("odattr", enable="0")
    set_tool = FakeGatewaySetTool(mock_camera, reply="gateway relayed something, but no status")
    get_tool = FakeGatewayGetTool(mock_camera)
    executor = build_gateway_executor(set_tool, get_tool)

    result = asyncio.run(executor([{"command_id": "odattr", "params": {"enable": "1"}}]))

    assert result["ok"] is False
    assert "no response status line" in result["results"][0]["error"]


def test_gateway_executor_fails_on_empty_read_body(mock_camera):
    """Nothing seeded -> the read tool renders an empty body. That is a
    failure, not 'the device has no such setting'."""
    set_tool = FakeGatewaySetTool(mock_camera)
    get_tool = FakeGatewayGetTool(mock_camera)
    executor = build_gateway_executor(set_tool, get_tool)

    result = asyncio.run(executor([{"command_id": "odattr", "params": {"enable": "1"}}]))

    assert result["ok"] is False
    assert "empty body" in result["error"]
    assert set_tool.calls == []


def test_gateway_executor_fails_verification_when_state_diverges(mock_camera):
    """The camera answers 200 but the value does not stick: verification
    must catch it instead of reporting success."""
    mock_camera.seed("odattr", enable="0")
    # A reply that claims success but never touches the camera's state.
    set_tool = FakeGatewaySetTool(mock_camera, reply='response="200";\n')
    get_tool = FakeGatewayGetTool(mock_camera)
    executor = build_gateway_executor(set_tool, get_tool)

    result = asyncio.run(executor([{"command_id": "odattr", "params": {"enable": "1"}}]))

    assert result["ok"] is False
    assert result["verification"]["odattr"]["verified"] is False
    assert result["verification"]["odattr"]["got"] == {"enable": "0"}
    assert "warning" in result


def test_gateway_executor_surfaces_tool_exception_as_failure_result(mock_camera):
    """A transport blow-up becomes a failed result dict, not a crash: the
    actor node must be able to report it like any other failure."""
    mock_camera.seed("odattr", enable="0")
    set_tool = FakeGatewaySetTool(mock_camera, raises=RuntimeError("gateway transport exploded"))
    get_tool = FakeGatewayGetTool(mock_camera)
    executor = build_gateway_executor(set_tool, get_tool)

    result = asyncio.run(executor([{"command_id": "odattr", "params": {"enable": "1"}}]))

    assert result["ok"] is False
    assert "gateway transport exploded" in result["results"][0]["error"]
    assert "warning" in result


def test_cli_selector_refuses_ambiguous_read_tools():
    """Consistency with _select_set_tool: several read tools is an ambiguity
    the CLI must refuse, not silently bind whichever came first."""
    from peta_langgraph.cli import _select_read_tools

    with pytest.raises(RuntimeError, match="exactly one gateway read tool"):
        _select_read_tools(
            [
                _read_tool(),
                _read_tool("instar-cInstar_get_-_11"),
                _set_tool(),
            ]
        )


def test_two_proposals_in_one_turn_drop_the_second_loudly(mock_camera, camera_env):
    """A model emitting two proposals in one response used to overwrite the
    first plan silently; the later proposal must be refused with an error
    while the pending plan stays intact."""
    first = _tool_call_message(VALID_FLAT_PLAN, call_id="call_a")
    second = _tool_call_message(
        json.dumps([{"command_id": "pirattr", "params": {"enable": "1"}}]),
        call_id="call_b",
    )
    both = AIMessage(content="", tool_calls=[*first.tool_calls, *second.tool_calls])
    fake_model = FakeChatModel([both, _text_message("written")])

    async def executor(changes):
        return execute_plan(device_settings_from_env(), changes)

    async def drive():
        graph = build_graph(
            model=fake_model, settings=DeviceSettings(), executor=executor
        )
        config = {"configurable": {"thread_id": "turn-1"}}
        with pytest.raises(ApprovalPending) as excinfo:
            await arun_query(graph, "enable detection", "turn-1")
        state = await graph.aget_state(config)
        return excinfo.value, state

    pending, state = asyncio.run(drive())

    # The FIRST plan is the one awaiting approval; the second got an error.
    assert pending.plan["changes"][0]["command_id"] == "odattr"
    tool_contents = [
        m.content for m in state.values["messages"] if isinstance(m, ToolMessage)
    ]
    assert len(tool_contents) == 2
    assert "awaiting_user_approval" in tool_contents[0]
    assert "already awaiting" in tool_contents[1]


def test_actor_node_refuses_without_a_matching_approved_plan():
    """``approved_plan_id`` was written but never read; the actor must verify
    it matches the pending plan before touching the device - even if a routing
    mistake lands it there without a valid approval."""
    executed = []

    async def executor(changes):
        executed.append(changes)
        return {"ok": True, "results": [], "verification": {}}

    state = {
        "messages": [],
        "pending_plan": {
            "plan_id": "plan-a",
            "changes": [{"command_id": "odattr", "params": {"enable": "1"}}],
        },
        "approved_plan_id": "plan-other",
    }

    result = asyncio.run(actor_node(state, executor=executor))

    assert executed == []
    assert result["approval_status"] == "rejected"
    assert "refused" in result["messages"][0].content


def test_resume_surfaces_a_fresh_proposal_as_approval_pending(mock_camera, camera_env):
    """After executing an approved plan the model may immediately propose
    another change; aresume_query must raise ApprovalPending instead of
    returning a silently paused state (back-to-back approvals)."""
    plan_a = VALID_FLAT_PLAN
    plan_b = json.dumps([{"command_id": "pirattr", "params": {"enable": "1"}}])
    # execute_plan reads before writing, and the mock renders an empty store
    # as an empty body (a failure) — seed both targets' initial state.
    mock_camera.seed("odattr", enable="0")
    mock_camera.seed("pirattr", enable="0")
    # tools always routes back to the agent, so the model gets a turn between
    # capturing a plan and the interrupt firing: script text turns accordingly.
    fake_model = FakeChatModel(
        [
            _tool_call_message(plan_a, call_id="call_a"),
            _text_message("standing by for approval"),
            _tool_call_message(plan_b, call_id="call_b"),
            _text_message("executing"),
            _text_message("done"),
        ]
    )

    async def executor(changes):
        return execute_plan(device_settings_from_env(), changes)

    async def drive_first_round():
        graph = build_graph(
            model=fake_model, settings=DeviceSettings(), executor=executor
        )
        with pytest.raises(ApprovalPending) as first:
            await arun_query(graph, "enable detection", "back-to-back")
        with pytest.raises(ApprovalPending) as second:
            await aresume_query(
                graph,
                {"decision": "approve", "plan_id": first.value.plan["plan_id"]},
                "back-to-back",
            )
        return graph, first.value, second.value

    graph, first, second = asyncio.run(drive_first_round())

    # The resume re-interrupted on the model's NEW proposal, not on the old one.
    assert first.plan["changes"][0]["command_id"] == "odattr"
    assert second.plan["changes"][0]["command_id"] == "pirattr"

    result = asyncio.run(
        aresume_query(
            graph,
            {"decision": "approve", "plan_id": second.plan["plan_id"]},
            "back-to-back",
        )
    )
    assert result["messages"][-1].content == "done"
    # Both plans actually landed on the mock camera.
    assert mock_camera.store["odattr"]["enable"] == "1"
    assert mock_camera.store["pirattr"]["enable"] == "1"


def test_gateway_executor_reports_dropped_carry_through_fields(mock_camera):
    """The live gateway schema is narrower than the command registry, so
    carry-throughs it cannot declare are filtered at send time and named in
    the result's note instead of vanishing silently."""
    mock_camera.seed("coverattr", key="1", enable="1", color="112233")
    set_tool = FakeGatewaySetTool(mock_camera)
    get_tool = FakeGatewayGetTool(mock_camera)
    executor = build_gateway_executor(set_tool, get_tool)

    result = asyncio.run(
        executor([{"command_id": "coverattr", "key": 1, "params": {"enable": "0"}}])
    )

    assert result["ok"] is True
    # Only declared params were sent; the undeclared carry-through was dropped.
    assert set_tool.calls == [{"cmd": "setcoverattr", "area": "1", "enable": "0"}]
    assert "note" in result
    assert "color" in result["note"]


def test_gateway_executor_phase1_failures_carry_no_partial_warning(mock_camera):
    """Same rule as the direct camera path: a Phase 1 abort sent zero bytes,
    so it must not emit the 'some writes may have landed' warning."""
    set_tool = FakeGatewaySetTool(mock_camera)
    get_tool = FakeGatewayGetTool(mock_camera)
    executor = build_gateway_executor(set_tool, get_tool)

    # mdattr area 8 is valid but has no current state: a Phase 1 failure.
    result = asyncio.run(
        executor([{"command_id": "mdattr", "key": 8, "params": {"enable": "1"}}])
    )

    assert result["ok"] is False
    assert "Nothing was written" in result["error"]
    assert "warning" not in result
    assert set_tool.calls == []


def test_extract_text_normalises_every_reply_shape():
    """langchain-mcp-adapters hands back str, content blocks, or a
    (content, artifact) tuple depending on version; the executor accepts
    all three without branching on transport."""
    assert _extract_text("body") == "body"
    assert (
        _extract_text([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}])
        == "a\nb"
    )
    assert _extract_text(("body", {"artifact": True})) == "body"
    assert _extract_text(None) == ""