"""The Phase 6 write path: camera settings through the gateway's set tool.

``camera.execute_plan`` talks to the device directly over HTTP and needs the
``CAMERA_*`` credentials in the process environment. This module does the
same job through the Peta gateway's private set tool over MCP instead:

- the agent process holds zero camera credentials - the gateway owns them;
- the gateway's tool schema silently drops any argument it does not declare,
  so before ANY write the whole plan is checked against the set tool's
  declared parameters ("transport coverage"). A command whose touched fields
  are not all declared aborts the entire plan with zero writes - loudly,
  never half-applied. The live gateway schema is narrower than the command
  registry (verified 2026-12-16: e.g. coverattr's polygon corners and colour
  are not declared), so the gate deliberately covers the fields a plan
  *touches* plus its key, not every carried-through field - a stricter
  full-params gate would abort writes that work today. Carry-throughs the
  schema cannot declare are filtered at send time and named in the result's
  ``note`` instead of vanishing silently;
- otherwise the phases mirror ``camera.execute_plan`` exactly: re-validate
  the plan (defence in depth), read + build every write up front, send the
  writes, read back and verify. The returned shape is identical, so the
  actor node treats both seams the same way.

A write succeeds only when the camera's own ``response="200"`` status line
comes back in the gateway's reply (``camera.response_status``); a missing
status line counts as failure, same as an explicit refusal. Reads are lenient
- whatever body arrives is parsed - but an empty read body is a failure, not
empty state.
"""

from __future__ import annotations

import time
from typing import Any

from . import commands as C
from .agent import PlanExecutor
from .camera import _build_write, _failure, parse_flat, parse_group, response_status


def _declared_param_names(tool: Any) -> set[str]:
    """The parameter names the gateway's tool schema declares.

    LangChain tools expose ``args`` as the full JSON-schema dict
    (``{"type": "object", "properties": {...}}``); some MCP paths hand back
    the properties mapping directly. Handle both shapes. Anything else means
    "no schema visible", which fails the coverage gate loudly instead of
    guessing.
    """
    args = getattr(tool, "args", None)
    if not isinstance(args, dict):
        return set()
    properties = args.get("properties")
    if isinstance(properties, dict):
        return set(properties)
    return set(args)


def _coverage_gaps(validated: list[dict[str, Any]], declared: set[str]) -> list[str]:
    """One line per command whose touched fields the set tool cannot carry.

    The gate is transport coverage, not command identity: every field a
    change touches - plus its group key field - must be a declared parameter
    of the set tool, or the gateway would silently drop it and the camera
    would receive an incoherent field set.
    """
    gaps: list[str] = []
    for change in validated:
        command = C.COMMANDS_BY_ID[change["command_id"]]
        touched = set(change["params"])
        if command.key_field:
            touched.add(command.key_field)
        missing = sorted(touched - declared)
        if missing:
            gaps.append(f"{command.id}: set tool does not declare {', '.join(missing)}")
    return gaps


def _extract_text(result: Any) -> str:
    """Pull the text payload out of whatever shape a tool call returned.

    ``ainvoke`` yields a plain string on some paths, a list of content
    blocks (``{"type": "text", "text": ...}``) on others, and a
    ``(content, artifact)`` tuple on the MCP direct path. All three occur
    across the langchain-mcp-adapters versions we run against; normalise
    them to one string here so the executor never branches on transport.
    """
    if result is None:
        return ""
    if isinstance(result, str):
        return result
    if isinstance(result, tuple):
        return _extract_text(result[0]) if result else ""
    if isinstance(result, list):
        parts: list[str] = []
        for block in result:
            if isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts)
    return str(result)


async def _read_command_text(tool: Any, cgi: str) -> str:
    """Read one command's body through the gateway read tool.

    Lenient about the body (parse whatever arrives - the mock camera's GET
    bodies carry no response line), but an empty body is a failure, not
    empty state: an unauthenticated or broken relay answers 200 with nothing
    in it, and that must not be fed downstream as "the device has no such
    key".
    """
    text = _extract_text(await tool.ainvoke({"cmd": cgi}))
    if not text.strip():
        raise RuntimeError(f"gateway read '{cgi}' returned an empty body")
    return text


def build_gateway_executor(set_tool: Any, get_tool: Any) -> PlanExecutor:
    """Build the actor's write seam from the gateway's set/get tools.

    Returns a ``PlanExecutor`` (``async (changes) -> result dict``) whose
    result shape matches ``camera.execute_plan``'s exactly, so nothing
    downstream can tell the two seams apart. The returned callable performs
    zero writes when the plan fails validation or transport coverage -
    those failures are whole-plan, pre-write, by construction.
    """
    declared = _declared_param_names(set_tool)

    async def execute(changes: list[dict[str, Any]]) -> dict[str, Any]:
        # Phase 0: re-validate (defence in depth - the actor may hand us the
        # raw plan) and gate transport coverage for the WHOLE plan before a
        # single byte is written.
        try:
            validated = C.validate_changes(changes)
        except ValueError as exc:
            return _failure(f"Plan validation failed: {exc}")

        gaps = _coverage_gaps(validated, declared)
        if gaps:
            return _failure(
                "Plan rejected before any write - the gateway set tool does "
                f"not declare every parameter the plan needs: {'; '.join(gaps)}. "
                "Nothing was written."
            )

        # Phase 1: read + build every write up front, so a bad later change
        # is discovered before ANY write is sent (mirrors execute_plan).
        writes: list[tuple[C.CameraCommand, str | None, dict[str, str], dict[str, str]]] = []
        for change in validated:
            command = C.COMMANDS_BY_ID[change["command_id"]]
            try:
                body = await _read_command_text(get_tool, command.get_cgi)
            except Exception as exc:  # noqa: BLE001 - surface as a clean failure
                return _failure(
                    f"Could not read current state of {command.id}: {exc}. "
                    "Nothing was written."
                )

            if command.scope == "group":
                current = parse_group(body).get(change["key"], {})
                if not current:
                    return _failure(
                        f"{command.id}: no current state found for "
                        f"{command.key_field}={change['key']!r}. Nothing was written."
                    )
            else:
                current = parse_flat(body)

            try:
                write_params = _build_write(command, change["key"], current, change["params"])
            except ValueError as exc:
                return _failure(str(exc))

            writes.append((command, change["key"], write_params, change["params"]))

        # Phase 2: send the writes, stopping on the first failure.
        results: list[dict[str, Any]] = []
        dropped_fields: set[str] = set()
        for command, key, write_params, _overrides in writes:
            label = command.id + (f"/{key}" if key is not None else "")
            # Never send an argument the tool schema does not declare: the
            # gateway drops undeclared args silently (-> response="208"), so
            # filtering here keeps the request honest about the transport.
            # The live gateway schema is narrower than the command registry
            # (verified 2026-12-16), so a full-params abort would break
            # writes that work today; instead the dropped carry-throughs are
            # reported in the result's "note" rather than sent silently.
            dropped_fields.update(set(write_params) - declared)
            params = {k: v for k, v in write_params.items() if k in declared}
            try:
                text = _extract_text(await set_tool.ainvoke(params))
                status = response_status(text)
                if status is None:
                    raise RuntimeError("gateway reply carried no response status line")
                if status != "200":
                    raise RuntimeError(f"camera refused the write (response='{status}')")
            except Exception as exc:  # noqa: BLE001
                results.append({"command": label, "applied": False, "error": str(exc)})
                return {
                    "ok": False,
                    "results": results,
                    "warning": "Stopped on the first failed write; earlier writes may have landed.",
                }
            results.append({"command": label, "applied": True})

        # Phase 3: read back and verify the overwritten fields.
        verification: dict[str, Any] = {}
        for command, key, _write_params, overrides in writes:
            label = command.id + (f"/{key}" if key is not None else "")
            try:
                after_body = await _read_command_text(get_tool, command.get_cgi)
                if command.scope == "group":
                    after = parse_group(after_body).get(key, {})
                else:
                    after = parse_flat(after_body)
                matches = all(after.get(field) == value for field, value in overrides.items())
                verification[label] = {
                    "verified": matches,
                    "expected": overrides,
                    "got": {f: after.get(f) for f in overrides},
                }
            except Exception as exc:  # noqa: BLE001
                verification[label] = {"verified": False, "error": f"unable to read back: {exc}"}

        all_verified = all(item.get("verified") for item in verification.values())
        result: dict[str, Any] = {
            "ok": all_verified,
            "results": results,
            "verification": verification,
        }
        if dropped_fields:
            # No silent partials: carry-throughs the schema cannot declare
            # are named here, so the actor (and the user) see exactly what
            # the camera did NOT receive.
            result["note"] = (
                "The gateway set tool does not declare these carried-through "
                "parameters, so the camera received them filtered out: "
                + ", ".join(sorted(dropped_fields))
                + ". The write was applied with the declared field set."
            )
        if not all_verified:
            result["warning"] = (
                "The camera read back different values than proposed. "
                "Inspect the camera before retrying."
            )
        else:
            result["executed_at"] = time.time()
        return result

    return execute


__all__ = ["build_gateway_executor"]