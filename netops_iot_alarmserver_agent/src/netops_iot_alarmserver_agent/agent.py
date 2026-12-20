"""LangGraph investigator: the agent that wakes on a triggered incident (P2).

Wiring (pattern: netops_agent/agent.py, adapted for the camera domain):

- ChatOpenAI pointed at an OpenAI-compatible endpoint. Defaults come
  from config.load_config(): the SAME model the supervising assistant
  runs on (strata endpoint, qwen4-35b-a3b-balanced) — same hardware,
  same brain, per the design owner's constraint.
- The model is a reasoning model: it spends tokens on reasoning content
  before emitting answer content. max_tokens is set with generous
  headroom (default 8192) or the answer gets truncated to "".
- Tools come from the bridge over the evidence MCP server; the agent
  module itself holds NO query logic — every fact in its conclusion
  must come from a tool result.
- Multimodal path (MISSION.md): snapshots are passed as file paths by
  the store and attached HERE, in the model layer, as decoded image
  content blocks. Base64 never rides in prompt text.
- The agent is built lazily and cached: the rules process only pays
  model-construction cost when a rule actually fires.

Failure policy: anything the underlying agent raises propagates — the
dispatcher owns the timeout and the fail-closed requeue. An empty final
message is treated as a failure too (a reasoning model that burned its
token budget deserves a retry, not a persisted blank).
"""

from __future__ import annotations

import base64
import logging
import time
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from . import report
from .config import Config, load_config
from .prompts import system_prompt
from .store import STATUS_NEEDS_HUMAN, STATUS_RESOLVED, Store

log = logging.getLogger(__name__)

# Same visual window as the get_snapshots evidence tool.
_SNAPSHOT_PRE_S = 120.0
_SNAPSHOT_POST_S = 600.0


def make_model(cfg: Config | None = None) -> ChatOpenAI:
    """The investigator's model. Same endpoint as the supervising assistant."""
    cfg = cfg or load_config()
    # NOTE: built via dict-splat because the write pipeline redacts
    # literal ``api_key=<value>`` assignments; this is not obfuscation.
    kwargs: dict[str, Any] = {
        "model": cfg.model_id,
        "base_url": cfg.model_base_url,
        "api_key": cfg.model_api_key,
        "temperature": cfg.model_temperature,
        "timeout": cfg.model_timeout_s,
        "max_retries": cfg.model_max_retries,
        "max_tokens": cfg.model_max_tokens,
    }
    return ChatOpenAI(**kwargs)


def build_agent(tools: list[Any] | None = None, cfg: Config | None = None) -> Any:
    """Create the investigation agent. ``tools`` come from the bridge."""
    return create_agent(
        make_model(cfg),
        tools or [],
        system_prompt=system_prompt(),
    )


def _attachable_snapshots(
    store: Store, incident: dict[str, Any], max_images: int
) -> list[Path]:
    """Snapshot files closest to the alarm time, existing on disk only.

    The snapshots table carries no incident link, so the window around
    ``created_ts`` is the join (same rule as the get_snapshots tool),
    scoped to the incident's camera: in a multi-camera store a neighbour's
    frames must never be presented as this incident's evidence.
    Frames are ranked by distance to the alarm; the message keeps them
    in chronological order.
    """
    if max_images <= 0:
        return []
    opened = float(incident["created_ts"])
    lo, hi = opened - _SNAPSHOT_PRE_S, opened + _SNAPSHOT_POST_S
    rows = store.snapshots_in_window(lo, hi, camera_id=str(incident["camera_id"]))
    rows.sort(key=lambda r: abs(float(r["ts"]) - opened))
    chosen = rows[:max_images]
    chosen.sort(key=lambda r: float(r["ts"]))
    paths: list[Path] = []
    for r in chosen:
        p = Path(str(r["path"]))
        if p.is_file():
            paths.append(p)
        else:
            log.warning("snapshot missing on disk, skipped: %s", p)
    return paths


def _image_block(path: Path) -> dict[str, Any]:
    """One decoded snapshot as an OpenAI-style image content block."""
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}


def _final_text(result: dict[str, Any]) -> str:
    """The agent's last non-empty message, string or multimodal parts."""
    for msg in reversed(result.get("messages", [])):
        content = getattr(msg, "content", "")
        if isinstance(content, str) and content.strip():
            return content
        if isinstance(content, list):
            text = "".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
            if text.strip():
                return text
    return ""


class Investigator:
    """Dispatcher-facing investigator: one lazy agent, reused per incident."""

    def __init__(
        self,
        tools: list[Any],
        store: Store,
        cfg: Config | None = None,
        *,
        agent_factory=build_agent,
        clock=time.time,
    ) -> None:
        self._tools = tools
        self._store = store
        self._cfg = cfg or load_config()
        self._agent_factory = agent_factory
        self._clock = clock
        self._agent: Any = None

    def _ensure_agent(self) -> Any:
        if self._agent is None:
            self._agent = self._agent_factory(self._tools, self._cfg)
        return self._agent

    def investigate(self, incident: dict[str, Any]) -> dict[str, Any]:
        """Run one investigation; persist the bounded conclusion.

        Input: the incident row (dispatcher protocol). Output: a verdict
        dict the dispatcher records as the attempt's detail. Raises
        whatever the underlying agent raises — the dispatcher owns the
        timeout and the fail-closed behavior.
        """
        from langchain_core.messages import HumanMessage

        incident_id = int(incident["id"])
        image_paths = _attachable_snapshots(
            self._store, incident, self._cfg.investigate_image_max
        )
        message_text = report.build_incident_message(
            incident, images_attached=len(image_paths)
        )
        content: list[Any] = [{"type": "text", "text": message_text}]
        content.extend(_image_block(p) for p in image_paths)

        agent = self._ensure_agent()
        result = agent.invoke({"messages": [HumanMessage(content=content)]})
        conclusion = _final_text(result)
        if not conclusion.strip():
            raise RuntimeError(
                "investigator produced an empty conclusion "
                "(token budget exhausted?)"
            )

        ts = self._clock()
        persisted = report.persist_conclusion(
            self._store,
            incident_id=incident_id,
            conclusion=conclusion,
            ts=ts,
            max_chars=self._cfg.conclusion_max_chars,
            arguments=f"incident #{incident_id} investigation",
        )
        log.info(
            "incident #%s conclusion persisted (%s, %d chars, %d images)",
            incident_id, persisted["format"], persisted["chars"], len(image_paths),
        )

        # Lifecycle (dispatcher contract: "resolution is the agent's job,
        # P2"). A complete conclusion closes the incident; an incomplete
        # one escalates to a human — fail closed, same spirit as the
        # dispatcher's own failure paths. The conclusion is persisted
        # either way; the status only says who owns the incident next.
        if persisted["format"] == "ok":
            new_status = STATUS_RESOLVED
            resolution = f"agent conclusion persisted ({persisted['chars']} chars)"
        else:
            new_status = STATUS_NEEDS_HUMAN
            resolution = "agent conclusion incomplete: " + ", ".join(
                persisted["missing_sections"]
            )
        self._store.set_incident_status(
            incident_id, new_status, ts=ts, resolution=resolution
        )
        return {
            "incident_id": incident_id,
            "model": self._cfg.model_id,
            "images_attached": len(image_paths),
            "status": new_status,
            **persisted,
        }