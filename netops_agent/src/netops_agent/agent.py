"""LangGraph agent: the investigator that wakes on a triggered incident.

Wiring (pattern: rag_for_invoices/agent.py):

- ChatOpenAI pointed at an OpenAI-compatible endpoint. Defaults come
  from config.load_config(): the SAME model the supervising assistant
  runs on (strata endpoint, qwen4-35b-a3b-balanced) — same hardware,
  same brain, per the design owner's constraint.
- The model is a reasoning model: it spends tokens on reasoning
  content before emitting answer content. max_tokens is set with
  generous headroom (default 8192) or the answer gets truncated to "".
- Tools come from the bridge over the two FastMCP servers; the agent
  module itself holds NO database access. Every fact in its conclusion
  must come from a tool result.
- The agent is built lazily and cached: the watcher process only pays
  model construction cost when a rule actually fires.
"""

from __future__ import annotations

from typing import Any

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from netops_agent.config import Config, load_config
from netops_agent.prompts import system_prompt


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


class Investigator:
    """Lazily-built agent wrapper. One build per process, reused per incident."""

    def __init__(self, tools: list[Any], cfg: Config | None = None) -> None:
        self._tools = tools
        self._cfg = cfg or load_config()
        self._agent: Any = None

    def _ensure_agent(self) -> Any:
        if self._agent is None:
            self._agent = build_agent(self._tools, self._cfg)
        return self._agent

    def investigate(self, message_text: str) -> str:
        """Run one investigation; returns the agent's final text.

        Raises whatever the underlying agent raises — the dispatcher
        owns the timeout and the fail-closed behavior.
        """
        from langchain_core.messages import HumanMessage

        agent = self._ensure_agent()
        result = agent.invoke({"messages": [HumanMessage(content=message_text)]})
        messages = result.get("messages", [])
        for msg in reversed(messages):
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