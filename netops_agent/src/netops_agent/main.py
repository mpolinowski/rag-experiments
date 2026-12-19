"""Entry points for the netops PoC.

- netops-watch: the watcher loop (capture -> store -> rules -> dispatch).
- netops-evidence-mcp / netops-actions-mcp: the two MCP servers over
  stdio (see pyproject [project.scripts]).

The watcher builds the agent lazily: tools are bridged in-process from
the same FastMCP servers, and the Investigator only constructs the
model when a rule actually fires.
"""

from __future__ import annotations

from netops_agent.config import load_config
from netops_agent.dispatcher import Dispatcher
from netops_agent.store import Store
from netops_agent.watcher import Watcher


def _build_dispatcher():
    """Wire the real agent: bridge both MCP servers, wrap in Investigator."""
    from netops_agent import mcp_actions, mcp_evidence
    from netops_agent.agent import Investigator
    from netops_agent.bridge import build_tools

    tools = build_tools(mcp_evidence.mcp) + build_tools(mcp_actions.mcp)
    investigator = Investigator(tools)
    return Dispatcher(
        store=Store(load_config().db_path),
        agent=investigator,
        timeout_s=load_config().agent_timeout_s,
    )


def watch_main() -> None:
    """Run the watcher loop until interrupted."""
    from netops_agent.capture import DockerLogsSource

    cfg = load_config()
    store = Store(cfg.db_path)
    source = DockerLogsSource(cfg.container, overlap_s=cfg.overlap_s)
    watcher = Watcher(store=store, source=source, dispatcher=_build_dispatcher(), cfg=cfg)
    try:
        watcher.run(stop_check=lambda: False)
    except KeyboardInterrupt:
        print("\n[watcher] interrupted")


if __name__ == "__main__":
    watch_main()