"""MCP wire-latency benchmark: Pipelock boundary vs direct gateway.

Measures per-request MCP latency on two paths to the same Peta gateway:

  A) http://localhost:8889/mcp — through the Pipelock security boundary
  B) http://localhost:3002/mcp — direct to the gateway (no boundary)

The benchmark is LLM-free: pure MCP wire traffic, no inference, so nothing
here competes with model workloads. Run it alone — no other load — for clean
numbers.

Cases run clean-first and blocked-last on purpose: DLP blocks score the
session's adaptive threat level, so blocked traffic first could escalate the
measurement session into airlock quarantine and poison the clean cases.
Within each case the two paths are interleaved sample-by-sample to cancel
out drift (network, camera state, scheduler).

  1. tools/list               — session discovery
  2. benign tools/call        — real camera read-only tool, unpadded
  3. benign + ~1 KiB padding  — undeclared low-entropy arg (gateway drops it,
                                 boundary scans it)
  4. benign + ~16 KiB padding — same, larger
  5. blocked tools/call       — synthetic AWS key (the AWS docs example, not
                                 a real credential) in an undeclared arg. The
                                 boundary's DLP rejects it (-32001 dlp_match)
                                 without forwarding; the direct path forwards
                                 it and the gateway's schema drops the arg.

Timing is perf_counter around the client round-trip on one persistent MCP
session per endpoint (initialize happens before measurement). The pipelock
delta includes listener auth, streamable-HTTP framing and scan time — total
wiring overhead, not pure scan time.

Each case runs on a fresh session pair and is retried on a new pair if the
session dies mid-case (up to 3 attempts). That happens in the wild: when an
upstream reply arrives in a shape the boundary's response scanner cannot
parse, Pipelock fails closed and withholds it, which tears down the client
session's task group — observed both while a co-tenant container polled the
camera at ~30 ms cadence and on the first camera call after the gateway's
sleep/wake race garbles the reply. A dead session cannot be salvaged, so
the case restarts on new endpoints; partial samples from the dead attempt
are discarded, not mixed into clean ones. Cases that die on every attempt
are recorded in meta.failures and the run continues.

Camera cases prewarm both paths with one unmeasured call (retried with a
settle pause) before measuring, so the wake race burns off outside the
measurement window instead of killing the session mid-case.

Before measuring, the script makes one read-only owner-token admin call to
prime peta-core's lazy camera wake-up (that priming is lost on gateway
restart; without it tools/call fails with -32602 "Owner token not
available").

Usage:
    uv run python benchmarks/mcp_latency.py [--samples 30] [--no-plot]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import statistics
import sys
import time
import urllib.request
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable

from dotenv import load_dotenv
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from mcp.shared.exceptions import McpError

REPO_ROOT = Path(__file__).resolve().parents[1]

PIPELOCK_DEFAULT_URL = "http://localhost:8889/mcp"
DIRECT_DEFAULT_URL = "http://localhost:3002/mcp"

# The AWS documentation example key: universally recognised as synthetic and
# a textbook DLP pattern match. Never a real credential.
SYNTHETIC_AWS_KEY = "AKIAIOSFODNN7EXAMPLE"

# Low-entropy filler: exercises frame-size scaling without tripping the
# entropy detector or any DLP rule, so padding cases stay "benign".
PADDING_PHRASE = "lorem ipsum dolor sit amet consectetur adipiscing elit "

READ_HINTS = ("get", "list", "read", "status", "describe", "info", "query",
              "fetch", "state", "snapshot", "view", "show")
WRITE_HINTS = ("set", "write", "update", "delete", "remove", "create",
               "execute", "plan", "apply", "reboot", "restart", "move",
               "ptz", "preset", "record", "upload", "capture", "enable",
               "disable", "reset", "clear", "add", "put", "post")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def percentile(sorted_values: list[float], p: float) -> float:
    """Nearest-rank percentile on an already-sorted list."""
    if not sorted_values:
        return float("nan")
    idx = max(0, min(len(sorted_values) - 1,
                     round(p / 100 * len(sorted_values)) - 1))
    return sorted_values[idx]


def summarize(samples_ms: list[float]) -> dict[str, Any]:
    ordered = sorted(samples_ms)
    return {
        "n": len(ordered),
        "p50": round(percentile(ordered, 50), 3),
        "p95": round(percentile(ordered, 95), 3),
        "p99": round(percentile(ordered, 99), 3),
        "mean": round(statistics.fmean(ordered), 3),
        "min": round(ordered[0], 3),
        "max": round(ordered[-1], 3),
    }


def listener_headers() -> dict[str, str]:
    """Mirror config.py's dual-header shape exactly.

    Proxy-Authorization carries the listener credential — Pipelock consumes
    it at the boundary and never forwards it. Authorization carries the Peta
    gateway token — Pipelock passes it through to the upstream. Putting the
    listener token in Authorization instead sends the gateway a credential it
    doesn't know (401), which Pipelock then fails closed on.
    """
    headers: dict[str, str] = {}
    token = os.environ.get("PIPELOCK_MCP_TOKEN", "").strip()
    if not token:
        token_file = REPO_ROOT / "pipelock" / "mcp-listener.token"
        if token_file.exists():
            token = token_file.read_text().strip()
    if token:
        headers["Proxy-Authorization"] = f"Bearer {token}"
    gateway_token = os.environ.get("peta_api_token", "").strip()
    if gateway_token:
        headers["Authorization"] = f"Bearer {gateway_token}"
    return headers


def prime_gateway(verbose: bool = False) -> None:
    """Best-effort owner priming for peta-core's lazy server wake-up.

    The camera server row sleeps between sessions; waking it requires the
    gateway to hold a recent owner credential. peta-core loses that state on
    restart and tool calls then fail with -32602 "Owner token not available"
    regardless of which MCP token is presented. One read-only admin list
    call with the owner token — the same first step register_camera_server.py
    takes — re-primes it. Skipped silently when no owner token is configured;
    a priming failure only warns, since the gateway may already be primed.

    Called before every case attempt (not just the first): the wake state is
    gateway-global and can go stale between cases, and the call itself is
    unmeasured, so re-priming is cheap insurance against -32602.
    """
    token = os.environ.get("peta_owner_token", "").strip()
    if not token:
        return
    admin_url = os.environ.get("PETA_ADMIN_URL", "http://localhost:3002/admin")
    request = urllib.request.Request(
        admin_url,
        data=json.dumps({"action": 2011, "data": {}}).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {token}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            if verbose:
                print(f"gateway primed via owner token (HTTP {response.status})",
                      file=sys.stderr)
    except Exception as exc:  # noqa: BLE001 - priming is best-effort
        print(f"owner priming failed ({exc!r}); continuing — tool calls may "
              "fail with -32602 if the gateway needs priming", file=sys.stderr)


@asynccontextmanager
async def open_session(url: str, headers: dict[str, str] | None):
    async with streamablehttp_client(url, headers=headers) as (read, write, _sid):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session


async def timed(session: ClientSession,
                request: Callable[[], Awaitable[Any]]) -> tuple[float, str]:
    """One measured round-trip: (latency_ms, outcome)."""
    start = time.perf_counter()
    try:
        result = await request()
    except McpError as exc:
        latency = (time.perf_counter() - start) * 1000
        message = (exc.error.message if exc.error else "").lower()
        data = exc.error.data if exc.error else None
        reason = str(data.get("block_reason", "")) if isinstance(data, dict) else ""
        haystack = f"{message} {reason}".lower()
        if "dlp" in haystack:
            return latency, "blocked:dlp"
        if "airlock" in haystack or "quarantine" in haystack:
            return latency, "blocked:airlock"
        if exc.error and exc.error.code == -32001:
            return latency, f"blocked:{reason or 'unspecified'}"
        code = exc.error.code if exc.error else "?"
        return latency, f"mcp_error:{code}"
    except (KeyboardInterrupt, SystemExit, asyncio.CancelledError):
        # A cancellation is a teardown signal, not a sample: swallowing it
        # leaves the task in a cancelled state where every later await
        # re-raises instantly, poisoning all downstream measurements.
        raise
    except BaseException as exc:
        # Transport blips (dropped streams, closed channels) must not kill a
        # measurement run — record the sample as an error and move on.
        latency = (time.perf_counter() - start) * 1000
        return latency, f"transport_error:{type(exc).__name__}"
    latency = (time.perf_counter() - start) * 1000
    if getattr(result, "isError", False):
        return latency, "tool_error"
    return latency, "ok"


def dummy_args(schema: dict[str, Any] | None) -> dict[str, Any]:
    """Best-effort arguments for probing a read tool.

    Enum-valued params take their first value; numeric/boolean params get
    neutral defaults; string params are derived from the schema description
    (the camera read tool documents its valid commands there, e.g. "one of
    getmdattr, getnetattr, getvideoattr"). Optional free-text params are
    omitted rather than guessed. Only ever called on tools already filtered
    read-only.
    """
    if not schema or not isinstance(schema.get("properties"), dict):
        return {}
    required = set(schema.get("required") or [])
    args: dict[str, Any] = {}
    for name, spec in schema["properties"].items():
        if not isinstance(spec, dict):
            continue
        enum = spec.get("enum")
        if isinstance(enum, list) and enum:
            args[name] = enum[0]
        elif spec.get("type") in ("integer", "number"):
            args[name] = 1
        elif spec.get("type") == "boolean":
            args[name] = False
        else:
            match = re.search(r"\bget[a-z]+attr\b", spec.get("description", ""))
            if match:
                args[name] = match.group(0)
            elif name in required:
                args[name] = "mdattr"
    return args


def padded(base_args: dict[str, Any], target_bytes: int) -> dict[str, Any]:
    repeats = max(1, target_bytes // len(PADDING_PHRASE))
    # Undeclared arg: the gateway schema drops it; the boundary still scans it.
    return {**base_args, "bench_padding": PADDING_PHRASE * repeats}


def blocked_args(base_args: dict[str, Any]) -> dict[str, Any]:
    return {**base_args, "synthetic_aws_key": SYNTHETIC_AWS_KEY}


# ---------------------------------------------------------------------------
# discovery
# ---------------------------------------------------------------------------


async def discover_benign_tool(
    session: ClientSession, override: str | None
) -> tuple[str, dict[str, Any]]:
    """Find a safe read-only tool and working probe arguments, or abort.

    Only probes tools whose names don't look like writes. This is a real
    camera — the benchmark must not mutate device state.
    """
    tools = (await session.list_tools()).tools
    names = [t.name for t in tools]
    print(f"gateway tools: {names}", file=sys.stderr)

    def looks_write_only(name: str) -> bool:
        lowered = name.lower()
        return any(hint in lowered for hint in WRITE_HINTS)

    if override:
        if override not in names:
            raise SystemExit(f"--tool {override!r} not in gateway tools: {names}")
        if looks_write_only(override):
            raise SystemExit(f"refusing to benchmark write-looking tool {override!r}")
        candidates = [t for t in tools if t.name == override]
    else:
        candidates = [t for t in tools if not looks_write_only(t.name)]
        candidates.sort(key=lambda t: (
            0 if any(h in t.name.lower() for h in READ_HINTS) else 1,
            len(t.name),
        ))

    for tool in candidates:
        args = dummy_args(tool.inputSchema)
        try:
            result = await session.call_tool(tool.name, args,
                                             read_timeout_seconds=timedelta(seconds=30))
        except McpError as exc:
            print(f"  probe {tool.name} -> mcp error: {exc.error}", file=sys.stderr)
            continue
        if not getattr(result, "isError", False):
            print(f"  probe {tool.name} -> ok (args={args})", file=sys.stderr)
            return tool.name, args
        print(f"  probe {tool.name} -> tool_error (args={args})", file=sys.stderr)
    raise SystemExit(
        "no read-only gateway tool answered successfully; inspect the tools "
        "listed above and retry with --tool <name>"
    )


# ---------------------------------------------------------------------------
# measurement
# ---------------------------------------------------------------------------


def assemble_case(key: str, title: str,
                  timings: dict[str, list[float]],
                  outcomes: dict[str, list[str]]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "key": key,
        "title": title,
        "pipelock": summarize(timings["pipelock"]),
        "direct": summarize(timings["direct"]),
        "outcomes": {ep: {v: o.count(v) for v in set(o)}
                     for ep, o in outcomes.items()},
        "samples": timings,
        "per_sample_outcomes": outcomes,
    }
    result["overhead_p50_ms"] = round(
        result["pipelock"]["p50"] - result["direct"]["p50"], 3
    )
    print(
        f"  {key:<13} pipelock p50={result['pipelock']['p50']:8.2f}ms "
        f"p95={result['pipelock']['p95']:8.2f}ms | "
        f"direct p50={result['direct']['p50']:8.2f}ms "
        f"p95={result['direct']['p95']:8.2f}ms | "
        f"delta p50={result['overhead_p50_ms']:+8.2f}ms",
        file=sys.stderr,
    )
    return result


async def measure_case(
    key: str,
    title: str,
    pipelock_session: ClientSession,
    direct_session: ClientSession,
    build: Callable[[ClientSession], Awaitable[Any]],
    samples: int,
    warmup: int,
) -> dict[str, Any]:
    """Interleaved A/B measurement: one request shape, both endpoints."""
    started = time.perf_counter()
    endpoints = (("pipelock", pipelock_session), ("direct", direct_session))
    for _ in range(warmup):
        for _, sess in endpoints:
            await timed(sess, lambda s=sess: build(s))
    timings: dict[str, list[float]] = {"pipelock": [], "direct": []}
    outcomes: dict[str, list[str]] = {"pipelock": [], "direct": []}
    for _ in range(samples):
        for name, sess in endpoints:
            latency, verdict = await timed(sess, lambda s=sess: build(s))
            timings[name].append(latency)
            outcomes[name].append(verdict)
    result = assemble_case(key, title, timings, outcomes)
    result["wall_s"] = round(time.perf_counter() - started, 2)
    return result


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------


class CaseFailed(Exception):
    """A case died on every attempt; recorded, not raised, so the run
    continues with the remaining cases."""

    def __init__(self, key: str, error: BaseException):
        super().__init__(f"{key}: {type(error).__name__}")
        self.key = key
        self.error = error


async def prewarm_session(
    sess: ClientSession,
    build: Callable[[ClientSession], Awaitable[Any]],
    tries: int = 3,
    settle_s: float = 2.0,
) -> None:
    """Absorb the camera's sleep/wake race before measurement starts.

    The gateway puts the camera server row to sleep when idle; the first
    tool call after wake-up can race the wake sequence and come back as a
    garbled frame. Through the boundary that trips the response scanner
    (fail-closed: reply withheld, session torn down); direct, the client's
    validation rejects it. Either way the session dies. One unmeasured call
    per path, retried with a settle pause, burns the race before any
    sample is timed. Raising here fails the attempt so the caller rebuilds
    the session pair.
    """
    for i in range(tries):
        try:
            await asyncio.wait_for(build(sess), timeout=30)
            return
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception:
            if i == tries - 1:
                raise
            await asyncio.sleep(settle_s)


async def run_case_with_retry(
    key: str,
    title: str,
    build: Callable[[ClientSession], Awaitable[Any]],
    pipelock_url: str,
    direct_url: str,
    direct_headers: dict[str, str] | None,
    samples: int,
    warmup: int,
    warm: Callable[[ClientSession], Awaitable[Any]] | None = None,
    attempts: int = 3,
) -> dict[str, Any]:
    """Measure one case on a fresh session pair, rebuilding on death.

    A session can die mid-case when the boundary withholds a response (its
    response scanner fails closed on unparseable upstream replies — e.g.
    while a co-tenant hammers the camera, or during a camera wake race) or
    the stream simply drops. That kills the session's task group, so the
    case cannot continue on it: the only way to finish the case is new
    sessions. Each attempt gets fresh endpoints, a fresh owner priming, and
    (when `warm` is given) an unmeasured prewarm on both paths; partial
    samples from a dead attempt are discarded rather than mixed into clean
    ones. Callers pass a benign `warm` for cases whose measured payload is
    hostile — the blocked case must not rehearse its DLP-triggering request
    on every rebuild.
    """
    last_error: BaseException | None = None
    for attempt in range(1, attempts + 1):
        prime_gateway()
        try:
            async with open_session(pipelock_url, listener_headers()) as pl_session:
                async with open_session(direct_url, direct_headers) as direct_session:
                    if warm is not None:
                        await prewarm_session(pl_session, warm)
                        await prewarm_session(direct_session, warm)
                    return await measure_case(
                        key, title, pl_session, direct_session,
                        build, samples, warmup,
                    )
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:
            last_error = exc
            print(
                f"  {key}: attempt {attempt}/{attempts} died "
                f"({type(exc).__name__}: {exc})",
                file=sys.stderr,
            )
    assert last_error is not None
    raise CaseFailed(key, last_error)


async def benchmark(samples: int, warmup: int, tool_override: str | None) -> dict:
    load_dotenv(REPO_ROOT / ".env")

    pipelock_url = os.environ.get("PIPELOCK_MCP_URL", PIPELOCK_DEFAULT_URL)
    direct_url = os.environ.get("BENCH_DIRECT_URL", DIRECT_DEFAULT_URL)

    # The gateway rejects MCP requests without a Bearer token (401, even on
    # initialize) — so the gateway token goes up front on every request.
    prime_gateway(verbose=True)
    direct_headers: dict[str, str] | None = None
    gateway_token = os.environ.get("peta_api_token", "").strip()
    if gateway_token:
        direct_headers = {"Authorization": f"Bearer {gateway_token}"}

    # Discovery on a throwaway direct session; the boundary visibility check
    # on a throwaway pipelock session. Both are unmeasured.
    async with open_session(direct_url, direct_headers) as direct_session:
        tool_name, base_args = await discover_benign_tool(
            direct_session, tool_override
        )
    async with open_session(pipelock_url, listener_headers()) as pl_session:
        pl_tools = {t.name for t in (await pl_session.list_tools()).tools}
    if tool_name not in pl_tools:
        raise SystemExit(
            f"tool {tool_name!r} visible direct but not through the "
            "boundary — boundary tool policy changed; investigate "
            "before trusting any numbers"
        )
    print(f"measuring tool: {tool_name} args={base_args}", file=sys.stderr)

    def call(tool: str, args: dict[str, Any]):
        return lambda sess: sess.call_tool(
            tool, args, read_timeout_seconds=timedelta(seconds=30)
        )

    # (key, title, measured payload, unmeasured prewarm payload). The prewarm
    # absorbs the camera sleep/wake race before any sample is timed; cases
    # with a hostile measured payload prewarm with the benign call instead —
    # the blocked case must not rehearse its DLP trigger on every rebuild.
    benign = call(tool_name, base_args)
    specs: list[
        tuple[str, str,
              Callable[[ClientSession], Awaitable[Any]],
              Callable[[ClientSession], Awaitable[Any]] | None]
    ] = [
        ("tools_list", "tools/list", lambda sess: sess.list_tools(), None),
        ("benign_call", "benign tools/call (unpadded)", benign, benign),
        ("pad_1k", "benign call + ~1 KiB padding",
         call(tool_name, padded(base_args, 1024)), benign),
        ("pad_16k", "benign call + ~16 KiB padding",
         call(tool_name, padded(base_args, 16384)), benign),
        # Blocked last: DLP blocks score adaptive threat level; doing this
        # first could quarantine the session for the clean cases. (Cases now
        # get fresh sessions anyway, but the ordering keeps that invariant
        # true even if the harness changes.)
        ("blocked_call", "blocked call (synthetic AWS key)",
         call(tool_name, blocked_args(base_args)), benign),
    ]

    cases: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for key, title, build, warm in specs:
        try:
            cases.append(await run_case_with_retry(
                key, title, build,
                pipelock_url, direct_url, direct_headers,
                samples, warmup, warm=warm,
            ))
        except CaseFailed as exc:
            import traceback

            failures.append({
                "case": key,
                "error": "".join(traceback.format_exception(
                    type(exc.error), exc.error, exc.error.__traceback__
                )).strip(),
            })
            print(
                f"  {key}: FAILED after retries — recorded in meta.failures, "
                "continuing with remaining cases",
                file=sys.stderr,
            )

    return {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "pipelock_url": pipelock_url,
            "direct_url": direct_url,
            "samples": samples,
            "warmup": warmup,
            "tool": tool_name,
            "tool_args": base_args,
            "failures": failures,
        },
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MCP wire-latency benchmark: Pipelock vs direct gateway"
    )
    parser.add_argument("--samples", type=int, default=30,
                        help="measured samples per case per endpoint (default 30)")
    parser.add_argument("--warmup", type=int, default=3,
                        help="discarded warmup requests per case per endpoint")
    parser.add_argument("--tool", default=None,
                        help="force a specific gateway tool (must be read-only)")
    parser.add_argument("--no-plot", action="store_true",
                        help="skip the matplotlib chart")
    parser.add_argument("--results", default=None,
                        help="results JSON path (default benchmarks/results/...)")
    args = parser.parse_args()

    results = asyncio.run(benchmark(args.samples, args.warmup, args.tool))

    results_path = Path(args.results) if args.results else None
    if results_path is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        results_path = (REPO_ROOT / "benchmarks" / "results"
                        / f"mcp-latency-{stamp}.json")
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2) + "\n")
    try:
        shown = results_path.relative_to(REPO_ROOT)
    except ValueError:
        shown = results_path
    print(f"results: {shown}", file=sys.stderr)

    failures = results["meta"].get("failures") or []
    for failure in failures:
        print(f"WARNING: case {failure['case']!r} failed after retries "
              f"(see results JSON for the traceback)", file=sys.stderr)

    if not args.no_plot and results["cases"]:
        sys.path.insert(0, str(Path(__file__).parent))
        from plot_latency import render_plot
        plot_path = REPO_ROOT / "assets" / "pipelock_latency.png"
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        render_plot(results, plot_path)
        print(f"plot: {plot_path.relative_to(REPO_ROOT)}", file=sys.stderr)
    elif not args.no_plot:
        print("no cases measured; skipping plot", file=sys.stderr)

    if failures or not results["cases"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
