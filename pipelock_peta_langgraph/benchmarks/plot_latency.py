"""Render the MCP latency benchmark results to assets/pipelock_latency.png.

Kept in a sibling module so mcp_latency.py runs (and its JSON results are
written) even when matplotlib is not installed.
"""

from __future__ import annotations

import random
import textwrap
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless: this runs unattended

import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt

PIPELOCK_COLOR = "#c1121f"
DIRECT_COLOR = "#1d3557"
# Percentile labels sit on top of the point clouds; the series colour at
# point-alpha is too close to it to read. Darker hue + white halo lifts them.
PIPELOCK_LABEL_COLOR = "#7a0c11"
DIRECT_LABEL_COLOR = "#0d2136"
_LABEL_HALO = [patheffects.withStroke(linewidth=2.2, foreground="white")]

NOTE = (
    "Delta = listener auth + streamable-HTTP framing + scanning:\n"
    "total wiring overhead, not pure scan time.\n"
    "Blocked case runs last by design — DLP blocks score\n"
    "adaptive threat level and could quarantine the\n"
    "measurement session if run earlier."
)


def _strip_panel(ax: plt.Axes, case: dict[str, Any], rng: random.Random) -> None:
    samples: dict[str, list[float]] = case["samples"]
    outcomes: dict[str, dict[str, int]] = case["outcomes"]

    all_values = samples["pipelock"] + samples["direct"]
    y_pad = (max(all_values) - min(all_values)) * 0.06 or 1.0

    for endpoint, color, label_color, x_base in (
        ("pipelock", PIPELOCK_COLOR, PIPELOCK_LABEL_COLOR, 0),
        ("direct", DIRECT_COLOR, DIRECT_LABEL_COLOR, 1),
    ):
        values = samples[endpoint]
        jittered = [x_base + rng.uniform(-0.18, 0.18) for _ in values]
        ax.scatter(jittered, values, s=14, alpha=0.65, color=color,
                   edgecolors="none", zorder=3)
        stats = case[endpoint]
        ax.hlines(stats["p50"], x_base - 0.32, x_base + 0.32,
                  color=color, linewidth=2.2, zorder=4)
        ax.hlines(stats["p95"], x_base - 0.32, x_base + 0.32,
                  color=color, linewidth=1.0, linestyles="--",
                  alpha=0.7, zorder=4)
        # Labels sit past the right end of the lines, clear of the point
        # cloud; darker hue + white halo so they read on top of the data.
        # p95 anchors above its own line, so the two labels cannot collide
        # when the percentiles are close together.
        ax.text(x_base + 0.36, stats["p50"], f" p50 {stats['p50']:.1f}",
                va="center", ha="left", fontsize=8, color=label_color,
                path_effects=_LABEL_HALO, zorder=5)
        ax.text(x_base + 0.36, stats["p95"] + y_pad * 0.4,
                f" p95 {stats['p95']:.1f}",
                va="bottom", ha="left", fontsize=8, color=label_color,
                path_effects=_LABEL_HALO, zorder=5)

    blocked = sum(count for verdict, count in outcomes["pipelock"].items()
                  if verdict.startswith("blocked"))
    if blocked:
        ax.set_title(f"{case['title']}\n({blocked} blocked samples "
                     f"via boundary)", fontsize=9)
    else:
        ax.set_title(case["title"], fontsize=9)
    ax.set_ylabel("latency (ms)", fontsize=8)
    ax.set_xticks([0, 1], ["pipelock", "direct"], fontsize=8)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    # Reserve the right third of the axes for the percentile labels: without
    # it they overflow into the neighbouring column (or off the figure edge
    # in the last column) instead of sitting in clear space.
    ax.set_xlim(-0.45, 1.95)
    ax.margins(y=0.10)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    low = min(min(samples["pipelock"]), min(samples["direct"]))
    high = max(max(samples["pipelock"]), max(samples["direct"]))
    if low > 0 and high / low > 20:
        ax.set_yscale("log")


def _summary_panel(ax: plt.Axes, results: dict[str, Any], width: int) -> None:
    meta = results["meta"]
    lines = ["Overhead (pipelock − direct)", ""]
    lines.append(f"{'case':<14} {'Δp50':>9} {'Δp95':>9}")
    for case in results["cases"]:
        delta_p50 = case["overhead_p50_ms"]
        delta_p95 = case["pipelock"]["p95"] - case["direct"]["p95"]
        lines.append(f"{case['key']:<14} {delta_p50:>+8.2f} {delta_p95:>+8.2f} ms")
    lines.append("")
    blocked_case = next((c for c in results["cases"]
                         if c["key"] == "blocked_call"), None)
    if blocked_case:
        pl_outcomes = blocked_case["outcomes"]["pipelock"]
        verdicts = ", ".join(f"{v}×{n}" for v, n in sorted(pl_outcomes.items()))
        lines.append(f"blocked-case outcomes (boundary): {verdicts}")
        lines.append("")
    failures = meta.get("failures") or []
    if failures:
        keys = ", ".join(f["case"] for f in failures)
        lines.append(f"FAILED cases (session died despite rebuild+retry): {keys}")
        lines.append("")
    lines.append(NOTE)
    lines.append("")
    lines.append(f"n={meta['samples']}/case/endpoint, interleaved, "
                 f"warmup={meta['warmup']}")
    lines.append(f"tool: {meta['tool']}  |  {meta['generated_at'][:19]}Z")

    # Wrap instead of overflow: an overflowing monospace block is what made
    # tight_layout squeeze the strip panel in the first place.
    wrapped: list[str] = []
    for line in lines:
        if len(line) <= width:
            wrapped.append(line)
        else:
            wrapped.extend(textwrap.wrap(line, width=width,
                                         subsequent_indent="  "))

    ax.axis("off")
    ax.text(0.0, 1.0, "\n".join(wrapped), va="top", ha="left",
            fontsize=8, family="monospace", transform=ax.transAxes)


def render_plot(results: dict[str, Any], path: Path) -> Path:
    cases = results["cases"]
    rng = random.Random(42)  # deterministic jitter

    n = len(cases)
    if n == 1:
        # One case: a 3-column grid would leave two dead cells and squeeze
        # the strip panel. Give the panel real width beside the summary.
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2),
                                 gridspec_kw={"width_ratios": [1.25, 1.0]})
        case_axes = [axes[0]]
        summary_ax = axes[1]
        summary_width = 64
        fig.subplots_adjust(left=0.07, right=0.985, top=0.90, bottom=0.11,
                            wspace=0.12)
    else:
        ncols = 3
        case_rows = (n + ncols - 1) // ncols
        own_summary_row = n > 2
        nrows = case_rows + int(own_summary_row)
        fig = plt.figure(figsize=(
            13, 4.4 * case_rows + (2.7 if own_summary_row else 0.0)))
        gs = fig.add_gridspec(
            nrows, ncols,
            height_ratios=[1.0] * case_rows
            + ([0.62] if own_summary_row else []))
        case_axes = [fig.add_subplot(gs[i // ncols, i % ncols])
                     for i in range(n)]
        # Summary gets its own full-width row when the cases don't fill the
        # last one; otherwise it rides in the leftover cell of the case row.
        summary_ax = (fig.add_subplot(gs[nrows - 1, :]) if own_summary_row
                      else fig.add_subplot(gs[0, n]))
        summary_width = 96 if own_summary_row else 60
        fig.subplots_adjust(left=0.06, right=0.985, top=0.92, bottom=0.09,
                            wspace=0.22, hspace=0.34)

    for ax, case in zip(case_axes, cases):
        _strip_panel(ax, case, rng)
    _summary_panel(summary_ax, results, summary_width)

    fig.suptitle(
        "MCP wire latency — Pipelock boundary vs direct gateway",
        fontsize=13, y=0.97,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> None:
    import argparse
    import json

    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "results", nargs="?", type=Path, default=None,
        help="results JSON (default: newest in benchmarks/results/)",
    )
    parser.add_argument(
        "-o", "--out", type=Path, default=here.parent / "assets" / "pipelock_latency.png",
    )
    args = parser.parse_args(argv)

    source = args.results
    if source is None:
        candidates = sorted((here / "results").glob("mcp-latency-*.json"))
        if not candidates:
            parser.error("no results JSON found; run mcp_latency.py first")
        source = candidates[-1]

    render_plot(json.loads(source.read_text()), args.out)
    print(f"wrote {args.out} from {source}")


if __name__ == "__main__":
    main()
