#!/usr/bin/env python3
"""Generate Dragonfly architecture SVG and honest 4-way benchmark PNG charts."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SUMMARY_PATH = REPO_ROOT / "docs" / "benchmarks" / "dragonfly-4way-summary.json"
PI_ADE_SUMMARY_PATH = REPO_ROOT / "docs" / "benchmarks" / "dragonfly-pi-ade-summary.json"
IMAGES_DIR = REPO_ROOT / "docs" / "images"

BG = "#121214"
CARD = "#1c1c1f"
SUBCARD = "#242429"
BORDER = "#2c2c31"
INK = "#ececef"
MUTED = "#9a9aa2"
GREEN = "#4ade80"
CYAN = "#38bdf8"
ORANGE = "#fb923c"
RED = "#f87171"
INDIGO = "#818cf8"


def write_architecture_svg() -> Path:
    svg = """<svg xmlns="http://www.w3.org/2000/svg" width="960" height="430" viewBox="0 0 960 430">
  <defs>
    <style>
      text { font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }
      .title { fill: #ececef; font-size: 18px; font-weight: 700; }
      .sub { fill: #9a9aa2; font-size: 12px; }
      .col-title { fill: #ececef; font-size: 14px; font-weight: 700; }
      .item-title { fill: #ececef; font-size: 12px; font-weight: 600; }
      .item-sub { fill: #9a9aa2; font-size: 10.5px; }
      .mono { font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace; }
      .badge-core { fill: rgba(74, 222, 128, 0.14); stroke: rgba(74, 222, 128, 0.45); }
      .badge-core-txt { fill: #4ade80; font-size: 10px; font-weight: 700; }
      .badge-opt { fill: rgba(56, 189, 248, 0.14); stroke: rgba(56, 189, 248, 0.45); }
      .badge-opt-txt { fill: #38bdf8; font-size: 10px; font-weight: 700; }
      .flow-lbl { fill: #9a9aa2; font-size: 10px; font-weight: 600; }
    </style>
    <marker id="arrowCyan" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#38bdf8"/>
    </marker>
    <marker id="arrowGreen" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#4ade80"/>
    </marker>
  </defs>

  <rect width="960" height="430" rx="16" fill="#121214"/>
  <rect x="1" y="1" width="958" height="428" rx="15" fill="none" stroke="#2c2c31" stroke-width="1.5"/>

  <!-- Header -->
  <circle cx="34" cy="36" r="5" fill="#4ade80"/>
  <text x="48" y="41" class="title">Dragonfly + Dragonfly Engine Architecture</text>
  <text x="34" y="61" class="sub">Fewer tokens in via AST MCP &amp; virtual context — optional 3..8-gram speculative decode when paired with Apple Silicon MLX</text>

  <!-- Column 1: AI Agents -->
  <rect x="28" y="88" width="220" height="314" rx="12" fill="#1c1c1f" stroke="#2c2c31"/>
  <text x="46" y="114" class="col-title">AI Coding Agents</text>
  <text x="46" y="131" class="item-sub">Any MCP client or CLI harness</text>

  <rect x="44" y="148" width="188" height="46" rx="8" fill="#242429" stroke="#2c2c31"/>
  <text x="58" y="169" class="item-title">Claude Code · Cursor</text>
  <text x="58" y="184" class="item-sub">Codex · OpenCode · VS Code</text>

  <rect x="44" y="206" width="188" height="58" rx="8" fill="#242429" stroke="#2c2c31"/>
  <text x="58" y="227" class="item-title">Token-Saving Workflow</text>
  <text x="58" y="242" class="item-sub">Skeletons before full reads</text>
  <text x="58" y="256" class="item-sub mono">ctx_* · hof_* · mem_*</text>

  <rect x="44" y="276" width="188" height="108" rx="8" fill="#242429" stroke="#2c2c31"/>
  <text x="58" y="297" class="item-title">Model Agnostic</text>
  <text x="58" y="314" class="item-sub">Cloud APIs, Ollama, llama.cpp,</text>
  <text x="58" y="328" class="item-sub">vLLM, LiteLLM, or local MLX.</text>
  <text x="58" y="352" fill="#4ade80" font-size="11" font-weight="600">✓ Zero lock-in to Engine</text>
  <text x="58" y="368" class="item-sub">Runs cleanly standalone</text>

  <!-- Arrow 1 -> 2 -->
  <line x1="252" y1="215" x2="294" y2="215" stroke="#4ade80" stroke-width="2" marker-end="url(#arrowGreen)"/>
  <line x1="294" y1="235" x2="252" y2="235" stroke="#4ade80" stroke-width="2" marker-end="url(#arrowGreen)"/>
  <text x="273" y="203" text-anchor="middle" class="flow-lbl">MCP</text>
  <text x="273" y="252" text-anchor="middle" class="flow-lbl">:7821</text>

  <!-- Column 2: Dragonfly Standalone Core -->
  <rect x="294" y="88" width="322" height="314" rx="12" fill="#1c1c1f" stroke="#4ade80" stroke-opacity="0.45" stroke-width="1.5"/>
  <text x="312" y="114" class="col-title">Dragonfly Core</text>
  <rect x="466" y="99" width="134" height="20" rx="10" class="badge-core"/>
  <text x="533" y="113" text-anchor="middle" class="badge-core-txt">Works w/ ANY model</text>
  <text x="312" y="131" class="item-sub">Standalone Go binary + ONNX + SQLite FTS5</text>

  <rect x="310" y="148" width="290" height="54" rx="8" fill="#242429" stroke="#2c2c31"/>
  <text x="324" y="168" class="item-title">Tree-sitter AST + Hybrid Search</text>
  <text x="324" y="185" class="item-sub">-74.8% prompt tokens (3.96× compression)</text>
  <text x="324" y="197" class="item-sub">Relevance floor, impact graph &amp; session dedup</text>

  <rect x="310" y="212" width="290" height="54" rx="8" fill="#242429" stroke="#2c2c31"/>
  <text x="324" y="232" class="item-title">Virtual Context · Handoff · Memory</text>
  <text x="324" y="249" class="item-sub mono">ctx_* notes (edit_context) · hof_* trees</text>
  <text x="324" y="261" class="item-sub mono">mem_* rules &amp; local docs cache</text>

  <rect x="310" y="276" width="290" height="54" rx="8" fill="#242429" stroke="#2c2c31"/>
  <text x="324" y="296" class="item-title">Native Go N-Gram Optimizer</text>
  <text x="324" y="313" class="item-sub mono">dragonfly optimize analyze / prewarm</text>
  <text x="324" y="325" class="item-sub">0.81s cold / 0.18s warm (1k files · 45 MiB RSS)</text>

  <rect x="310" y="340" width="290" height="44" rx="8" fill="#242429" stroke="#2c2c31"/>
  <text x="324" y="359" class="item-title">Operator Dashboard &amp; /metrics</text>
  <text x="324" y="374" class="item-sub mono">:7830 · Standalone card when Engine off</text>

  <!-- Arrow 2 -> 3 -->
  <line x1="620" y1="215" x2="660" y2="215" stroke="#38bdf8" stroke-width="2" stroke-dasharray="5 3" marker-end="url(#arrowCyan)"/>
  <line x1="660" y1="235" x2="620" y2="235" stroke="#38bdf8" stroke-width="2" stroke-dasharray="5 3" marker-end="url(#arrowCyan)"/>
  <text x="640" y="191" text-anchor="middle" class="flow-lbl">HTTP</text>
  <text x="640" y="203" text-anchor="middle" class="flow-lbl">prewarm</text>
  <text x="640" y="252" text-anchor="middle" class="flow-lbl">/stats</text>

  <!-- Column 3: Optional Dragonfly Engine -->
  <rect x="666" y="88" width="268" height="314" rx="12" fill="#1c1c1f" stroke="#38bdf8" stroke-opacity="0.65" stroke-width="1.5" stroke-dasharray="6 4"/>
  <text x="680" y="114" class="col-title">Dragonfly Engine</text>
  <rect x="814" y="99" width="108" height="20" rx="10" class="badge-opt"/>
  <text x="868" y="113" text-anchor="middle" class="badge-opt-txt">Optional · MLX</text>
  <text x="680" y="131" class="item-sub">oMLX inference overlay (Apple Silicon)</text>

  <rect x="682" y="148" width="236" height="58" rx="8" fill="#242429" stroke="#2c2c31"/>
  <text x="696" y="168" class="item-title">Dynamic 3..8-Gram Table</text>
  <text x="696" y="184" class="item-sub">Builds per repo as the model decodes</text>
  <text x="696" y="198" class="item-sub">&lt;1s prewarm ingestion (~29.5k entries)</text>

  <rect x="682" y="216" width="236" height="58" rx="8" fill="#242429" stroke="#2c2c31"/>
  <text x="696" y="236" class="item-title">Hit-Weighted Priority &amp; TTL</text>
  <text x="696" y="252" class="item-sub">Extends TTL on verify hits, prunes misses</text>
  <text x="696" y="266" class="item-sub">Multi-token lookahead alongside MTP</text>

  <rect x="682" y="284" width="236" height="100" rx="8" fill="#242429" stroke="#2c2c31"/>
  <text x="696" y="304" class="item-title">Telemetry &amp; Admin API</text>
  <text x="696" y="320" class="item-sub mono">GET /admin/api/ngram/stats</text>
  <text x="696" y="335" class="item-sub mono">POST /admin/api/ngram/prewarm</text>
  <text x="696" y="356" fill="#fb923c" font-size="10.5" font-weight="600">Honest caveat: 3..5-gram noise slows</text>
  <text x="696" y="371" fill="#9a9aa2" font-size="10.5">DeepSWE TPS until order gating lands</text>
</svg>
"""
    out = IMAGES_DIR / "dragonfly-architecture.svg"
    out.write_text(svg)
    print(f"Wrote {out} ({out.stat().st_size} bytes)")
    return out


def make_overview_chart(summary: dict) -> Path:
    arms = summary["arms"]
    short_names = [
        "Stock oMLX\n(control)",
        "Dragonfly Engine\n(Exp OFF)",
        "Dragonfly Fresh\n(3..8-gram)",
        "Dragonfly Indexed\n(Prewarm + drafts)",
    ]
    tps_vals = [a["avg_tps"] for a in arms]
    ttft_vals = [a["avg_ttft_s"] for a in arms]
    colors = [CYAN, GREEN, ORANGE, RED]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 5.6), dpi=200, gridspec_kw={"width_ratios": [0.95, 1.15]}
    )
    fig.patch.set_facecolor(BG)

    # Left panel: Avg TPS & TTFT
    ax1.set_facecolor(CARD)
    y = np.arange(len(arms))
    bars = ax1.barh(y, tps_vals, height=0.52, color=colors, alpha=0.9, zorder=3)
    ax1.set_yticks(y)
    ax1.set_yticklabels(short_names, color=INK, fontsize=9.2, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0, 86)
    ax1.set_xlabel("Mean Decode Speed (tokens / sec) — higher is better", color=MUTED, fontsize=9)
    ax1.set_title("DeepSWE 4-Way: Throughput & Latency", color=INK, fontsize=12.5, fontweight="bold", loc="left", pad=22)
    ax1.text(0, 1.03, "3 DeepSWE tasks · Qwen4-35B-A3B-oQ4e-mtp · honest end-to-end trade-offs", transform=ax1.transAxes, color=MUTED, fontsize=8.5)

    for i, (bar, tps, ttft, a) in enumerate(zip(bars, tps_vals, ttft_vals, arms)):
        if a["key"] == "stock_omlx":
            delta_str = "baseline"
        elif a["key"] == "dragonfly_exp_off":
            delta_str = f"{a['tps_delta_vs_stock_pct']:+.1f}% vs stock"
        else:
            delta_str = f"{a['tps_delta_vs_exp_off_pct']:+.1f}% vs off"
        ax1.text(
            tps + 1.2,
            i - 0.1,
            f"{tps:.1f} TPS ({delta_str})",
            va="center",
            color=INK,
            fontsize=8.6,
            fontweight="bold",
        )
        ax1.text(
            tps + 1.2,
            i + 0.16,
            f"TTFT {ttft:.2f}s · {a['timeouts']}/3 agent TO",
            va="center",
            color=MUTED,
            fontsize=8.0,
        )

    for side in ("top", "right"):
        ax1.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax1.spines[side].set_color(BORDER)
    ax1.tick_params(colors=MUTED, labelsize=8.6)
    ax1.xaxis.grid(True, color=BORDER, linewidth=0.6, alpha=0.7)
    ax1.set_axisbelow(True)

    # Right panel: Graded Outcomes + Repeated-pattern ceiling + Negatives callout
    ax2.set_facecolor(CARD)
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.axis("off")
    ax2.set_title("Task Outcomes & Ceiling vs. Reality", color=INK, fontsize=12.5, fontweight="bold", loc="left", pad=22)
    ax2.text(0, 1.03, "Docker F2P grading + live VLM smoke test + why indexed lags today", transform=ax2.transAxes, color=MUTED, fontsize=8.5)

    # Top card: Task outcomes matrix
    rect1 = plt.Rectangle((0.15, 4.95), 9.7, 4.8, facecolor=SUBCARD, edgecolor=BORDER, linewidth=1, zorder=1)
    ax2.add_patch(rect1)
    ax2.text(0.4, 9.25, "Graded DeepSWE Outcomes (Docker verifier)", color=INK, fontsize=9.8, fontweight="bold")
    rows_txt = [
        ("Stock oMLX", "abs 5/6 (83.3%)", "fastapi 134/137 (1281s)", MUTED),
        ("Dragonfly Exp OFF", "abs 6/6 PASS ✓", "fastapi 137/137 (689s) · 0 TO", GREEN),
        ("Dragonfly Fresh", "abs 2/6 (66.7%)", "fastapi 137/137 · 660s fastest", ORANGE),
        ("Dragonfly Indexed", "abs 6/6 PASS ✓", "fastapi 134/137 (1531s)", CYAN),
    ]
    ry = 8.4
    for name, c1, c2, col in rows_txt:
        ax2.text(0.4, ry, name, color=col, fontsize=8.4, fontweight="bold")
        ax2.text(3.35, ry, c1, color=INK, fontsize=8.1, family="monospace")
        ax2.text(5.85, ry, c2, color=INK, fontsize=8.0, family="monospace")
        ry -= 0.78
    ax2.text(
        0.4,
        5.25,
        "Caveat: expr-try-catch hit 600s Docker linux/amd64 timeout on all 4 arms; 1/3134 P2P pre-existing.",
        color=MUTED,
        fontsize=7.3,
    )

    # Bottom-left card: Ceiling
    rect2 = plt.Rectangle((0.15, 0.25), 4.65, 4.35, facecolor=SUBCARD, edgecolor=GREEN, linewidth=1, alpha=0.95, zorder=1)
    ax2.add_patch(rect2)
    ax2.text(0.38, 4.08, "Where Engine Shines Today", color=GREEN, fontsize=9.2, fontweight="bold")
    ax2.text(0.38, 3.2, "2.1× faster", color=INK, fontsize=17, fontweight="bold")
    ax2.text(0.38, 2.52, "Repeated-pattern VLM test", color=INK, fontsize=8.1, fontweight="bold")
    ax2.text(0.38, 1.92, "0.60s → 0.29s · 10.5 tok/cycle", color=MUTED, fontsize=7.6)
    ax2.text(0.38, 1.32, "82.2% token accept (88.1% share)", color=MUTED, fontsize=7.6)
    ax2.text(0.38, 0.72, "23.4k DeepSWE steps saved total", color=GREEN, fontsize=7.6, fontweight="bold")

    # Bottom-right card: Negative
    rect3 = plt.Rectangle((5.05, 0.25), 4.8, 4.35, facecolor=SUBCARD, edgecolor=RED, linewidth=1, alpha=0.95, zorder=1)
    ax2.add_patch(rect3)
    ax2.text(5.28, 4.08, "Why DeepSWE TPS Dropped", color=RED, fontsize=9.2, fontweight="bold")
    ax2.text(5.28, 3.2, "-29.4% TPS", color=INK, fontsize=17, fontweight="bold")
    ax2.text(5.28, 2.52, "Two measured bottlenecks:", color=INK, fontsize=8.1, fontweight="bold")
    ax2.text(5.28, 1.92, "1. 3..5-grams = 71–77% of drafts", color=MUTED, fontsize=7.5)
    ax2.text(5.28, 1.32, "   at ~28% accept (verify overhead)", color=MUTED, fontsize=7.5)
    ax2.text(5.28, 0.72, "2. Per-turn drafts → 7.01s TTFT", color=MUTED, fontsize=7.5)

    fig.text(
        0.012,
        0.01,
        "Source: DeepSWE 4-way benchmark (2026-12-14, post-VLM fix 461f0670, pi ast_tools=0). Note: Creative Bench ran pre-461f0670 with repo_ngram inactive.",
        color=MUTED,
        fontsize=7.8,
    )
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    out = IMAGES_DIR / "benchmark-4way-overview.png"
    fig.savefig(out, facecolor=BG)
    plt.close(fig)
    print(f"Wrote {out} ({out.stat().st_size} bytes)")
    return out


def make_orders_chart(summary: dict) -> Path:
    fresh = next(a for a in summary["arms"] if a["key"] == "dragonfly_fresh")["isolated_ngram"]
    indexed = next(a for a in summary["arms"] if a["key"] == "dragonfly_indexed")["isolated_ngram"]
    orders = ["3", "4", "5", "6", "7", "8"]
    labels = [f"{o}-gram" for o in orders]
    x = np.arange(len(orders))

    f_share = [fresh["by_order"][o]["proposal_share_pct"] for o in orders]
    i_share = [indexed["by_order"][o]["proposal_share_pct"] for o in orders]
    f_len = [fresh["by_order"][o]["avg_accepted_length"] for o in orders]
    i_len = [indexed["by_order"][o]["avg_accepted_length"] for o in orders]
    f_acc = [fresh["by_order"][o]["accept_rate_pct"] for o in orders]
    i_acc = [indexed["by_order"][o]["accept_rate_pct"] for o in orders]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.9), dpi=200)
    fig.patch.set_facecolor(BG)

    # Panel 1: Proposal share vs Avg accepted length
    ax1.set_facecolor(CARD)
    w = 0.34
    ax1.bar(x - w / 2, f_share, width=w, color=ORANGE, alpha=0.85, label="Fresh proposal share %", zorder=2)
    ax1.bar(x + w / 2, i_share, width=w, color=CYAN, alpha=0.85, label="Indexed proposal share %", zorder=2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, color=INK, fontsize=9)
    ax1.set_ylim(0, 50)
    ax1.set_ylabel("Proposal Share (%)", color=MUTED, fontsize=9)
    ax1.tick_params(colors=MUTED, labelsize=8.5)
    for side in ("top", "right"):
        ax1.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax1.spines[side].set_color(BORDER)
    ax1.yaxis.grid(True, color=BORDER, linewidth=0.6, alpha=0.7)
    ax1.set_axisbelow(True)

    ax1r = ax1.twinx()
    ax1r.plot(x, f_len, color="#fef08a", marker="o", linewidth=2.2, label="Fresh avg accepted tok", zorder=4)
    ax1r.plot(x, i_len, color=GREEN, marker="s", linewidth=2.2, label="Indexed avg accepted tok", zorder=4)
    ax1r.set_ylim(0, 7.5)
    ax1r.set_ylabel("Avg Accepted Tokens / Hit", color=GREEN, fontsize=9)
    ax1r.tick_params(colors=GREEN, labelsize=8.5)
    ax1r.spines["top"].set_visible(False)
    ax1r.spines["left"].set_visible(False)
    ax1r.spines["right"].set_color(BORDER)
    ax1r.spines["bottom"].set_color(BORDER)

    ax1.set_title("Per-Order 3..8-Gram Profile (Isolated Repos)", color=INK, fontsize=12, fontweight="bold", loc="left", pad=22)
    ax1.text(0, 1.03, "3..5-grams fire 71–77% of proposals but yield short runs; 8-grams reach ~6 tok/hit", transform=ax1.transAxes, color=MUTED, fontsize=8.4)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, facecolor=SUBCARD, edgecolor=BORDER, fontsize=7.6, labelcolor=INK)

    # Panel 2: Token Accept Rate % across orders + Diagnostic Next Steps
    ax2.set_facecolor(CARD)
    ax2.bar(x - w / 2, f_acc, width=w, color=ORANGE, alpha=0.85, label=f"Fresh ({fresh['token_accept_rate_pct']}% overall)", zorder=2)
    ax2.bar(x + w / 2, i_acc, width=w, color=CYAN, alpha=0.85, label=f"Indexed ({indexed['token_accept_rate_pct']}% overall)", zorder=2)
    ax2.axhline(50, color=GREEN, linestyle="--", linewidth=1.1, alpha=0.7, label="Target verify payoff threshold (~50%+)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, color=INK, fontsize=9)
    ax2.set_ylim(0, 62)
    ax2.set_ylabel("Token Acceptance Rate (%)", color=MUTED, fontsize=9)
    ax2.tick_params(colors=MUTED, labelsize=8.5)
    for side in ("top", "right"):
        ax2.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax2.spines[side].set_color(BORDER)
    ax2.yaxis.grid(True, color=BORDER, linewidth=0.6, alpha=0.7)
    ax2.set_axisbelow(True)

    for idx in range(len(orders)):
        ax2.text(idx - w / 2, f_acc[idx] + 1.0, f"{f_acc[idx]:.0f}%", ha="center", color=ORANGE, fontsize=7.5, fontweight="bold")
        ax2.text(idx + w / 2, i_acc[idx] + 1.0, f"{i_acc[idx]:.0f}%", ha="center", color=CYAN, fontsize=7.5, fontweight="bold")

    ax2.set_title("Token Acceptance Rate & Root-Cause Fixes", color=INK, fontsize=12, fontweight="bold", loc="left", pad=22)
    ax2.text(0, 1.03, "28% average token accept means ~72% of drafted tokens fail verification", transform=ax2.transAxes, color=MUTED, fontsize=8.4)
    ax2.legend(loc="upper right", frameon=True, facecolor=SUBCARD, edgecolor=BORDER, fontsize=7.8, labelcolor=INK)

    fig.text(
        0.012,
        0.01,
        "Isolated repo totals: Fresh 11,502 / 40,121 tok (59.4% verify hit rate) · Indexed 11,898 / 42,240 tok (58.1% verify hit rate). Next fixes: raise min_order>=6 & prewarm once/session.",
        color=MUTED,
        fontsize=7.8,
    )
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    out = IMAGES_DIR / "benchmark-ngram-orders.png"
    fig.savefig(out, facecolor=BG)
    plt.close(fig)
    print(f"Wrote {out} ({out.stat().st_size} bytes)")
    return out


def make_adaptive_pi_ade_chart(pi_summary: dict, fourway_summary: dict) -> Path:
    arms = pi_summary["arms"]
    stock = next(a for a in arms if a["key"] == "stock_omlx_3stage")
    afresh = next(a for a in arms if a["key"] == "dragonfly_adaptive_fresh")
    aidx = next(a for a in arms if a["key"] == "dragonfly_adaptive_indexed")
    fw_fresh = next(a for a in fourway_summary["arms"] if a["key"] == "dragonfly_fresh")
    fw_idx = next(a for a in fourway_summary["arms"] if a["key"] == "dragonfly_indexed")
    micro = pi_summary["meta"]["micro_cross_request_test"]

    rows = [
        ("Stock oMLX\n(3-stage control)", stock["avg_tps"], stock["multi_turn_mean_ttft_s"], CYAN,
         f"0/3 PASS · 217/222 F2P · 0 AST · TTFT(n) {stock['multi_turn_mean_ttft_s']:.2f}s"),
        ("Adaptive Fresh\n+ pi-ade", afresh["avg_tps"], afresh["multi_turn_mean_ttft_s"], GREEN,
         f"1/3 PASS · 220/222 F2P · 64 AST · TTFT(n) {afresh['multi_turn_mean_ttft_s']:.2f}s · -4.6% TPS"),
        ("Adaptive Indexed\n+ pi-ade + prewarm", aidx["avg_tps"], aidx["multi_turn_mean_ttft_s"], INDIGO,
         f"1/3 PASS · 218/222 F2P · 55 AST · TTFT(n) {aidx['multi_turn_mean_ttft_s']:.2f}s · -4.5% wall"),
        ("Prior Fixed-Wide\nFresh (3..8)", fw_fresh["avg_tps"], fw_fresh["avg_ttft_s"], ORANGE,
         f"0/3 PASS · 0 AST · TTFT {fw_fresh['avg_ttft_s']:.2f}s · 28.7% acc"),
        ("Prior Fixed-Wide\nIndexed (3..8)", fw_idx["avg_tps"], fw_idx["avg_ttft_s"], RED,
         f"1/3 PASS · 0 AST · TTFT {fw_idx['avg_ttft_s']:.2f}s (7.01s spike)"),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.6, 5.9), dpi=200, gridspec_kw={"width_ratios": [1.05, 1.05]}
    )
    fig.patch.set_facecolor(BG)

    # Left panel: Throughput + Multi-turn TTFT recovery across Fixed-Wide vs Adaptive + pi-ade
    ax1.set_facecolor(CARD)
    y = np.arange(len(rows))
    tps_vals = [r[1] for r in rows]
    cols = [r[3] for r in rows]
    ax1.barh(y, tps_vals, height=0.55, color=cols, alpha=0.9, zorder=3)
    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in rows], color=INK, fontsize=8.8, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0, 125)
    ax1.set_xlabel("Mean Decode Speed (TPS) — higher is better", color=MUTED, fontsize=9)
    ax1.set_title("Adaptive DFlash2-Aware + pi-ade vs. Fixed-Wide", color=INK, fontsize=12.0, fontweight="bold", loc="left", pad=22)
    ax1.text(0, 1.03, "Indexed TPS +45.7% (43.4 → 63.2) & TTFT 7.01s → 2.90s; small -4.6%/-6.8% DFlash2 trade-off remains", transform=ax1.transAxes, color=MUTED, fontsize=7.9)

    for i, (_, tps, _, col, sub) in enumerate(rows):
        ax1.text(tps + 1.3, i - 0.11, f"{tps:.2f} TPS", va="center", color=INK, fontsize=8.8, fontweight="bold")
        ax1.text(tps + 1.3, i + 0.16, sub, va="center", color=MUTED, fontsize=7.3)

    for side in ("top", "right"):
        ax1.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax1.spines[side].set_color(BORDER)
    ax1.tick_params(colors=MUTED, labelsize=8.5)
    ax1.xaxis.grid(True, color=BORDER, linewidth=0.6, alpha=0.7)
    ax1.set_axisbelow(True)

    # Right top: Cross-request code generation microbench; Right bottom: Honest scorecard
    ax2.set_facecolor(CARD)
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.axis("off")
    ax2.set_title("Cross-Request Upside, Agent Gains & Caveats", color=INK, fontsize=11.4, fontweight="bold", loc="left", pad=22)
    ax2.text(0, 1.03, "Same Qwen4-35B + DFlash2 (block=7) · 3-stage pipeline (900s / 1200s / 900s)", transform=ax2.transAxes, color=MUTED, fontsize=8.1)

    # Microbench inset axes inside top half of ax2
    ax_in = ax2.inset_axes([0.07, 0.56, 0.89, 0.37])
    ax_in.set_facecolor(SUBCARD)
    x = np.arange(2)
    w = 0.24
    b_vals = [micro["cross_turn1_tps_baseline"], micro["cross_turn2_tps_baseline"]]
    f_vals = [micro["cross_turn1_tps_fixed_wide"], micro["cross_turn2_tps_fixed_wide"]]
    a_vals = [micro["cross_turn1_tps_adaptive"], micro["cross_turn2_tps_adaptive"]]
    ax_in.bar(x - w, b_vals, width=w, color=CYAN, alpha=0.9, label="Baseline (DFlash2 only)")
    ax_in.bar(x, f_vals, width=w, color=ORANGE, alpha=0.9, label="Fixed-Wide (3..8)")
    ax_in.bar(x + w, a_vals, width=w, color=GREEN, alpha=0.9, label="Adaptive (7→11→15)")
    for xi, bv, fv, av in zip(x, b_vals, f_vals, a_vals):
        ax_in.text(xi - w, bv + 2.2, f"{bv:.0f}", ha="center", color=CYAN, fontsize=7.6, fontweight="bold")
        ax_in.text(xi, fv + 2.2, f"{fv:.0f}", ha="center", color=ORANGE, fontsize=7.6, fontweight="bold")
        ax_in.text(xi + w, av + 2.2, f"{av:.0f}", ha="center", color=GREEN, fontsize=7.8, fontweight="bold")
    ax_in.set_xticks(x)
    ax_in.set_xticklabels(["Cross-Request Turn 1 (+12.8%)", "Cross-Request Turn 2 (+15.2%, 75.6% acc)"], color=INK, fontsize=8.2, fontweight="bold")
    ax_in.set_ylim(0, 148)
    ax_in.set_ylabel("TPS", color=MUTED, fontsize=8.0)
    ax_in.tick_params(colors=MUTED, labelsize=7.6)
    for side in ("top", "right"):
        ax_in.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax_in.spines[side].set_color(BORDER)
    ax_in.yaxis.grid(True, color=BORDER, linewidth=0.5, alpha=0.7)
    ax_in.set_axisbelow(True)
    ax_in.legend(loc="upper left", ncol=3, frameon=True, facecolor=CARD, edgecolor=BORDER, fontsize=7.1, labelcolor=INK)

    # Bottom-left card: Measured wins
    r_win = plt.Rectangle((0.05, 0.22), 4.78, 4.38, facecolor=SUBCARD, edgecolor=GREEN, linewidth=1, zorder=1)
    ax2.add_patch(r_win)
    ax2.text(0.24, 4.10, "What Improved (Adaptive)", color=GREEN, fontsize=8.3, fontweight="bold")
    win_lines = [
        "• Pass rate: 1/3 PASS vs 0/3 Stock",
        "  (F2P 220/222 Fresh, 218/222 Indexed)",
        "• Wall: Indexed -4.5% (5,264s vs 5,514s)",
        "• Tools: 55–64 AST calls, -22% std calls",
        "• Context: -17.3% uncached input tokens",
        "• Order 3/4 noise: 58–63% → 0.0%",
        "• Accept: 28.2% → 39.3% (hit 73.8%)",
    ]
    wy = 3.55
    for line in win_lines:
        ax2.text(0.24, wy, line, color=INK, fontsize=7.05)
        wy -= 0.49

    # Bottom-right card: Honest caveats & remaining gaps
    r_con = plt.Rectangle((5.02, 0.22), 4.92, 4.38, facecolor=SUBCARD, edgecolor=RED, linewidth=1, zorder=1)
    ax2.add_patch(r_con)
    ax2.text(5.22, 4.10, "Honest Negatives & Caveats", color=RED, fontsize=8.3, fontweight="bold")
    con_lines = [
        "• TPS still -4.6% Fresh / -6.8% Indexed",
        "  vs Stock (DFlash2 strong on reasoning)",
        "• Turn-1 cold TTFT: 13.4s Fresh (abs 26.8s)",
        "  & 6.4s Indexed vs 2.5s Stock",
        "• Prewarm loaded 29.6k Python (fastapi)",
        "  but 0 entries on Go repos (abs/expr)",
        "• Stage-2 1200s TO still hit expr / idx-fast",
    ]
    cy = 3.55
    for line in con_lines:
        ax2.text(5.22, cy, line, color=INK, fontsize=7.05)
        cy -= 0.49

    fig.text(
        0.012,
        0.01,
        "Source: 3-arm x 3-stage DeepSWE benchmark (2026-12-15, isolated engine timestamps) + verify_adaptive_micro.py. pi-ade: 64 AST calls (Fresh) / 55 (Indexed) + 6/6 hof_* handoffs.",
        color=MUTED,
        fontsize=7.6,
    )
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    out = IMAGES_DIR / "benchmark-adaptive-pi-ade.png"
    fig.savefig(out, facecolor=BG)
    plt.close(fig)
    print(f"Wrote {out} ({out.stat().st_size} bytes)")
    return out


def main() -> None:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads(SUMMARY_PATH.read_text())
    write_architecture_svg()
    make_overview_chart(summary)
    make_orders_chart(summary)
    if PI_ADE_SUMMARY_PATH.is_file():
        pi_summary = json.loads(PI_ADE_SUMMARY_PATH.read_text())
        make_adaptive_pi_ade_chart(pi_summary, summary)


if __name__ == "__main__":
    main()
