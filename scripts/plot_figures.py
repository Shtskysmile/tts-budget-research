#!/usr/bin/env python3
"""Publication-quality vector figure generator for TTS Budget Research (VERI-STOP).

Generates 4 ACL/ICML-ready figures (both editable-font vector PDF and 300 DPI PNG):
  1. fig1_pareto.{pdf,png}                 — Accuracy vs. Mean Generated Tokens Pareto frontier
  2. fig2_l1_l5_scaling.{pdf,png}          — Difficulty-stratified (L1-L5) accuracy & token allocation
  3. fig3_ablation_and_compaction.{pdf,png}— Component ablation & cross-benchmark (or latency/HBM)
  4. fig4_whitebox_calibration.{pdf,png}   — Early-exit breakdown & paired CRC risk bound (delta=4%)
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# ---------------------------------------------------------------------------
# Okabe-Ito colorblind-safe palette & visual styling
# ---------------------------------------------------------------------------
COLORS = {
    "veri_stop": "#0072B2",  # Blue (primary)
    "sc8": "#D55E00",        # Vermilion
    "deepconf": "#009E73",   # Bluish green
    "esc": "#E69F00",        # Orange
    "cisc": "#CC79A7",       # Reddish purple
    "deer": "#56B4E9",       # Sky blue
    "dynasor": "#7F7F7F",    # Neutral gray
    "greedy": "#333333",     # Charcoal
    # Semantic colors
    "win": "#009E73",
    "loss": "#D55E00",
    "both_ok": "#0072B2",
    "both_err": "#B0B0B0",
    "bound": "#C0392B",
    "depth": "#009E73",
    "width": "#E69F00",
    "escalated": "#0072B2",
    "llama": "#D55E00",
    "qwen": "#0072B2",
}

METHOD_LABELS = {
    "greedy": "Greedy",
    "dynasor": "Dynasor",
    "deer": "DEER",
    "sc8": "SC@8",
    "cisc": "CISC",
    "esc": "ESC",
    "deepconf": "DeepConf",
    "veri_stop": "VERI-STOP",
}

METHOD_MARKERS = {
    "greedy": "o",
    "dynasor": "v",
    "deer": "^",
    "sc8": "s",
    "cisc": "P",
    "esc": "D",
    "deepconf": "X",
    "veri_stop": "*",
}

METHOD_SIZES = {
    "greedy": 52,
    "dynasor": 56,
    "deer": 58,
    "sc8": 64,
    "cisc": 64,
    "esc": 62,
    "deepconf": 68,
    "veri_stop": 210,
}

MAIN_METHODS = ["greedy", "dynasor", "deer", "sc8", "cisc", "esc", "deepconf", "veri_stop"]
L1_L5_METHODS = ["sc8", "esc", "deepconf", "veri_stop"]

ABLATION_ORDER = [
    ("veri_stop", "Full\nVERI-STOP"),
    ("veri_stop_nodepth", "w/o Depth\nStop"),
    ("veri_stop_nowidth", "w/o Prog.\nWidth"),
    ("veri_stop_norescue", "w/o Trunc.\nRescue"),
    ("veri_stop_nocomp", "w/o Slot\nCompact."),
]

DATASET_LABELS = {
    "math500": "MATH-500",
    "gsm8k": "GSM8K",
    "arc_c": "ARC-Challenge",
}

DELTA_BOUND_PCT = 4.0  # Theorem 1 per-axis Conformal Risk Control target delta = 4%
DUAL_DELTA_BOUND_PCT = 8.0  # Theorem 1 dual-axis union bound delta_d + delta_w = 8%

FULL_RE = re.compile(r"^(?P<model>.+?)_(?P<dataset>math500|gsm8k|arc_c)_(?P<run>.+?)_seed(?P<seed>\d+)$")
POC_RE = re.compile(r"^(?P<model>.+?)_(?P<run>.+?)_seed(?P<seed>\d+)$")


def apply_paper_style() -> None:
    """Configure matplotlib for crisp CCF-A / ACL / ICML vector figures."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.0,
            "axes.titlesize": 10.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 7.8,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#DDDDDD",
            "legend.framealpha": 0.92,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
            "figure.dpi": 150,
            "lines.linewidth": 1.6,
        }
    )


def style_axes(ax: plt.Axes, grid_axis: str = "both") -> None:
    """Apply subtle dashed grid and clean spines."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.6, alpha=0.25, color="#888888")
    ax.set_axisbelow(True)


def save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    """Save figure as editable vector PDF and 300 DPI PNG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Data loading & normalization
# ---------------------------------------------------------------------------
@dataclass
class RunRecord:
    path: Path
    model_label: str
    dataset: str
    run_name: str
    method: str
    seed: int
    summary: dict[str, Any]
    metrics: list[dict[str, Any]] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def accuracy_pct(self) -> float:
        ov = self.summary.get("overall") or {}
        if "accuracy" in ov and ov["accuracy"] is not None:
            return float(ov["accuracy"]) * 100.0
        if self.metrics:
            return 100.0 * sum(bool(r.get("correct")) for r in self.metrics) / len(self.metrics)
        return float("nan")

    @property
    def tokens_mean(self) -> float:
        ov = self.summary.get("overall") or {}
        if "total_tokens_mean" in ov and ov["total_tokens_mean"] is not None:
            return float(ov["total_tokens_mean"])
        if self.metrics:
            return float(np.mean([float(r.get("total_generated_tokens", 0.0)) for r in self.metrics]))
        return float("nan")

    @property
    def sec_per_q(self) -> float:
        ov = self.summary.get("overall") or {}
        if "sec_per_q" in ov and ov["sec_per_q"] is not None:
            return float(ov["sec_per_q"])
        if self.metrics:
            return float(np.mean([float(r.get("latency_sec", 0.0)) for r in self.metrics]))
        return float("nan")

    @property
    def peak_hbm_gb(self) -> float:
        ov = self.summary.get("overall") or {}
        if "peak_hbm_gb" in ov and ov["peak_hbm_gb"] is not None:
            return float(ov["peak_hbm_gb"])
        if self.metrics:
            return float(max((float(r.get("peak_hbm_gb", 0.0)) for r in self.metrics), default=0.0))
        return 0.0


def _normalize_dataset(ds: str | None) -> str:
    if not ds:
        return "math500"
    low = str(ds).strip().lower()
    if "gsm" in low:
        return "gsm8k"
    if "arc" in low:
        return "arc_c"
    return "math500"


def _infer_ablation_name(method: str, run_name: str, meta: dict[str, Any]) -> str:
    low = run_name.lower()
    for key in ("veri_stop_nodepth", "veri_stop_nowidth", "veri_stop_norescue", "veri_stop_nocomp"):
        if key in low:
            return key
    ab = meta.get("ablations") or {}
    if method == "veri_stop" and isinstance(ab, dict):
        if ab.get("depth"):
            return "veri_stop_nodepth"
        if ab.get("width"):
            return "veri_stop_nowidth"
        if ab.get("truncation_rescue"):
            return "veri_stop_norescue"
        if ab.get("slot_compaction"):
            return "veri_stop_nocomp"
    return run_name


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
        except json.JSONDecodeError:
            continue
    return rows


def load_runs(run_root: Path | None, default_model_label: str) -> list[RunRecord]:
    """Scan a model directory for completed run subdirs containing summary.json."""
    if run_root is None or not run_root.exists():
        return []
    records: list[RunRecord] = []
    for child in sorted(run_root.iterdir()):
        if not child.is_dir():
            continue
        sp = child / "summary.json"
        if not sp.is_file():
            continue
        summary = _read_json(sp)
        if not summary:
            continue
        meta = summary.get("meta") or {}
        name = child.name

        m_full = FULL_RE.match(name)
        m_poc = POC_RE.match(name) if m_full is None else None
        if m_full:
            ds_raw = m_full.group("dataset")
            run_name = m_full.group("run")
            seed = int(m_full.group("seed"))
        elif m_poc:
            ds_raw = meta.get("dataset") or "math500"
            run_name = m_poc.group("run")
            seed = int(m_poc.group("seed"))
        else:
            ds_raw = meta.get("dataset") or "math500"
            run_name = str(meta.get("method") or name)
            seed = int(meta.get("seed", 0) or 0)

        method = str(meta.get("method") or run_name).strip().lower()
        dataset = _normalize_dataset(ds_raw)
        run_name = _infer_ablation_name(method, run_name, meta)
        metrics = _read_jsonl(child / "metrics.jsonl")
        diagnostics = _read_json(child / "layer_diagnostics.json")
        records.append(
            RunRecord(
                path=child,
                model_label=default_model_label,
                dataset=dataset,
                run_name=run_name,
                method=method,
                seed=seed,
                summary=summary,
                metrics=metrics,
                diagnostics=diagnostics,
            )
        )
    return records


def _group_runs(records: list[RunRecord], dataset: str) -> dict[str, list[RunRecord]]:
    grouped: dict[str, list[RunRecord]] = defaultdict(list)
    for r in records:
        if r.dataset == dataset:
            grouped[r.run_name].append(r)
    for k in grouped:
        grouped[k].sort(key=lambda x: x.seed)
    return grouped


def _mean_std(vals: list[float]) -> tuple[float, float]:
    clean = [v for v in vals if math.isfinite(v)]
    if not clean:
        return float("nan"), 0.0
    if len(clean) == 1:
        return clean[0], 0.0
    return float(np.mean(clean)), float(np.std(clean, ddof=0))


def _pareto_frontier(points: list[tuple[float, float, str]]) -> list[tuple[float, float, str]]:
    """Compute non-dominated frontier maximizing accuracy (y) and minimizing tokens (x)."""
    sorted_pts = sorted(points, key=lambda p: (p[0], -p[1]))
    frontier: list[tuple[float, float, str]] = []
    best_y = -math.inf
    for x, y, name in sorted_pts:
        if y >= best_y - 1e-9:
            frontier.append((x, y, name))
            best_y = y
    return frontier


def _parse_level(raw: Any) -> int | None:
    if raw is None:
        return None
    s = str(raw).strip().upper().replace("L", "")
    try:
        lv = int(s)
        return lv if 1 <= lv <= 5 else None
    except ValueError:
        return None


def _level_stats(run: RunRecord) -> dict[int, dict[str, float]]:
    buckets: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in run.metrics:
        lv = _parse_level(row.get("difficulty_level"))
        if lv is not None:
            buckets[lv].append(row)
    out: dict[int, dict[str, float]] = {}
    for lv in range(1, 6):
        rows = buckets.get(lv, [])
        if not rows:
            continue
        n = len(rows)
        acc = 100.0 * sum(bool(r.get("correct")) for r in rows) / n
        tok = float(np.mean([float(r.get("total_generated_tokens", 0.0)) for r in rows]))
        depth_n = sum(bool(r.get("depth_stopped")) for r in rows)
        width_n = sum((not bool(r.get("depth_stopped"))) and bool(r.get("width_early_exited")) for r in rows)
        esc_n = n - depth_n - width_n
        overthink = float(np.mean([float(r.get("overthinking_tokens", 0.0) or 0.0) for r in rows]))
        width_used = float(np.mean([float(r.get("width_used", 0.0) or 0.0) for r in rows]))
        out[lv] = {
            "n": float(n),
            "acc": acc,
            "tok": tok,
            "depth_pct": 100.0 * depth_n / n,
            "width_pct": 100.0 * width_n / n,
            "esc_pct": 100.0 * esc_n / n,
            "overthink": overthink,
            "width_used": width_used,
        }
    return out


# ---------------------------------------------------------------------------
# Figure 1: Pareto Frontier (Accuracy vs. Mean Generated Tokens)
# ---------------------------------------------------------------------------
def _plot_pareto_panel(ax: plt.Axes, records: list[RunRecord], title: str) -> None:
    grouped = _group_runs(records, "math500")
    points: list[tuple[float, float, str]] = []
    coords: dict[str, tuple[float, float, float, float]] = {}

    for method in MAIN_METHODS:
        runs = grouped.get(method)
        if not runs:
            continue
        tok_mean, tok_std = _mean_std([r.tokens_mean for r in runs])
        acc_mean, acc_std = _mean_std([r.accuracy_pct for r in runs])
        if not (math.isfinite(tok_mean) and math.isfinite(acc_mean)):
            continue
        coords[method] = (tok_mean, acc_mean, tok_std, acc_std)
        points.append((tok_mean, acc_mean, method))

    if not points:
        ax.text(0.5, 0.5, "No MATH-500 runs", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title)
        return

    style_axes(ax, grid_axis="both")

    # Frontier curve
    frontier = _pareto_frontier(points)
    if len(frontier) >= 2:
        fx = [p[0] for p in frontier]
        fy = [p[1] for p in frontier]
        ax.plot(fx, fy, color=COLORS["veri_stop"], linestyle="--", linewidth=1.3, alpha=0.65, zorder=2, label="Pareto frontier")

    # Plot points
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x_span = max(xs) - min(xs) if max(xs) > min(xs) else 100.0
    y_span = max(ys) - min(ys) if max(ys) > min(ys) else 10.0

    # Check if SC@8 and CISC effectively overlap so we can annotate cleanly as "SC@8 / CISC"
    sc_cisc_overlap = False
    if "sc8" in coords and "cisc" in coords:
        sx, sy, _, _ = coords["sc8"]
        cx, cy, _, _ = coords["cisc"]
        if abs(sx - cx) <= 0.02 * x_span and abs(sy - cy) <= 0.04 * y_span:
            sc_cisc_overlap = True

    # Preferred offsets to avoid collisions (in axes points)
    default_offsets = {
        "greedy": (7, -11),
        "dynasor": (7, -10),
        "deer": (7, 5),
        "sc8": (-10, -14),
        "cisc": (7, 5),
        "esc": (-8, 6),
        "deepconf": (7, -4),
        "veri_stop": (-10, 4),
    }

    for method, (xm, ym, xs_err, ys_err) in coords.items():
        is_ours = method == "veri_stop"
        color = COLORS.get(method, "#555555")
        marker = METHOD_MARKERS.get(method, "o")
        size = METHOD_SIZES.get(method, 60)
        if xs_err > 0 or ys_err > 0:
            ax.errorbar(
                xm,
                ym,
                xerr=xs_err if xs_err > 0 else None,
                yerr=ys_err if ys_err > 0 else None,
                fmt="none",
                ecolor=color,
                elinewidth=1.2,
                capsize=2.8,
                alpha=0.85,
                zorder=3,
            )
        ax.scatter(
            xm,
            ym,
            s=size,
            c=color,
            marker=marker,
            edgecolors="#111111" if is_ours else "white",
            linewidths=0.9 if is_ours else 0.6,
            zorder=5 if is_ours else 4,
            label=METHOD_LABELS.get(method, method),
        )
        if method == "cisc" and sc_cisc_overlap:
            continue
        dx, dy = default_offsets.get(method, (6, 5))
        ha = "left"
        va = "center"
        if method == "esc":
            ha = "right"
            va = "bottom"
        elif method == "sc8" and sc_cisc_overlap:
            dx, dy = (0, -13)
            ha = "center"
            va = "top"
        elif is_ours:
            # In panel (b), ESC is just left/above VERI-STOP; place VERI-STOP cleanly to the right
            if "esc" in coords and abs(coords["esc"][0] - xm) < 0.12 * x_span and coords["esc"][0] <= xm:
                dx, dy = (10, 4)
                ha = "left"
                va = "bottom"
            else:
                dx, dy = (-10, 2)
                ha = "right"
                va = "center"
        elif xm > max(xs) - 0.14 * x_span and dx > 0:
            dx = -abs(dx) - 4
            ha = "right"
        if ym > max(ys) - 0.06 * y_span and dy > 0 and not is_ours:
            dy = -abs(dy) - 4
        label_txt = "SC@8 / CISC" if (method == "sc8" and sc_cisc_overlap) else METHOD_LABELS.get(method, method)
        if is_ours and len(grouped.get("veri_stop", [])) >= 2:
            label_txt = f"{label_txt}\n(±{ys_err:.1f} pp std)"
        ax.annotate(
            label_txt,
            xy=(xm, ym),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=7.9 if is_ours else 7.2,
            fontweight="bold" if is_ours else "normal",
            color="#004C77" if is_ours else "#222222",
            zorder=6,
        )

    # Gain arrow vs SC@8
    if "veri_stop" in coords and "sc8" in coords:
        vx, vy, _, _ = coords["veri_stop"]
        sx, sy, _, _ = coords["sc8"]
        d_acc = vy - sy
        tok_change = 100.0 * (vx - sx) / sx if sx > 0 else 0.0
        ax.annotate(
            "",
            xy=(vx, vy),
            xytext=(sx, sy),
            arrowprops=dict(arrowstyle="-|>", color=COLORS["veri_stop"], lw=1.1, ls=":", alpha=0.8, shrinkA=6, shrinkB=9),
            zorder=3,
        )
        mx, my = 0.5 * (vx + sx), 0.5 * (vy + sy)
        ax.text(
            mx,
            my - 0.10 * y_span,
            f"{d_acc:+.1f} pp, {tok_change:+.1f}% tok",
            fontsize=7.2,
            fontweight="bold",
            color=COLORS["veri_stop"],
            ha="center",
            va="top",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=COLORS["veri_stop"], alpha=0.90, lw=0.6),
            zorder=7,
        )

    ax.set_xlim(max(0.0, min(xs) - 0.14 * x_span), max(xs) + 0.18 * x_span)
    ax.set_ylim(min(ys) - 0.19 * y_span, max(ys) + 0.20 * y_span)
    ax.set_xlabel("Mean Generated Tokens / Question  (← lower token cost)")
    ax.set_ylabel("MATH-500 Accuracy (%)")
    ax.set_title(title)


def plot_fig1_pareto(
    qwen_runs: list[RunRecord], llama_runs: list[RunRecord], out_dir: Path
) -> None:
    has_llama = bool(_group_runs(llama_runs, "math500"))
    if has_llama:
        fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0), sharey=False)
        _plot_pareto_panel(axes[0], qwen_runs, "(a) Qwen2.5-7B-Instruct (MATH-500)")
        _plot_pareto_panel(axes[1], llama_runs, "(b) Llama-3-8B-Instruct (MATH-500)")
    else:
        fig, ax = plt.subplots(1, 1, figsize=(5.8, 4.0))
        _plot_pareto_panel(ax, qwen_runs, "Qwen2.5-7B-Instruct — MATH-500 Pareto Frontier")
    fig.tight_layout(w_pad=2.2)
    save_figure(fig, out_dir, "fig1_pareto")


# ---------------------------------------------------------------------------
# Figure 2: Difficulty-Stratified (L1-L5) Accuracy & Token Allocation
# ---------------------------------------------------------------------------
def _plot_l1_l5_panel(ax: plt.Axes, records: list[RunRecord], title: str) -> None:
    grouped = _group_runs(records, "math500")
    present = [m for m in L1_L5_METHODS if m in grouped and grouped[m][0].metrics]
    if not present:
        ax.text(0.5, 0.5, "No L1–L5 metrics.jsonl available", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title)
        return

    stats_by_m = {m: _level_stats(grouped[m][0]) for m in present}
    levels = [1, 2, 3, 4, 5]
    x = np.arange(len(levels))
    n_m = len(present)
    bar_w = min(0.19, 0.74 / max(1, n_m))
    offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * bar_w

    style_axes(ax, grid_axis="y")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color("#555555")
    ax2.spines["right"].set_linewidth(0.8)

    hatches = {"sc8": "//", "esc": "..", "deepconf": "xx", "veri_stop": ""}
    for i, m in enumerate(present):
        color = COLORS[m]
        st = stats_by_m[m]
        accs = [st.get(lv, {}).get("acc", np.nan) for lv in levels]
        toks = [st.get(lv, {}).get("tok", np.nan) for lv in levels]
        ax.bar(
            x + offsets[i],
            accs,
            width=bar_w * 0.92,
            color=color,
            alpha=0.88 if m == "veri_stop" else 0.72,
            edgecolor="#111111" if m == "veri_stop" else "white",
            linewidth=0.7 if m == "veri_stop" else 0.5,
            hatch=hatches.get(m, ""),
            label=f"{METHOD_LABELS[m]} Acc.",
            zorder=3,
        )
        ax2.plot(
            x,
            toks,
            color=color,
            marker=METHOD_MARKERS[m],
            markersize=5.2 if m == "veri_stop" else 4.2,
            linewidth=1.9 if m == "veri_stop" else 1.25,
            linestyle="-" if m == "veri_stop" else "--",
            alpha=0.95 if m == "veri_stop" else 0.8,
            zorder=5 if m == "veri_stop" else 4,
            label=f"{METHOD_LABELS[m]} Tokens",
        )

    ax.set_xticks(x)
    ax.set_xticklabels([f"L{lv}" for lv in levels])
    ax.set_xlabel("MATH-500 Difficulty Level")
    ax.set_ylabel("Accuracy (%)  [bars]")
    ax2.set_ylabel("Mean Generated Tokens  [lines]")
    ax.set_ylim(0, 108)
    ax.set_title(title)

    # Compact dual legend
    bar_handles = [
        Patch(facecolor=COLORS[m], edgecolor="#111111" if m == "veri_stop" else "white", hatch=hatches.get(m, ""), alpha=0.85, label=METHOD_LABELS[m])
        for m in present
    ]
    style_handles = [
        Line2D([0], [0], color="#444444", lw=1.4, linestyle="-", marker="o", markersize=4, label="Tokens (line, right axis)")
    ]
    ax.legend(handles=bar_handles + style_handles, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=6.9, handlelength=1.6)


def plot_fig2_l1_l5_scaling(
    qwen_runs: list[RunRecord], llama_runs: list[RunRecord], out_dir: Path
) -> None:
    has_llama = any(r.dataset == "math500" and r.metrics for r in llama_runs)
    if has_llama:
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.1))
        _plot_l1_l5_panel(axes[0], qwen_runs, "(a) Qwen2.5-7B-Instruct: L1–L5 Scaling")
        _plot_l1_l5_panel(axes[1], llama_runs, "(b) Llama-3-8B-Instruct: L1–L5 Scaling")
    else:
        fig, ax = plt.subplots(1, 1, figsize=(6.4, 4.1))
        _plot_l1_l5_panel(ax, qwen_runs, "Qwen2.5-7B-Instruct: Difficulty-Stratified Budget Scaling")
    fig.tight_layout(w_pad=2.8)
    fig.subplots_adjust(bottom=0.23)
    save_figure(fig, out_dir, "fig2_l1_l5_scaling")


# ---------------------------------------------------------------------------
# Figure 3: Component Ablation & Cross-Benchmark (or Latency/HBM fallback)
# ---------------------------------------------------------------------------
def _load_ablation_suite(ablation_dir: Path | None) -> list[tuple[str, float, float, str]]:
    """Load exact v2 N=200 ablation suite from --ablation-dir.

    Returns list of (display_label, accuracy_pct, mean_tokens, color_key).
    """
    if ablation_dir is None or not ablation_dir.exists():
        return []
    specs = [
        ("veri_stop_v2_seed0", "Full\nVERI-STOP", "veri_stop"),
        ("veri_stop_v2_nodepth_seed0", "w/o Depth\nStop", "depth"),
        ("veri_stop_v2_nowidth_seed0", "w/o Prog.\nWidth", "width"),
        ("veri_stop_v2_nocomp_seed0", "w/o Slot\nCompact.", "deer"),
        ("esc_seed0", "ESC", "esc"),
        ("sc8_seed0", "SC@8", "sc8"),
    ]
    out: list[tuple[str, float, float, str]] = []
    for suffix, label, ckey in specs:
        matches = sorted(p for p in ablation_dir.iterdir() if p.is_dir() and p.name.endswith(f"_{suffix}"))
        if not matches:
            continue
        sp = matches[0] / "summary.json"
        if not sp.is_file():
            continue
        summary = _read_json(sp)
        ov = summary.get("overall") or {}
        acc = float(ov.get("accuracy", float("nan"))) * 100.0
        tok = float(ov.get("total_tokens_mean", float("nan")))
        if math.isfinite(acc) and math.isfinite(tok):
            out.append((label, acc, tok, ckey))
    return out


def _plot_ablation_panel(
    ax: plt.Axes,
    qwen_runs: list[RunRecord],
    llama_runs: list[RunRecord],
    ablation_dir: Path | None = None,
) -> None:
    qg = _group_runs(qwen_runs, "math500")
    lg = _group_runs(llama_runs, "math500")
    q_has_ablations = any(k in qg for k in ("veri_stop_nodepth", "veri_stop_nowidth", "veri_stop_nocomp"))

    if ablation_dir is not None or not q_has_ablations:
        suite = _load_ablation_suite(ablation_dir)
        if suite:
            style_axes(ax, grid_axis="y")
            x = np.arange(len(suite))
            labels = [s[0] for s in suite]
            accs = [s[1] for s in suite]
            toks = [s[2] for s in suite]
            cols = [COLORS.get(s[3], "#666666") for s in suite]

            sc8_acc = next((a for lbl, a, _, _ in suite if lbl == "SC@8"), None)
            ymin = max(0.0, min(accs) - 16.0)
            ymax = min(106.0, max(accs) + 12.0)

            bars = ax.bar(
                x,
                accs,
                width=0.62,
                color=cols,
                edgecolor="#111111",
                linewidth=0.7,
                alpha=0.90,
                zorder=3,
            )
            for idx, (bar, lbl, acc, tok) in enumerate(zip(bars, labels, accs, toks)):
                if lbl == "SC@8" or sc8_acc is None:
                    top_txt = f"{acc:.1f}%"
                else:
                    top_txt = f"{acc:.1f}%\n({acc - sc8_acc:+.1f} pp)"
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    acc + 0.7,
                    top_txt,
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    fontweight="bold" if idx == 0 else "normal",
                    color="#003E63" if idx == 0 else "#222222",
                )
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    0.5 * (ymin + acc),
                    f"{tok:.0f}\ntok",
                    ha="center",
                    va="center",
                    fontsize=6.2,
                    color="white",
                    fontweight="bold",
                )

            ax.set_ylim(ymin, ymax)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=7.4)
            ax.set_ylabel("MATH-500 Accuracy (%)")
            ax.set_title("(a) Component Ablation on MATH-500 (Qwen2.5-7B, N=200)")
            return

    entries = [(key, label) for key, label in ABLATION_ORDER if key in qg or key in lg]
    if not entries:
        ax.text(0.5, 0.5, "No ablation runs found", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("(a) Component Ablation (MATH-500)")
        return

    style_axes(ax, grid_axis="y")
    x = np.arange(len(entries))
    has_llama = any(key in lg for key, _ in entries)
    w = 0.36 if has_llama else 0.56

    q_base_acc = _mean_std([r.accuracy_pct for r in qg["veri_stop"]])[0] if "veri_stop" in qg else None
    l_base_acc = _mean_std([r.accuracy_pct for r in lg["veri_stop"]])[0] if "veri_stop" in lg else None

    q_vals = [_mean_std([r.accuracy_pct for r in qg[k]])[0] if k in qg else np.nan for k, _ in entries]
    q_toks = [_mean_std([r.tokens_mean for r in qg[k]])[0] if k in qg else np.nan for k, _ in entries]
    finite_all = [v for v in q_vals if math.isfinite(v)]
    if has_llama:
        l_vals_preview = [_mean_std([r.accuracy_pct for r in lg[k]])[0] if k in lg else np.nan for k, _ in entries]
        finite_all += [v for v in l_vals_preview if math.isfinite(v)]
    ymin = max(0.0, min(finite_all) - 18.0) if finite_all else 0.0
    ymax = min(106.0, max(finite_all) + 12.0) if finite_all else 100.0
    tok_y = ymin + 1.8

    q_pos = x - w / 2 if has_llama else x
    bars_q = ax.bar(
        q_pos,
        q_vals,
        width=w * 0.92,
        color=COLORS["qwen"],
        edgecolor="#111111",
        linewidth=0.6,
        alpha=0.88,
        label="Qwen2.5-7B",
        zorder=3,
    )
    for idx, (bar, acc, tok) in enumerate(zip(bars_q, q_vals, q_toks)):
        if not math.isfinite(acc):
            continue
        delta_str = "" if idx == 0 or q_base_acc is None else f"\n({acc - q_base_acc:+.1f})"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            acc + 0.8,
            f"{acc:.1f}{delta_str}",
            ha="center",
            va="bottom",
            fontsize=6.3,
            color="#003E63",
            fontweight="bold" if idx == 0 else "normal",
        )
        if math.isfinite(tok):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                tok_y,
                f"{tok:.0f}t",
                ha="center",
                va="bottom",
                fontsize=5.8,
                color="white",
                fontweight="bold",
            )

    if has_llama:
        l_vals = [_mean_std([r.accuracy_pct for r in lg[k]])[0] if k in lg else np.nan for k, _ in entries]
        l_toks = [_mean_std([r.tokens_mean for r in lg[k]])[0] if k in lg else np.nan for k, _ in entries]
        bars_l = ax.bar(
            x + w / 2,
            l_vals,
            width=w * 0.92,
            color=COLORS["llama"],
            edgecolor="#111111",
            linewidth=0.6,
            alpha=0.85,
            hatch="//",
            label="Llama-3-8B",
            zorder=3,
        )
        for idx, (bar, acc, tok) in enumerate(zip(bars_l, l_vals, l_toks)):
            if not math.isfinite(acc):
                continue
            delta_str = "" if idx == 0 or l_base_acc is None else f"\n({acc - l_base_acc:+.1f})"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                acc + 0.8,
                f"{acc:.1f}{delta_str}",
                ha="center",
                va="bottom",
                fontsize=6.3,
                color="#8A3B00",
                fontweight="bold" if idx == 0 else "normal",
            )
            if math.isfinite(tok):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    tok_y,
                    f"{tok:.0f}t",
                    ha="center",
                    va="bottom",
                    fontsize=5.8,
                    color="white",
                    fontweight="bold",
                )

    ax.set_ylim(ymin, ymax)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in entries], fontsize=7.6)
    ax.set_ylabel("MATH-500 Accuracy (%)")
    ax.set_title("(a) Component Ablation (Δpp vs. Full; tok inside bar)")
    if has_llama:
        ax.legend(loc="lower left", fontsize=7.3)


def _plot_cross_benchmark_or_systems(
    ax: plt.Axes, qwen_runs: list[RunRecord], llama_runs: list[RunRecord]
) -> None:
    # Check if multi-benchmark runs exist
    all_models = [("Qwen2.5-7B", qwen_runs, COLORS["qwen"])]
    if llama_runs:
        all_models.append(("Llama-3-8B", llama_runs, COLORS["llama"]))

    extra_ds = [
        ds for ds in ("gsm8k", "arc_c") if any(r.dataset == ds for _, runs, _ in all_models for r in runs)
    ]
    if extra_ds:
        # Cross-benchmark Accuracy Δpp vs. Token Reduction (%) relative to SC@8
        style_axes(ax, grid_axis="both")
        ds_list = ["math500"] + extra_ds
        ds_markers = {"math500": "o", "gsm8k": "s", "arc_c": "D"}
        compare_methods = ["esc", "deepconf", "veri_stop"]

        plotted = False
        for model_name, runs, m_color in all_models:
            for ds in ds_list:
                dg = _group_runs(runs, ds)
                if "sc8" not in dg:
                    continue
                sc8_acc = _mean_std([r.accuracy_pct for r in dg["sc8"]])[0]
                sc8_tok = _mean_std([r.tokens_mean for r in dg["sc8"]])[0]
                for meth in compare_methods:
                    if meth not in dg:
                        continue
                    acc = _mean_std([r.accuracy_pct for r in dg[meth]])[0]
                    tok = _mean_std([r.tokens_mean for r in dg[meth]])[0]
                    red = 100.0 * (sc8_tok - tok) / sc8_tok if sc8_tok > 0 else 0.0
                    dacc = acc - sc8_acc
                    is_ours = meth == "veri_stop"
                    ax.scatter(
                        red,
                        dacc,
                        s=130 if is_ours else 58,
                        c=m_color if is_ours else "white",
                        marker=ds_markers[ds],
                        edgecolors=m_color if not is_ours else "#111111",
                        linewidths=1.2 if not is_ours else 0.9,
                        alpha=0.95 if is_ours else 0.85,
                        zorder=5 if is_ours else 4,
                    )
                    if is_ours:
                        ax.annotate(
                            f"{DATASET_LABELS[ds]}",
                            xy=(red, dacc),
                            xytext=(6, 5),
                            textcoords="offset points",
                            fontsize=6.8,
                            fontweight="bold",
                            color=m_color,
                        )
                    plotted = True

        if plotted:
            ax.axhline(0.0, color="#666666", lw=0.8, ls="--", zorder=2)
            ax.axvline(0.0, color="#666666", lw=0.8, ls="--", zorder=2)
            xlo, xhi = ax.get_xlim()
            ax.set_xlim(xlo, xhi + 0.22 * (xhi - xlo))
            ax.set_xlabel("Token Reduction vs. SC@8 (%)  (→ higher saves more)")
            ax.set_ylabel("Accuracy Gain vs. SC@8 (pp)")
            ax.set_title("(b) Cross-Benchmark Transfer vs. SC@8")
            legend_handles = [
                Line2D([0], [0], marker=ds_markers[ds], color="w", markerfacecolor="#555555", markersize=6.5, label=DATASET_LABELS[ds])
                for ds in ds_list
            ] + [
                Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS["qwen"], markeredgecolor="#111111", markersize=7.5, label="VERI-STOP (Qwen)"),
            ]
            if llama_runs:
                legend_handles.append(
                    Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS["llama"], markeredgecolor="#111111", markersize=7.5, label="VERI-STOP (Llama)")
                )
            legend_handles.append(
                Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="#555555", markeredgewidth=1.2, markersize=6, label="Open: ESC / DeepConf")
            )
            ax.legend(handles=legend_handles, loc="best", fontsize=6.6, frameon=True)
            return

    # Fallback: Latency (sec/q) & Peak HBM (GB) comparison on MATH-500
    qg = _group_runs(qwen_runs, "math500")
    keys = [
        ("sc8", "SC@8"),
        ("esc", "ESC"),
        ("deepconf", "DeepConf"),
        ("veri_stop_nocomp", "w/o\nCompact."),
        ("veri_stop", "VERI-STOP"),
    ]
    present = [(k, lbl) for k, lbl in keys if k in qg]
    if not present:
        ax.text(0.5, 0.5, "No latency/HBM data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("(b) Latency & Peak HBM (MATH-500)")
        return

    style_axes(ax, grid_axis="y")
    x = np.arange(len(present))
    lats = [_mean_std([r.sec_per_q for r in qg[k]])[0] for k, _ in present]
    hbms = [_mean_std([r.peak_hbm_gb for r in qg[k]])[0] for k, _ in present]
    bars = ax.bar(
        x - 0.18,
        lats,
        width=0.34,
        color=COLORS["qwen"],
        edgecolor="#111111",
        linewidth=0.6,
        alpha=0.88,
        label="Latency (sec/q)",
        zorder=3,
    )
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    bars2 = ax2.bar(
        x + 0.18,
        hbms,
        width=0.34,
        color=COLORS["esc"],
        edgecolor="#111111",
        linewidth=0.6,
        alpha=0.82,
        hatch="//",
        label="Peak HBM (GB)",
        zorder=3,
    )
    for b, v in zip(bars, lats):
        if math.isfinite(v):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}s", ha="center", va="bottom", fontsize=6.4)
    for b, v in zip(bars2, hbms):
        if math.isfinite(v):
            ax2.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=6.4)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in present], fontsize=7.6)
    ax.set_ylabel("Latency (sec / question)")
    ax2.set_ylabel("Peak HBM (GB)")
    max_lat = max((v for v in lats if math.isfinite(v)), default=1.0)
    max_hbm = max((v for v in hbms if math.isfinite(v)), default=1.0)
    ax.set_ylim(0, max_lat * 1.24)
    ax2.set_ylim(0, max_hbm * 1.24)
    ax.set_title("(b) Latency & Peak HBM (MATH-500, N=500)", pad=22)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(
        h1 + h2,
        l1 + l2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=2,
        fontsize=7.2,
        frameon=True,
    )


def plot_fig3_ablation_and_compaction(
    qwen_runs: list[RunRecord],
    llama_runs: list[RunRecord],
    out_dir: Path,
    ablation_dir: Path | None = None,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.9, 4.3))
    _plot_ablation_panel(axes[0], qwen_runs, llama_runs, ablation_dir=ablation_dir)
    _plot_cross_benchmark_or_systems(axes[1], qwen_runs, llama_runs)
    fig.tight_layout(w_pad=2.6)
    save_figure(fig, out_dir, "fig3_ablation_and_compaction")


# ---------------------------------------------------------------------------
# Figure 4: White-Box Calibration & Early-Exit Diagnostics
# ---------------------------------------------------------------------------
def _paired_outcome(vs_run: RunRecord, sc_run: RunRecord) -> dict[str, float]:
    """Compute paired win/loss/both counts and empirical premature-exit error rate."""
    vs_map = {r["problem_id"]: r for r in vs_run.metrics if r.get("problem_id")}
    sc_map = {r["problem_id"]: r for r in sc_run.metrics if r.get("problem_id")}
    common = sorted(set(vs_map) & set(sc_map))
    if not common:
        return {}
    n = len(common)
    vs_win = sum(bool(vs_map[p].get("correct")) and not bool(sc_map[p].get("correct")) for p in common)
    sc_win = sum(not bool(vs_map[p].get("correct")) and bool(sc_map[p].get("correct")) for p in common)
    both_ok = sum(bool(vs_map[p].get("correct")) and bool(sc_map[p].get("correct")) for p in common)
    both_err = n - vs_win - sc_win - both_ok
    pe_err = sum(
        (bool(vs_map[p].get("depth_stopped")) or bool(vs_map[p].get("width_early_exited")))
        and (not bool(vs_map[p].get("correct")))
        and bool(sc_map[p].get("correct"))
        for p in common
    )
    pe_rate_pct = 100.0 * pe_err / n
    return {
        "n": float(n),
        "vs_win_pct": 100.0 * vs_win / n,
        "sc_win_pct": 100.0 * sc_win / n,
        "both_ok_pct": 100.0 * both_ok / n,
        "both_err_pct": 100.0 * both_err / n,
        "pe_rate_pct": pe_rate_pct,
    }


def plot_fig4_whitebox_calibration(
    qwen_runs: list[RunRecord], llama_runs: list[RunRecord], out_dir: Path
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0), gridspec_kw={"width_ratios": [1.18, 1.15, 0.72]})

    # --- Panel (a): Early-exit breakdown & overthinking tokens across L1-L5 ---
    ax = axes[0]
    qg = _group_runs(qwen_runs, "math500")
    vs_q = qg.get("veri_stop", [None])[0]
    if vs_q is not None and vs_q.metrics:
        st = _level_stats(vs_q)
        levels = [lv for lv in range(1, 6) if lv in st]
        x = np.arange(len(levels))
        depth_v = np.array([st[lv]["depth_pct"] for lv in levels])
        width_v = np.array([st[lv]["width_pct"] for lv in levels])
        esc_v = np.array([st[lv]["esc_pct"] for lv in levels])
        active_w_v = np.array([st[lv]["width_used"] for lv in levels])

        style_axes(ax, grid_axis="y")
        ax.bar(x, depth_v, width=0.58, color=COLORS["depth"], edgecolor="white", lw=0.6, label="Depth-Stopped (any W)", zorder=3)
        ax.bar(x, width_v, width=0.58, bottom=depth_v, color=COLORS["width"], edgecolor="white", lw=0.6, label="Width-Exited Only", zorder=3)
        ax.bar(x, esc_v, width=0.58, bottom=depth_v + width_v, color=COLORS["escalated"], edgecolor="white", lw=0.6, label="Full-Escalated", zorder=3)

        # Label segments >= 12%
        for i in range(len(levels)):
            if depth_v[i] >= 12:
                ax.text(x[i], depth_v[i] / 2, f"{depth_v[i]:.0f}%", ha="center", va="center", fontsize=6.9, color="white", fontweight="bold")
            if width_v[i] >= 12:
                ax.text(x[i], depth_v[i] + width_v[i] / 2, f"{width_v[i]:.0f}%", ha="center", va="center", fontsize=6.9, color="white", fontweight="bold")
            if esc_v[i] >= 12:
                ax.text(x[i], depth_v[i] + width_v[i] + esc_v[i] / 2, f"{esc_v[i]:.0f}%", ha="center", va="center", fontsize=6.9, color="white", fontweight="bold")

        # Overlay mean active width W (width_used) on right axis
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.plot(x, active_w_v, color="#111111", marker="o", markersize=5.0, lw=1.7, ls="-", label=r"Mean Active Width $W$", zorder=5)
        for i, wv in enumerate(active_w_v):
            ax2.annotate(
                f"{wv:.2f}",
                xy=(x[i], wv),
                xytext=(0, 6 if i < len(levels) - 1 else 5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=6.3,
                fontweight="bold",
                color="#111111",
                bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.78),
                zorder=6,
            )
        ax2.set_ylabel(r"Mean Active Width $W$")
        ax2.set_ylim(1.0, 8.2)
        ax2.set_yticks([1, 2, 3, 4, 5, 6, 7, 8])

        ax.set_xticks(x)
        ax.set_xticklabels([f"L{lv}" for lv in levels])
        ax.set_ylim(0, 108)
        ax.set_xlabel("MATH-500 Difficulty Level (Qwen2.5-7B)")
        ax.set_ylabel("Share of Problems (%)")
        ax.set_title("(a) Early-Exit Routing & Active Width")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=6.9, frameon=True)
    else:
        ax.text(0.5, 0.5, "No VERI-STOP metrics.jsonl", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("(a) Early-Exit Routing & Active Width")

    # --- Panel (b): Paired Win/Loss vs SC@8 & Panel (c): CRC Bound (delta = 4%) ---
    axb = axes[1]
    axc = axes[2]
    paired_entries: list[tuple[str, dict[str, float]]] = []
    for label, runs in [("Qwen2.5-7B", qwen_runs), ("Llama-3-8B", llama_runs)]:
        g = _group_runs(runs, "math500")
        if "veri_stop" in g and "sc8" in g:
            po = _paired_outcome(g["veri_stop"][0], g["sc8"][0])
            if po:
                paired_entries.append((label, po))

    if paired_entries:
        style_axes(axb, grid_axis="x")
        y = np.arange(len(paired_entries))
        bar_h = 0.46
        left = np.zeros(len(paired_entries))
        segments = [
            ("vs_win_pct", "VERI-STOP wins", COLORS["win"]),
            ("both_ok_pct", "Both correct", COLORS["both_ok"]),
            ("sc_win_pct", "SC@8 wins", COLORS["loss"]),
            ("both_err_pct", "Both wrong", COLORS["both_err"]),
        ]
        for key, lbl, col in segments:
            vals = np.array([e[1][key] for e in paired_entries])
            axb.barh(y, vals, height=bar_h, left=left, color=col, edgecolor="white", lw=0.7, label=lbl, zorder=3)
            for i, v in enumerate(vals):
                if v >= 7.5:
                    axb.text(left[i] + v / 2, y[i], f"{v:.1f}%", ha="center", va="center", fontsize=6.7, color="white" if col != COLORS["both_err"] else "#222222", fontweight="bold")
            left += vals

        axb.set_yticks(y)
        axb.set_yticklabels([e[0] for e in paired_entries])
        axb.set_xlim(0, 100)
        axb.set_ylim(-0.6, len(paired_entries) - 0.4)
        axb.set_xlabel("Share of Paired MATH-500 Problems (%)")
        axb.set_title("(b) Paired Outcome vs. SC@8")
        axb.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.0, frameon=True)

        # Panel (c): Exact Theorem 1 paired premature-exit error rate vs CRC bounds
        style_axes(axc, grid_axis="y")
        ix = np.arange(len(paired_entries))
        pe_vals = [e[1]["pe_rate_pct"] for e in paired_entries]
        bar_cols = [COLORS["qwen"] if "Qwen" in e[0] else COLORS["llama"] for e in paired_entries]
        axc.bar(ix, pe_vals, width=0.52, color=bar_cols, edgecolor="#111111", lw=0.7, alpha=0.88, zorder=3)
        axc.axhline(DELTA_BOUND_PCT, color=COLORS["bound"], lw=1.3, ls="--", zorder=4, label=r"Per-axis $\delta=4\%$")
        axc.axhline(DUAL_DELTA_BOUND_PCT, color="#7B1FA2", lw=1.4, ls=":", zorder=4, label=r"Union $\delta_d+\delta_w=8\%$")
        for i, pv in enumerate(pe_vals):
            axc.text(ix[i], pv + 0.18, f"{pv:.2f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        axc.set_xticks(ix)
        axc.set_xticklabels([e[0].split("-")[0] for e in paired_entries], fontsize=8.0)
        axc.set_ylim(0, 10.0)
        axc.set_ylabel("Paired Premature-Exit Error (%)")
        axc.set_title(r"(c) Theorem 1 Risk Bound")
        axc.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=6.9, frameon=True)
    else:
        axb.text(0.5, 0.5, "Need paired VERI-STOP & SC@8 runs", ha="center", va="center", transform=axb.transAxes)
        axb.set_title("(b) Paired Outcome vs. SC@8")
        axc.text(0.5, 0.5, "No paired PE rate", ha="center", va="center", transform=axc.transAxes)
        axc.set_title(r"(c) Theorem 1 Risk Bound")

    fig.tight_layout(w_pad=2.4)
    fig.subplots_adjust(bottom=0.24)
    save_figure(fig, out_dir, "fig4_whitebox_calibration")


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate publication figures for TTS_Budget_Research.")
    parser.add_argument("--qwen-dir", type=Path, required=True, help="Directory with Qwen2.5-7B-Instruct_* run dirs")
    parser.add_argument("--llama-dir", type=Path, default=None, help="Optional directory with Meta-Llama-3-8B-Instruct_* run dirs")
    parser.add_argument("--ablation-dir", type=Path, default=None, help="Optional directory with v2 N=200 ablation run dirs (e.g. poc_race_math200_v2)")
    parser.add_argument("--out-dir", type=Path, default=Path("paper/figures"), help="Output directory (default: paper/figures)")
    args = parser.parse_args(argv)

    apply_paper_style()
    qwen_runs = load_runs(args.qwen_dir, "Qwen2.5-7B-Instruct")
    llama_runs = load_runs(args.llama_dir, "Meta-Llama-3-8B-Instruct") if args.llama_dir else []

    if not qwen_runs:
        raise SystemExit(f"No valid run directories with summary.json found in {args.qwen_dir}")

    plot_fig1_pareto(qwen_runs, llama_runs, args.out_dir)
    plot_fig2_l1_l5_scaling(qwen_runs, llama_runs, args.out_dir)
    plot_fig3_ablation_and_compaction(qwen_runs, llama_runs, args.out_dir, ablation_dir=args.ablation_dir)
    plot_fig4_whitebox_calibration(qwen_runs, llama_runs, args.out_dir)
    print(f"Generated 4 PDF+PNG figures in {args.out_dir} (qwen={len(qwen_runs)} runs, llama={len(llama_runs)} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
