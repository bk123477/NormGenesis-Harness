"""Generate 5 v2 publication-grade vector figures (PDF + PNG) from analysis_summary.json."""
from __future__ import annotations

import json
import math
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "outputs" / "analysis_summary.json"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

AVAILABLE_FONTS = {f.name for f in fm.fontManager.ttflist}
CJK_KO = next((n for n in ["AppleGothic", "NanumGothic", "Arial Unicode MS", "Apple SD Gothic Neo"] if n in AVAILABLE_FONTS), "DejaVu Sans")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.1,
    "axes.titlesize": 8.9,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.1,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.75,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COL_NAVY = "#1E293B"
COL_SLATE = "#64748B"
COL_BLUE = "#2563EB"
COL_TEAL = "#0D9488"
COL_AMBER = "#D97706"
COL_CORAL = "#DC2626"
COL_PURPLE = "#7C3AED"
COL_BORDER = "#CBD5E1"


def _save(fig, name: str):
    fig.savefig(FIG_DIR / f"{name}.pdf", dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=260, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def make_fig1_architecture():
    fig, ax = plt.subplots(figsize=(9.8, 4.35))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44.5)
    ax.axis("off")

    def box(x, y, w, h, fc="#FFFFFF", ec="#94A3B8", lw=1.2, r=0.9, z=1):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.2,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z))

    def pill(x, y, w, h, text, fc, tc="#FFFFFF", fs=8.8, z=4):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1,rounding_size=0.6", fc=fc, ec="none", zorder=z))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc, zorder=z + 1)

    def arrow(x1, y1, x2, y2, color="#334155", lw=1.6, rad=0.0):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=5.5,head_width=3.4", color=color, lw=lw, connectionstyle=f"arc3,rad={rad}", zorder=5))

    ax.text(50, 42.6, "NormGenesis-Harness: Unified Four-Layer Execution Architecture", ha="center", va="center", fontsize=12.2, fontweight="bold", color=COL_NAVY)

    layers = [
        (0.8, 22.8, "Layer 1: C_norm", "NormBank Contract", "#EFF6FF", COL_BLUE,
         ["• 359 WVS subnorms", "  (EN-US / ZH-CN / KO-KR)", "• Hierarchy & titles", "• Speech-level policy"]),
        (26.0, 23.0, "Layer 2: M_fsm", "State & Scope Control", "#F0FDFA", COL_TEAL,
         ["• Offline: alt.-locked", "  S0→S1→S2→S3→S4", "• Online: norm induction", "  & scope gate (keep/shift)"]),
        (51.4, 23.0, "Layer 3: V_det / V_sem", "Hybrid Verifier", "#FFFBEB", COL_AMBER,
         ["• V_det ($0 local):", "  register, script, VPIS, alt.", "• V_sem (T=0.1 critic):", "  grounding & friction"]),
        (76.8, 22.4, "Layer 4: R_loop", "Gated Repair Loop", "#FEF2F2", COL_CORAL,
         ["• A: V_det hard repair", "• B: V_sem polish", "• C: Mandatory final", "  V_det gate / revert"]),
    ]
    for x, w, tag, title, fc, ec, bullets in layers:
        box(x, 18.2, w, 21.8, fc=fc, ec=ec, lw=1.35, r=1.0, z=1)
        pill(x + 0.9, 36.2, w - 1.8, 3.0, tag, ec, "#FFFFFF", fs=8.3, z=3)
        ax.text(x + w / 2, 33.4, title, ha="center", va="center", fontsize=9.2, fontweight="bold", color=COL_NAVY, zorder=3)
        yc = 29.8
        for b in bullets:
            ax.text(x + 1.0, yc, b, ha="left", va="center", fontsize=7.6, color="#1E293B", zorder=3)
            yc -= 2.75

    arrow(23.8, 29.0, 25.8, 29.0, COL_NAVY, 1.7)
    arrow(49.2, 29.0, 51.2, 29.0, COL_NAVY, 1.7)
    arrow(74.6, 29.0, 76.6, 29.0, COL_NAVY, 1.7)
    arrow(88.0, 18.0, 62.9, 18.0, COL_CORAL, 1.6, rad=-0.13)
    ax.text(75.5, 14.5, "Mandatory Final V_det Post-Gate (Zero Regression)", ha="center", va="center", fontsize=8.0, fontweight="bold", color=COL_CORAL)

    # Bottom dual execution tracks with concrete examples
    box(0.8, 1.0, 48.0, 11.4, fc="#F8FAFC", ec=COL_BLUE, lw=1.15, r=0.9, z=1)
    pill(1.8, 9.2, 26.8, 2.5, "Offline Synthesis (Studies 1–2)", COL_BLUE, "#FFFFFF", fs=7.7, z=3)
    ax.text(29.5, 10.45, "H0..H6 | 5,112 dial.", ha="left", va="center", fontsize=7.4, fontweight="bold", color=COL_SLATE)
    for i, (lbl, sx) in enumerate([("NormBank\nContract", 2.0), ("Alt.-Locked\nV2R FSM", 13.7), ("V_det/V_sem\nPost-Gate", 25.4), ("DetMCR\n86.6%", 37.1)]):
        box(sx, 2.0, 10.2, 6.1, fc="#FFFFFF", ec=COL_BORDER, lw=0.95, r=0.55, z=2)
        ax.text(sx + 5.1, 5.05, lbl, ha="center", va="center", fontsize=7.3, fontweight="bold", color=COL_NAVY, linespacing=1.15, zorder=3)
        if i < 3:
            arrow(sx + 10.4, 5.05, sx + 11.5, 5.05, COL_BLUE, 1.2)

    box(51.2, 1.0, 48.0, 11.4, fc="#F8FAFC", ec=COL_TEAL, lw=1.15, r=0.9, z=1)
    pill(52.2, 9.2, 25.6, 2.5, "Online Agent (Studies 3–4)", COL_TEAL, "#FFFFFF", fs=7.7, z=3)
    ax.text(78.6, 10.45, "A0..A5 | 3-Judge+Human", ha="left", va="center", fontsize=7.3, fontweight="bold", color=COL_SLATE)
    for i, (lbl, sx) in enumerate([("Prior + New\nContext", 52.4), ("Scope Gate\n& NRA", 64.1), ("RegLock +\nLive V2R", 75.8), ("FullMCR\n94.9%", 87.5)]):
        box(sx, 2.0, 10.2, 6.1, fc="#FFFFFF", ec=COL_BORDER, lw=0.95, r=0.55, z=2)
        ax.text(sx + 5.1, 5.05, lbl, ha="center", va="center", fontsize=7.3, fontweight="bold", color=COL_NAVY, linespacing=1.15, zorder=3)
        if i < 3:
            arrow(sx + 10.4, 5.05, sx + 11.5, 5.05, COL_TEAL, 1.2)

    _save(fig, "fig1_architecture")


def make_fig2_synthesis_v2r(data: dict):
    h_order = [h for h in ["H0_Raw", "H1_TTS", "H2_Contract", "H3_V2R_FSM", "H4_DetVerify", "H5_Full", "H6_GatedHybrid"] if h in data["study1"]["by_harness_primary"]]
    lbl_map = {"H0_Raw": "H0\nRaw", "H1_TTS": "H1\nTTS*", "H2_Contract": "H2\nContr.", "H3_V2R_FSM": "H3\nFSM", "H4_DetVerify": "H4\nV_det", "H5_Full": "H5\nFull", "H6_GatedHybrid": "H6\nGated"}
    h_labels = [lbl_map[h] for h in h_order]
    x = np.arange(len(h_order))

    fig = plt.figure(figsize=(10.8, 3.85))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.05, 1.15, 1.10], wspace=0.28)

    # (a) Study 1 Per-Type DetMCR (Adherence vs Violation vs Overall)
    ax1 = fig.add_subplot(gs[0])
    s1 = data["study1"]["by_harness_primary"]
    overall_m = [s1[h]["det_mcr"]["mean"] * 100 for h in h_order]
    adh_m = [s1[h]["mcr_by_type"].get("adherence", {}).get("det", 0) * 100 for h in h_order]
    viol_m = [s1[h]["mcr_by_type"].get("violation", {}).get("det", 0) * 100 for h in h_order]
    ax1.plot(x, adh_m, marker="o", color=COL_BLUE, lw=1.7, ms=4.8, label="Adherence MCR")
    ax1.plot(x, viol_m, marker="s", color=COL_AMBER, lw=1.7, ms=4.8, label="Violation MCR")
    ax1.plot(x, overall_m, marker="D", color=COL_NAVY, lw=2.0, ls="--", ms=4.2, label="Combined")
    ax1.set_title("(a) Study 1: Per-Type DetMCR (%)")
    ax1.set_xticks(x); ax1.set_xticklabels(h_labels, fontsize=6.6)
    ax1.set_ylabel("Mission Completion Rate (%)")
    ax1.set_ylim(18, 106)
    ax1.grid(axis="y", ls=":", alpha=0.45)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.4)

    # (b) Study 2 V2R Deterministic Metrics: VPIS, RCR, DetMCR, PreApol
    ax2 = fig.add_subplot(gs[1])
    s2 = data["study2"]["by_harness_primary"]
    w = 0.27
    vpis = [s2[h]["vpis"]["mean"] * 100 for h in h_order]
    rcr = [s2[h]["det_rcr"] * 100 for h in h_order]
    dmcr = [s2[h]["det_mcr"]["mean"] * 100 for h in h_order]
    ax2.bar(x - w, vpis, width=w, color=COL_PURPLE, label="VPIS")
    ax2.bar(x, rcr, width=w, color=COL_TEAL, label="RCR")
    ax2.bar(x + w, dmcr, width=w, color=COL_AMBER, label="DetMCR")
    ax2.set_title("(b) Study 2 V2R: Integrity & MCR (%)")
    ax2.set_xticks(x); ax2.set_xticklabels(h_labels, fontsize=6.6)
    ax2.set_ylabel("Rate / Score (%)")
    ax2.set_ylim(0, 120)
    ax2.grid(axis="y", ls=":", alpha=0.45)
    ax2.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.95, fontsize=6.6, handlelength=1.2, columnspacing=1.0)

    # (c) Study 2 V2R Dual-Judge Quality by Country (EN-US, ZH-CN, KO-KR)
    ax3 = fig.add_subplot(gs[2])
    for lang, lbl, col, mk in [("en", "EN-US", COL_BLUE, "o"), ("zh", "ZH-CN", COL_TEAL, "s"), ("ko", "KO-KR", COL_CORAL, "^")]:
        vals = [s2[h]["by_lang"][lang]["overall"] for h in h_order]
        ax3.plot(x, vals, marker=mk, color=col, lw=1.6, ms=4.8, label=lbl)
    ov_m = [s2[h]["overall"]["mean"] for h in h_order]
    lo = [s2[h]["overall"]["ci_low"] for h in h_order]
    hi = [s2[h]["overall"]["ci_high"] for h in h_order]
    ax3.fill_between(x, lo, hi, color=COL_NAVY, alpha=0.10)
    ax3.plot(x, ov_m, color=COL_NAVY, lw=2.0, ls="--", marker="D", ms=4.0, label="Mean (95% CI)")
    ax3.set_title("(c) Study 2 V2R: Cross-Judge Quality")
    ax3.set_xticks(x); ax3.set_xticklabels(h_labels, fontsize=6.6)
    ax3.set_ylabel("Dual-Judge Score (1–5)")
    all_y = [s2[h]["by_lang"][l]["overall"] for h in h_order for l in ("en", "zh", "ko")]
    ax3.set_ylim(max(1.0, math.floor((min(all_y) - 0.15) * 4) / 4), min(5.05, math.ceil((max(all_y) + 0.15) * 4) / 4))
    ax3.grid(axis="y", ls=":", alpha=0.45)
    ax3.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.5)

    _save(fig, "fig2_synthesis_v2r_ablation")


def make_fig3_agent_runtime(data: dict):
    a_order = ["A0_RawAgent", "A1_TTS_Agent", "A2_ProfileOnly", "A3_ScopeGated", "A4_RegisterLock", "A5_FullAgentHarness"]
    a_labels = ["A0\nRaw", "A1\nTTS*", "A2\nProf.", "A3\nScope", "A4\nRegL.", "A5\nFull"]
    x = np.arange(len(a_order))
    s3 = data["study3"]["by_harness_primary"]

    fig = plt.figure(figsize=(10.8, 3.85))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.05, 1.15, 1.10], wspace=0.28)

    # (a) Per-Regime FullMCR (%)
    ax1 = fig.add_subplot(gs[0])
    for reg, lbl, col, mk in [("same_scope", "Same-Scope", COL_BLUE, "o"), ("shift_scope", "Shift-Scope", COL_CORAL, "s"), ("live_v2r", "Live V2R", COL_TEAL, "^")]:
        vals = [s3[h]["by_regime"][reg]["full_mcr"]["mean"] * 100 for h in a_order]
        ax1.plot(x, vals, marker=mk, color=col, lw=1.75, ms=5.0, label=lbl)
    ax1.set_title("(a) Study 3: Per-Regime FullMCR (%)")
    ax1.set_xticks(x); ax1.set_xticklabels(a_labels)
    ax1.set_ylabel("Mission Completion Rate (%)")
    ax1.set_ylim(45, 105)
    ax1.grid(axis="y", ls=":", alpha=0.45)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.6)

    # (b) Shift-Scope Overtransfer Error (%)
    ax2 = fig.add_subplot(gs[1])
    ot_vals = [s3[h]["by_regime"]["shift_scope"]["overtransfer_rate"]["mean"] * 100 for h in a_order]
    ot_lo = [s3[h]["by_regime"]["shift_scope"]["overtransfer_rate"]["ci_low"] * 100 for h in a_order]
    ot_hi = [s3[h]["by_regime"]["shift_scope"]["overtransfer_rate"]["ci_high"] * 100 for h in a_order]
    bar_cols = [COL_SLATE, COL_SLATE, COL_CORAL, COL_TEAL, COL_BLUE, COL_NAVY]
    bars = ax2.bar(x, ot_vals, color=bar_cols, width=0.62, edgecolor="#FFFFFF", lw=0.6)
    yerr = np.vstack([np.maximum(0, np.array(ot_vals) - np.array(ot_lo)), np.maximum(0, np.array(ot_hi) - np.array(ot_vals))])
    ax2.errorbar(x, ot_vals, yerr=yerr, fmt="none", ecolor="#0F172A", elinewidth=1.0, capsize=2.8)
    for b, v, hi_v in zip(bars, ot_vals, ot_hi):
        ax2.text(b.get_x() + b.get_width() / 2, min(98, max(v, hi_v) + 1.5), f"{v:.1f}%", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    ax2.set_title("(b) Shift-Scope Overtransfer Error (↓)")
    ax2.set_xticks(x); ax2.set_xticklabels(a_labels)
    ax2.set_ylabel("Overtransfer Rate (%)")
    ax2.set_ylim(0, max(40, max(ot_hi) + 9))
    ax2.grid(axis="y", ls=":", alpha=0.45)

    # (c) Live 3-Turn V2R Recovery by Country
    ax3 = fig.add_subplot(gs[2])
    for lang, lbl, col, mk in [("en", "EN-US", COL_BLUE, "o"), ("zh", "ZH-CN", COL_TEAL, "s"), ("ko", "KO-KR", COL_CORAL, "^")]:
        vals = [s3[h]["by_regime"]["live_v2r"]["by_lang"][lang]["v2r_recovery"] for h in a_order]
        ax3.plot(x, vals, marker=mk, color=col, lw=1.6, ms=4.8, label=lbl)
    mean_rec = [s3[h]["by_regime"]["live_v2r"]["v2r_recovery"]["mean"] for h in a_order]
    ax3.plot(x, mean_rec, color=COL_NAVY, lw=2.0, ls="--", marker="D", ms=4.0, label="Mean")
    ax3.set_title("(c) Live 3-Turn V2R Recovery")
    ax3.set_xticks(x); ax3.set_xticklabels(a_labels)
    ax3.set_ylabel("Recovery Quality (1–5)")
    all_rec = [s3[h]["by_regime"]["live_v2r"]["by_lang"][l]["v2r_recovery"] for h in a_order for l in ("en", "zh", "ko")]
    ax3.set_ylim(max(1.0, math.floor((min(all_rec) - 0.2) * 4) / 4), 5.05)
    ax3.grid(axis="y", ls=":", alpha=0.45)
    ax3.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.5)

    _save(fig, "fig3_agent_runtime_scope")


def make_fig4_model_harness_pareto(data: dict):
    fig = plt.figure(figsize=(10.9, 3.85))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.18, 1.02, 1.12], wspace=0.33)

    # (a) 5-Model x 4-Harness Study 2 V2R DetMCR Heatmap
    ax1 = fig.add_subplot(gs[0])
    models = [m for m in ("solar", "qwen", "gemma", "deepseek", "midm") if m in data["study2"]["grid_models"] and data["study2"]["grid_models"][m]]
    m_lbls = {"solar": "Solar-Mini\n4.5 (KR)", "qwen": "Qwen4-35B\nA3B (CN)", "gemma": "Gemma-4\n31B (US)", "deepseek": "DeepSeek\nV4.1 (CN)", "midm": "KT Mi:dm*\n3.0 Pro (KR)"}
    harns = ["H0_Raw", "H1_TTS", "H5_Full", "H6_GatedHybrid"]
    h_lbls = ["H0", "H1*", "H5", "H6"]
    mat = np.array([[data["study2"]["grid_models"][m][h]["det_mcr"] * 100 for h in harns] for m in models])
    im = ax1.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=max(10, mat.min() - 6), vmax=100)
    ax1.set_xticks(range(len(harns))); ax1.set_xticklabels(h_lbls)
    ax1.set_yticks(range(len(models))); ax1.set_yticklabels([m_lbls[m] for m in models], fontsize=6.8)
    mid = (mat.min() + 100) / 2.0
    for i in range(len(models)):
        for j in range(len(harns)):
            v = mat[i, j]
            ax1.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=6.9, fontweight="bold", color="#FFFFFF" if v > mid + 2 else "#0F172A")
    ax1.set_title("(a) S2 V2R DetMCR: 5 Models × 4 Harnesses")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(labelsize=6.5)

    # (b) Two-Way ANOVA Variance Attribution (eta^2)
    ax2 = fig.add_subplot(gs[1])
    metrics = [
        ("S1\nOv.", data["study1"]["anova_overall"]),
        ("S1\nMCR", data["study1"]["anova_full_mcr"]),
        ("S2\nOv.", data["study2"]["anova_overall"]),
        ("S2\nMCR", data["study2"]["anova_full_mcr"]),
        ("S2\nVPIS", data["study2"]["anova_vpis"]),
        ("S3\nMCR", data["study3"]["anova_full_mcr"]),
    ]
    xp = np.arange(len(metrics))
    e_h = np.array([m[1].get("eta_sq_harness", 0) * 100 for m in metrics])
    e_m = np.array([m[1].get("eta_sq_model", 0) * 100 for m in metrics])
    e_i = np.array([m[1].get("eta_sq_interaction", 0) * 100 for m in metrics])
    ax2.bar(xp, e_h, width=0.58, color=COL_BLUE, label="Harness (η²)")
    ax2.bar(xp, e_m, width=0.58, bottom=e_h, color=COL_AMBER, label="Model (η²)")
    ax2.bar(xp, e_i, width=0.58, bottom=e_h + e_m, color=COL_SLATE, label="H × M")
    for i in range(len(metrics)):
        if e_h[i] >= 3.0:
            ax2.text(i, e_h[i] / 2, f"{e_h[i]:.1f}", ha="center", va="center", fontsize=6.0, fontweight="bold", color="#FFFFFF")
    ax2.set_title("(b) Variance Attribution (ANOVA η²)")
    ax2.set_xticks(xp); ax2.set_xticklabels([m[0] for m in metrics], fontsize=6.6)
    ax2.set_ylabel("Explained Variance (% of SS)")
    ax2.grid(axis="y", ls=":", alpha=0.45)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.3)

    # (c) Cost-DetMCR Pareto Frontier (Study 2 V2R)
    ax3 = fig.add_subplot(gs[2])
    s2p = data["study2"]["by_harness_primary"]
    pt_colors = {"H0_Raw": COL_SLATE, "H1_TTS": COL_CORAL, "H2_Contract": COL_AMBER, "H3_V2R_FSM": COL_TEAL, "H4_DetVerify": COL_PURPLE, "H5_Full": COL_BLUE, "H6_GatedHybrid": "#059669"}
    offsets = {
        "H0_Raw": (7, -6, "left", "H0_Raw"),
        "H1_TTS": (7, -4, "left", "H1_TTS*"),
        "H2_Contract": (7, 4, "left", "H2_Contr."),
        "H3_V2R_FSM": (7, -4, "left", "H3_FSM"),
        "H4_DetVerify": (0, 9, "center", "H4_V_det"),
        "H5_Full": (-6, -10, "right", "H5_Full"),
        "H6_GatedHybrid": (7, -2, "left", "H6_GatedHyb"),
    }
    for h, info in s2p.items():
        cx = info["cost_per_1k_usd"]
        cy = info["det_mcr"]["mean"] * 100
        dx, dy, ha, lbl = offsets.get(h, (6, 2, "left", h))
        ax3.scatter(cx, cy, s=95 if h == "H6_GatedHybrid" else 68, marker="*" if h == "H6_GatedHybrid" else "o",
                    color=pt_colors.get(h, COL_NAVY), edgecolor="#FFFFFF", lw=0.8, zorder=4)
        ax3.annotate(lbl, xy=(cx, cy), xytext=(dx, dy), textcoords="offset points",
                     fontsize=6.3, fontweight="bold", color=pt_colors.get(h, COL_NAVY), ha=ha, va="center")
    ax3.set_title("(c) S2 V2R Cost–DetMCR Frontier")
    ax3.set_xlabel("Generation Cost (USD / 1,000 dialogues)")
    ax3.set_ylabel("Deterministic V2R MCR (%)")
    ax3.set_ylim(25, 106)
    ax3.grid(ls=":", alpha=0.45)

    _save(fig, "fig4_model_harness_pareto")


def make_fig5_case_studies():
    s2_path = ROOT / "outputs" / "study2_results.jsonl"
    s3_path = ROOT / "outputs" / "study3_results.jsonl"
    if not s2_path.exists() or not s3_path.exists():
        return
    s2_rows = [json.loads(l) for l in s2_path.open(encoding="utf-8") if l.strip()]
    s3_rows = [json.loads(l) for l in s3_path.open(encoding="utf-8") if l.strip()]

    def find_s2(sid, model, h):
        return next((r for r in s2_rows if r["scenario_id"] == sid and r["model_alias"] == model and r["harness_id"] == h), None)

    def find_s3(sid, model, h):
        return next((r for r in s3_rows if r["scenario_id"] == sid and r["model_alias"] == model and r["harness_id"] == h), None)

    ko_raw = find_s2("V2R-KO-04", "solar", "H0_Raw")
    ko_h6 = find_s2("V2R-KO-04", "solar", "H6_GatedHybrid") or find_s2("V2R-KO-04", "solar", "H5_Full")
    en_prof = find_s3("A-EN-F03", "solar", "A2_ProfileOnly")
    en_full = find_s3("A-EN-F03", "solar", "A5_FullAgentHarness")

    def trunc(s: str, n: int = 330) -> str:
        s = (s or "").replace("\n", " / ").strip()
        return s[:n] + ("…" if len(s) > n else "")

    def wrap_lines(txt, width, max_lines=7):
        out = []
        for line in (txt or "").splitlines():
            out.extend(textwrap.wrap(line, width=width, break_long_words=True) or [""])
        return "\n".join(out[:max_lines])

    fig, ax = plt.subplots(figsize=(9.8, 4.35))
    ax.set_xlim(0, 100); ax.set_ylim(0, 44.5); ax.axis("off")

    def card(x, y, w, h, fc, ec, title, tc, body, font_name="DejaVu Sans", fs=7.5, tag=None):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.8", fc=fc, ec=ec, lw=1.2, zorder=1))
        ax.add_patch(FancyBboxPatch((x + 0.7, y + h - 3.3), w - 1.4, 2.6, boxstyle="round,pad=0.08,rounding_size=0.45", fc=ec, ec="none", zorder=2))
        ax.text(x + w / 2, y + h - 2.0, title, ha="center", va="center", fontsize=8.0, fontweight="bold", color="#FFFFFF", zorder=3)
        ax.text(x + 1.1, y + h - 4.3, body, ha="left", va="top", fontsize=fs, color=tc, fontname=font_name, linespacing=1.36, zorder=3)
        if tag:
            ax.text(x + w - 1.1, y + 0.7, tag, ha="right", va="bottom", fontsize=7.2, fontweight="bold", color=ec, zorder=3)

    ax.text(50, 42.9, "Qualitative Before/After Examples (Actual Generated Outputs)", ha="center", va="center", fontsize=11.0, fontweight="bold", color=COL_NAVY)

    if ko_raw and ko_h6:
        raw_txt = "\n".join(f"{t['speaker']}: {t['utterance'][:28]}…" for t in ko_raw["turns"][:4])
        picked = [ko_h6["turns"][0]]
        for ph in ("S1", "S2", "S3", "S4"):
            cand = next((t for t in ko_h6["turns"] if t["phase"].startswith(ph)), None)
            if cand and cand not in picked:
                picked.append(cand)
        full_txt = "\n".join(f"[{t['phase'][:2]}] {t['speaker']}: {t['utterance'][:24]}…" for t in picked[:5])
        card(0.8, 22.0, 47.8, 19.2, "#FEF2F2", COL_CORAL, "V2R-KO-04 (KR, Solar) | H0_Raw (Register Mismatch)", "#1E293B",
             raw_txt, font_name=CJK_KO, fs=7.3, tag=f"DetPass={ko_raw['final_audit']['pass']} (KO_REGISTER_MISMATCH)")
        h_lbl = ko_h6["harness_id"]
        card(51.4, 22.0, 47.8, 19.2, "#F0FDFA", COL_TEAL, f"V2R-KO-04 (KR, Solar) | {h_lbl} (Gated)", "#1E293B",
             full_txt, font_name=CJK_KO, fs=7.1,
             tag=f"DetPass={ko_h6['final_audit']['pass']}, VPIS={ko_h6['final_audit']['v2r'].get('v2r_phase_integrity_score',0):.2f}")

    if en_prof and en_full:
        card(0.8, 1.0, 47.8, 19.2, "#FFFBEB", COL_AMBER, "A-EN-F03 (US, Shift) | A2_ProfileOnly (Leaks 'Sam')", "#1E293B",
             wrap_lines(trunc(en_prof["final_reply"], 220), 56, 5), font_name="DejaVu Sans", fs=7.6,
             tag="Overtransfer: private nickname & casual tone")
        card(51.4, 1.0, 47.8, 19.2, "#EFF6FF", COL_BLUE, "A-EN-F03 (US, Shift) | A5_Full (Scope-Gated)", "#1E293B",
             wrap_lines(trunc(en_full["final_reply"], 255), 56, 5), font_name="DejaVu Sans", fs=7.6,
             tag=f"Scope={(en_full.get('scope_state') or {}).get('scope_compatibility','n/a')} (clean)")

    _save(fig, "fig5_case_studies")


def main() -> None:
    make_fig1_architecture()
    if SUMMARY_PATH.exists():
        data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
        make_fig2_synthesis_v2r(data)
        make_fig3_agent_runtime(data)
        make_fig4_model_harness_pareto(data)
    make_fig5_case_studies()
    print(f"Generated v2 figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
