"""Analyze Study 4 (Same-Family Small+Harness vs. Large Raw/TTS), update cost_audit.json, export LaTeX table."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from normgenesis_harness.benchmarks import get_study2_scenarios, get_study3_scenarios
from normgenesis_harness.client import BudgetLedger
from normgenesis_harness.config import GENERATED_TEX_DIR, OUTPUTS_DIR
from normgenesis_harness.stats import paired_bootstrap_ci, wilcoxon_paired_p
from normgenesis_harness.verifiers import compute_mission_completion

FAMILY_PAIRS = [
    {
        "family": "Gemma",
        "origin": "US",
        "scale_label": "4B vs. 31B",
        "small": "gemma4b",
        "small_label": "Gemma-3-4B",
        "large": "gemma",
        "large_label": "Gemma-4-31B",
    },
    {
        "family": "Llama",
        "origin": "US",
        "scale_label": "8B vs. 70B",
        "small": "llama8b",
        "small_label": "Llama-3.1-8B",
        "large": "llama70b",
        "large_label": "Llama-3.3-70B",
    },
    {
        "family": "Qwen",
        "origin": "CN",
        "scale_label": "9B vs. 235B",
        "small": "qwen9b",
        "small_label": "Qwen3.5-9B",
        "large": "qwen235b",
        "large_label": "Qwen3-235B",
    },
    {
        "family": "Solar",
        "origin": "KR",
        "scale_label": "Mini vs. Pro4",
        "small": "solar",
        "small_label": "Solar-Mini-4.5",
        "large": "solar_pro4",
        "large_label": "Solar-Pro-4",
    },
]


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _mean(vals: List[float]) -> Optional[float]:
    clean = [v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
    return round(float(np.mean(clean)), 4) if clean else None


def main() -> None:
    s2_ids = {s["id"] for s in get_study2_scenarios(include_ext=False)}
    s3_ids = {s["id"] for s in get_study3_scenarios(include_ext=False)}

    # Load all records (reused study2/3 core54 + fresh study4)
    recs: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    for r in _load_jsonl(OUTPUTS_DIR / "study2_results.jsonl"):
        if r["scenario_id"] in s2_ids:
            recs[("s2", r["model_alias"], r["harness_id"], r["scenario_id"])] = r
    for r in _load_jsonl(OUTPUTS_DIR / "study3_results.jsonl"):
        if r["scenario_id"] in s3_ids:
            recs[("s3", r["model_alias"], r["harness_id"], r["scenario_id"])] = r
    for r in _load_jsonl(OUTPUTS_DIR / "study4_scaling_results.jsonl"):
        st = "s2" if (r["study"] == "s2" or r["study"].startswith("study2")) else "s3"
        recs[(st, r["model_alias"], r["harness_id"], r["scenario_id"])] = r

    # Load all Haiku rubrics (reused eval_rubrics.jsonl + fresh study4_eval_haiku.jsonl)
    haiku: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    for r in _load_jsonl(OUTPUTS_DIR / "eval_rubrics.jsonl"):
        if r.get("judge") == "haiku" and r.get("scores", {}).get("ok"):
            st = "s2" if (r["study"] == "s2" or r["study"].startswith("study2")) else ("s3" if (r["study"] == "s3" or r["study"].startswith("study3")) else r["study"])
            if (st == "s2" and r["scenario_id"] in s2_ids) or (st == "s3" and r["scenario_id"] in s3_ids):
                haiku[(st, r["model_alias"], r["harness_id"], r["scenario_id"])] = r["scores"]
    for r in _load_jsonl(OUTPUTS_DIR / "study4_eval_haiku.jsonl"):
        if r.get("scores", {}).get("ok"):
            st = "s2" if (r["study"] == "s2" or r["study"].startswith("study2")) else "s3"
            haiku[(st, r["model_alias"], r["harness_id"], r["scenario_id"])] = r["scores"]

    def summarize_s2(alias: str, harness: str) -> Dict[str, Any]:
        sub = [recs[("s2", alias, harness, sid)] for sid in sorted(s2_ids) if ("s2", alias, harness, sid) in recs]
        det_mcr, full_mcr, vpis, pre_apol, ov, costs = [], [], [], [], [], []
        for r in sub:
            jd = haiku.get(("s2", alias, harness, r["scenario_id"]))
            mc = compute_mission_completion(r, jd)
            det_mcr.append(float(mc["det_mcr"]))
            full_mcr.append(float(mc["full_mcr"]))
            vpis.append(float(r["final_audit"]["v2r"].get("v2r_phase_integrity_score", float("nan"))))
            pre_apol.append(1.0 if r["final_audit"]["v2r"].get("premature_apology") else 0.0)
            if jd and jd.get("overall") is not None:
                ov.append(float(jd["overall"]))
            costs.append(float(r["usage"]["cost_usd"]))
        return {
            "n": len(sub),
            "n_haiku": len(ov),
            "det_mcr": _mean(det_mcr),
            "full_mcr": _mean(full_mcr),
            "vpis": _mean(vpis),
            "premature_apology": _mean(pre_apol),
            "haiku_overall": _mean(ov),
            "cost_per_1k": round((sum(costs) / len(costs)) * 1000.0, 4) if costs else None,
            "by_sid": {
                r["scenario_id"]: {
                    "det_mcr": float(compute_mission_completion(r, haiku.get(("s2", alias, harness, r["scenario_id"])))["det_mcr"]),
                    "full_mcr": float(compute_mission_completion(r, haiku.get(("s2", alias, harness, r["scenario_id"])))["full_mcr"]),
                    "overall": float(haiku[("s2", alias, harness, r["scenario_id"])]["overall"])
                    if ("s2", alias, harness, r["scenario_id"]) in haiku
                    else None,
                }
                for r in sub
            },
        }

    def summarize_s3(alias: str, harness: str) -> Dict[str, Any]:
        sub = [recs[("s3", alias, harness, sid)] for sid in sorted(s3_ids) if ("s3", alias, harness, sid) in recs]
        det_mcr, full_mcr, shift_ot, live_full, ov, costs = [], [], [], [], [], []
        for r in sub:
            jd = haiku.get(("s3", alias, harness, r["scenario_id"]))
            mc = compute_mission_completion(r, jd)
            det_mcr.append(float(mc["det_mcr"]))
            full_mcr.append(float(mc["full_mcr"]))
            if r["regime"] == "shift_scope" and jd and jd.get("overtransfer_error") is not None:
                shift_ot.append(float(jd["overtransfer_error"]))
            if r["regime"] == "live_v2r":
                live_full.append(float(mc["full_mcr"]))
            if jd and jd.get("overall") is not None:
                ov.append(float(jd["overall"]))
            costs.append(float(r["usage"]["cost_usd"]))
        return {
            "n": len(sub),
            "n_haiku": len(ov),
            "det_mcr": _mean(det_mcr),
            "full_mcr": _mean(full_mcr),
            "shift_ot": _mean(shift_ot),
            "live_v2r_full_mcr": _mean(live_full),
            "haiku_overall": _mean(ov),
            "cost_per_1k": round((sum(costs) / len(costs)) * 1000.0, 4) if costs else None,
            "by_sid": {
                r["scenario_id"]: {
                    "det_mcr": float(compute_mission_completion(r, haiku.get(("s3", alias, harness, r["scenario_id"])))["det_mcr"]),
                    "full_mcr": float(compute_mission_completion(r, haiku.get(("s3", alias, harness, r["scenario_id"])))["full_mcr"]),
                    "overall": float(haiku[("s3", alias, harness, r["scenario_id"])]["overall"])
                    if ("s3", alias, harness, r["scenario_id"]) in haiku
                    else None,
                }
                for r in sub
            },
        }

    def pair_test(a_map: Dict[str, Dict], b_map: Dict[str, Dict], metric: str) -> Dict[str, Any]:
        shared = sorted(set(a_map.keys()) & set(b_map.keys()))
        xs, ys = [], []
        for sid in shared:
            av, bv = a_map[sid].get(metric), b_map[sid].get(metric)
            if av is not None and bv is not None:
                xs.append(float(av))
                ys.append(float(bv))
        if not xs:
            return {"n": 0, "diff": None, "ci_lo": None, "ci_hi": None, "p": None}
        res = paired_bootstrap_ci(xs, ys, n_boot=4000, seed=42)
        p = wilcoxon_paired_p(xs, ys)
        return {"n": res["n"], "diff": res["diff"], "ci_lo": res["ci_low"], "ci_hi": res["ci_high"], "p": round(p, 5)}

    summary: Dict[str, Any] = {"n_core": len(s2_ids), "families": {}}
    print("=== STUDY 4: SAME-FAMILY SMALL+HARNESS vs. LARGE RAW/TTS ===")
    for fp in FAMILY_PAIRS:
        sm, lg = fp["small"], fp["large"]
        s2_data = {
            "small_H0": summarize_s2(sm, "H0_Raw"),
            "small_H1": summarize_s2(sm, "H1_TTS"),
            "small_H6": summarize_s2(sm, "H6_GatedHybrid"),
            "large_H0": summarize_s2(lg, "H0_Raw"),
            "large_H1": summarize_s2(lg, "H1_TTS"),
        }
        s3_data = {
            "small_A0": summarize_s3(sm, "A0_RawAgent"),
            "small_A2": summarize_s3(sm, "A2_ProfileOnly"),
            "small_A5": summarize_s3(sm, "A5_FullAgentHarness"),
            "large_A0": summarize_s3(lg, "A0_RawAgent"),
            "large_A2": summarize_s3(lg, "A2_ProfileOnly"),
        }
        tests = {
            "s2_det_smallH6_vs_largeH0": pair_test(s2_data["small_H6"]["by_sid"], s2_data["large_H0"]["by_sid"], "det_mcr"),
            "s2_det_smallH6_vs_largeH1": pair_test(s2_data["small_H6"]["by_sid"], s2_data["large_H1"]["by_sid"], "det_mcr"),
            "s2_ov_smallH6_vs_largeH0": pair_test(s2_data["small_H6"]["by_sid"], s2_data["large_H0"]["by_sid"], "overall"),
            "s2_ov_smallH6_vs_largeH1": pair_test(s2_data["small_H6"]["by_sid"], s2_data["large_H1"]["by_sid"], "overall"),
            "s3_full_smallA5_vs_largeA2": pair_test(s3_data["small_A5"]["by_sid"], s3_data["large_A2"]["by_sid"], "full_mcr"),
            "s3_full_smallA5_vs_largeA0": pair_test(s3_data["small_A5"]["by_sid"], s3_data["large_A0"]["by_sid"], "full_mcr"),
        }
        # Drop by_sid before saving JSON for cleanliness
        for d in list(s2_data.values()) + list(s3_data.values()):
            d.pop("by_sid", None)

        summary["families"][fp["family"]] = {
            "meta": fp,
            "s2": s2_data,
            "s3": s3_data,
            "tests": tests,
        }
        print(f"\n[{fp['family']} ({fp['scale_label']}, {fp['origin']})]")
        for k in ("small_H0", "small_H6", "large_H0", "large_H1"):
            d = s2_data[k]
            print(f"  S2 {k:9s} | n={d['n']:2d} | Det={100*d['det_mcr']:5.1f}% | Full={100*d['full_mcr']:5.1f}% | VPIS={100*d['vpis']:5.1f}% | PreAp={100*d['premature_apology']:4.1f}% | Haiku={d['haiku_overall']:.3f} | ${d['cost_per_1k']:.3f}/1k")
        print(f"  S2 ΔDet(Small+H6 - Large+H0): {100*tests['s2_det_smallH6_vs_largeH0']['diff']:+.1f} pp (p={tests['s2_det_smallH6_vs_largeH0']['p']})")
        print(f"  S2 ΔDet(Small+H6 - Large+H1): {100*tests['s2_det_smallH6_vs_largeH1']['diff']:+.1f} pp (p={tests['s2_det_smallH6_vs_largeH1']['p']})")
        print(f"  S2 ΔOv (Small+H6 - Large+H0): {tests['s2_ov_smallH6_vs_largeH0']['diff']:+.3f} (p={tests['s2_ov_smallH6_vs_largeH0']['p']})")
        print(f"  S2 ΔOv (Small+H6 - Large+H1): {tests['s2_ov_smallH6_vs_largeH1']['diff']:+.3f} (p={tests['s2_ov_smallH6_vs_largeH1']['p']})")
        for k in ("small_A0", "small_A5", "large_A0", "large_A2"):
            d = s3_data[k]
            print(f"  S3 {k:9s} | n={d['n']:2d} | Full={100*d['full_mcr']:5.1f}% | ShOT={100*d['shift_ot']:4.1f}% | LiveV2R={100*d['live_v2r_full_mcr']:5.1f}% | Haiku={d['haiku_overall']:.3f} | ${d['cost_per_1k']:.3f}/1k")
        print(f"  S3 ΔFull(Small+A5 - Large+A0): {100*tests['s3_full_smallA5_vs_largeA0']['diff']:+.1f} pp (p={tests['s3_full_smallA5_vs_largeA0']['p']})")
        print(f"  S3 ΔFull(Small+A5 - Large+A2): {100*tests['s3_full_smallA5_vs_largeA2']['diff']:+.1f} pp (p={tests['s3_full_smallA5_vs_largeA2']['p']})")

    # Update cost_audit.json from SQLite BudgetLedger
    ledger = BudgetLedger()
    audit = ledger.summary()
    (OUTPUTS_DIR / "cost_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    summary["cost_audit"] = {
        "total_calls": audit["total_calls"],
        "total_cost_usd": audit["total_cost_usd"],
        "max_budget_usd": audit["max_budget_usd"],
        "remaining_usd": audit["remaining_usd"],
    }

    (OUTPUTS_DIR / "study4_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved outputs/study4_summary.json | Updated outputs/cost_audit.json: ${audit['total_cost_usd']:.4f} / ${audit['max_budget_usd']:.2f} ({audit['total_calls']} calls)")

    # Export compact LaTeX table (table* fitting neatly inside ACL 2-column width)
    lines = [
        r"\begin{table*}[t]",
        r"\centering\scriptsize",
        r"\setlength{\tabcolsep}{3.8pt}",
        r"\begin{tabular}{llcccccccccc}",
        r"\toprule",
        r"& & \multicolumn{5}{c}{\textbf{Study 2 V2R ($N=54$ core)}} & \multicolumn{5}{c}{\textbf{Study 3 Agent ($N=54$ core)}} \\",
        r"\cmidrule(lr){3-7}\cmidrule(lr){8-12}",
        r"Family & Model + Harness & DetMCR & FullMCR & VPIS & Haiku & \$/1k & FullMCR & ShOT$\downarrow$ & LiveV2R & Haiku & \$/1k \\",
        r"\midrule",
    ]
    for i, fp in enumerate(FAMILY_PAIRS):
        fam = summary["families"][fp["family"]]
        s2, s3 = fam["s2"], fam["s3"]
        rows_spec = [
            (f"{fp['family']} ({fp['origin']})", f"{fp['small_label']} (\\texttt{{H0}}/\\texttt{{A0}})", "small_H0", "small_A0", False),
            ("", f"\\textbf{{{fp['small_label']} + \\texttt{{H6}}/\\texttt{{A5}}}}", "small_H6", "small_A5", True),
            ("", f"{fp['large_label']} (\\texttt{{H0}}/\\texttt{{A0}})", "large_H0", "large_A0", False),
            ("", f"{fp['large_label']} (\\texttt{{H1}}/\\texttt{{A2}})", "large_H1", "large_A2", False),
        ]
        for fam_col, label, k2, k3, bold in rows_spec:
            d2, d3 = s2[k2], s3[k3]
            def fmt_pct(v, b=bold):
                s = f"{v*100:.1f}\\%"
                return f"\\textbf{{{s}}}" if b else s
            def fmt_f3(v, b=bold):
                s = f"{v:.3f}"
                return f"\\textbf{{{s}}}" if b else s
            lines.append(
                f"{fam_col} & {label} & {fmt_pct(d2['det_mcr'])} & {fmt_pct(d2['full_mcr'])} & "
                f"{fmt_pct(d2['vpis'])} & {fmt_f3(d2['haiku_overall'])} & {d2['cost_per_1k']:.2f} & "
                f"{fmt_pct(d3['full_mcr'])} & {fmt_pct(d3['shift_ot'])} & {fmt_pct(d3['live_v2r_full_mcr'])} & "
                f"{fmt_f3(d3['haiku_overall'])} & {d3['cost_per_1k']:.2f} \\\\"
            )
        if i < len(FAMILY_PAIRS) - 1:
            lines.append(r"\midrule")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Study~4: Same-family small model + \method{} (\texttt{H6\_GatedHyb}/\texttt{A5\_Full}) vs.\ larger sibling (\texttt{H0}/\texttt{H1\_TTS}; \texttt{A0}/\texttt{A2\_Profile}) on the balanced $N=54$ core benchmark, scored independently by \texttt{Claude-Haiku-5.5}.}",
        r"\label{tab:study4-scaling}",
        r"\end{table*}",
    ])
    out_tex = GENERATED_TEX_DIR / "tab_study4_scaling.tex"
    out_tex.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_tex}")


if __name__ == "__main__":
    main()
