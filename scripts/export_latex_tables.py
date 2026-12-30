"""Export v2 publication-ready LaTeX tables into paper/generated/*.tex from analysis_summary.json."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "outputs" / "analysis_summary.json"
GEN_DIR = ROOT / "paper" / "generated"

H_TEX = {
    "H0_Raw": r"\texttt{H0\_Raw}",
    "H1_TTS": r"\texttt{H1\_TTS}",
    "H2_Contract": r"\texttt{H2\_Contract}",
    "H3_V2R_FSM": r"\texttt{H3\_V2R\_FSM}",
    "H4_DetVerify": r"\texttt{H4\_DetVerify}",
    "H5_Full": r"\texttt{H5\_Full}",
    "H6_GatedHybrid": r"\texttt{H6\_GatedHyb}",
    "A0_RawAgent": r"\texttt{A0\_Raw}",
    "A1_TTS_Agent": r"\texttt{A1\_TTS}",
    "A2_ProfileOnly": r"\texttt{A2\_Profile}",
    "A3_ScopeGated": r"\texttt{A3\_ScopeGate}",
    "A4_RegisterLock": r"\texttt{A4\_RegLock}",
    "A5_FullAgentHarness": r"\texttt{A5\_Full}",
}

M_TEX = {
    "solar": "Solar-Mini-4.5",
    "qwen": "Qwen4-35B-A3B",
    "gemma": "Gemma-4-31B",
    "deepseek": "DeepSeek-V4.1",
    "midm": "KT-Mi:dm-3.0-Pro",
}


def f(x, d=2):
    if x is None or x != x:
        return "--"
    return f"{float(x):.{d}f}"


def main() -> None:
    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    GEN_DIR.mkdir(parents=True, exist_ok=True)

    # Table 1: Study 1 Primary Ablation (with MCR & NRF & US/CN/KR)
    lines = [
        r"\begin{table*}[t]",
        r"\centering\small",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccccccc}",
        r"\toprule",
        r"Harness & Overall [95\% CI] & EN-US & ZH-CN & KO-KR & NRF & DetMCR & FullMCR & Adh./Viol.\ & RCR & Calls & \$/1k \\",
        r"\midrule",
    ]
    for h, r in data["study1"]["by_harness_primary"].items():
        ov = r["overall"]; bl = r["by_lang"]; mbt = r["mcr_by_type"]
        av = f"{f(mbt.get('adherence',{}).get('det',0)*100,0)}/{f(mbt.get('violation',{}).get('det',0)*100,0)}\\%"
        lines.append(
            f"{H_TEX[h]} & {f(ov['mean'],3)} [{f(ov['ci_low'],2)}, {f(ov['ci_high'],2)}] & "
            f"{f(bl['en']['overall'],2)} & {f(bl['zh']['overall'],2)} & {f(bl['ko']['overall'],2)} & "
            f"{f(r['nrf']['mean'],2)} & {f(r['det_mcr']['mean']*100,1)}\\% & {f(r['full_mcr']['mean']*100,1)}\\% & "
            f"{av} & {f(r['det_rcr']*100,1)}\\% & {f(r['avg_calls'],2)} & {f(r['cost_per_1k_usd'],2)} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\caption{Study~1 (EN-US, ZH-CN, and KO-KR adherence and violation synthesis; $N=108$ scenarios $\times$ 2 primary models per row). NRF is cultural norm grounding (1--5); DetMCR and FullMCR are deterministic and judge-verified Mission Completion Rates; Adh./Viol.\ shows per-type DetMCR (\%).}",
        r"\label{tab:study1-ablation}",
        r"\end{table*}",
    ]
    (GEN_DIR / "tab_study1.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Table 2: Study 2 V2R Primary Ablation
    lines = [
        r"\begin{table*}[t]",
        r"\centering\small",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccccccc}",
        r"\toprule",
        r"Harness & Overall [95\% CI] & EN-US & ZH-CN & KO-KR & NRF & Arc & VPIS & PreApol$\downarrow$ & DetMCR & FullMCR & RCR & \$/1k \\",
        r"\midrule",
    ]
    for h, r in data["study2"]["by_harness_primary"].items():
        ov = r["overall"]; bl = r["by_lang"]; ex = r["extra_rubrics"]
        vpis = r["vpis"]["mean"] if r["vpis"] else float("nan")
        pre = (r.get("premature_apology_rate") or 0.0) * 100
        lines.append(
            f"{H_TEX[h]} & {f(ov['mean'],3)} [{f(ov['ci_low'],2)}, {f(ov['ci_high'],2)}] & "
            f"{f(bl['en']['overall'],2)} & {f(bl['zh']['overall'],2)} & {f(bl['ko']['overall'],2)} & "
            f"{f(r['nrf']['mean'],2)} & {f(ex['v2r_arc_coherence'],2)} & "
            f"{f(vpis*100,1)}\\% & {f(pre,1)}\\% & "
            f"{f(r['det_mcr']['mean']*100,1)}\\% & {f(r['full_mcr']['mean']*100,1)}\\% & "
            f"{f(r['det_rcr']*100,1)}\\% & {f(r['cost_per_1k_usd'],2)} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\caption{Study~2 (EN-US, ZH-CN, and KO-KR V2R synthesis; $N=108$ scenarios $\times$ 2 primary models per row). \texttt{H6\_GatedHyb} integrates NormBank grounding, alternation-locked 5-phase FSM, and a mandatory $V_{\mathrm{det}}\!\to\!V_{\mathrm{sem}}\!\to\!V_{\mathrm{det}}$ post-gate.}",
        r"\label{tab:study2-v2r}",
        r"\end{table*}",
    ]
    (GEN_DIR / "tab_study2.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Table 3: Study 3 Online Agent Regimes + NRA -> NRF
    lines = [
        r"\begin{table*}[t]",
        r"\centering\small",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccccccc}",
        r"\toprule",
        r"Agent Harness & Overall [95\% CI] & Same & Shift & Shift OT$\downarrow$ & Live V2R & V2R Rec. & DetMCR & FullMCR & NRA & $\Delta_{\text{R2R}}$ & \$/1k \\",
        r"\midrule",
    ]
    for h, r in data["study3"]["by_harness_primary"].items():
        ov = r["overall"]; br = r["by_regime"]
        rec_v = br["live_v2r"]["v2r_recovery"]["mean"] if br["live_v2r"].get("v2r_recovery") else float("nan")
        nra_s = f"{f(r['nra']*100,1)}\\%" if r.get("nra") is not None else "--"
        gap_s = f"{r['delta_r2r']*100:+.1f}pp" if r.get("delta_r2r") is not None else "--"
        lines.append(
            f"{H_TEX[h]} & {f(ov['mean'],3)} [{f(ov['ci_low'],2)}, {f(ov['ci_high'],2)}] & "
            f"{f(br['same_scope']['overall']['mean'],2)} & {f(br['shift_scope']['overall']['mean'],2)} & "
            f"{f(br['shift_scope']['overtransfer_rate']['mean']*100,1)}\\% & "
            f"{f(br['live_v2r']['overall']['mean'],2)} & {f(rec_v,2)} & "
            f"{f(r['det_mcr']['mean']*100,1)}\\% & {f(r['full_mcr']['mean']*100,1)}\\% & "
            f"{nra_s} & {gap_s} & {f(r['cost_per_1k_usd'],2)} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\caption{Study~3 (Online runtime norm-adaptive agent across EN-US, ZH-CN, and KO-KR; $N=108$ scenarios $\times$ 2 primary models per row). Shift OT is binary overtransfer rate ($\downarrow$); NRA is explicit Norm Recognition Accuracy; $\Delta_{\text{R2R}}=\text{NRA}-\text{NRF}$ measures the recognition-to-realization gap.}",
        r"\label{tab:study3-agent}",
        r"\end{table*}",
    ]
    (GEN_DIR / "tab_study3.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Table 4: Balanced 4x4 Two-Way ANOVA (resized to fit columnwidth with zero overfull!)
    lines = [
        r"\begin{table}[t]",
        r"\centering\small",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Study / Metric & $\eta^2_{\text{Harn}}$ & $\eta^2_{\text{Mod}}$ & $\eta^2_{\text{H}\times\text{M}}$ & H/M & $p_{\text{Harn}}$ \\",
        r"\midrule",
    ]
    for label, obj in [
        ("S1 Overall", data["study1"]["anova_overall"]),
        ("S1 FullMCR", data["study1"]["anova_full_mcr"]),
        ("S2 V2R Overall", data["study2"]["anova_overall"]),
        ("S2 V2R FullMCR", data["study2"]["anova_full_mcr"]),
        ("S2 VPIS (det.)", data["study2"]["anova_vpis"]),
        ("S3 Agent Overall", data["study3"]["anova_overall"]),
        ("S3 FullMCR", data["study3"]["anova_full_mcr"]),
    ]:
        if not obj:
            continue
        p_str = "$<10^{-4}$" if obj.get("p_harness", 1.0) < 1e-4 else f(obj.get("p_harness"), 4)
        lines.append(
            f"{label} & {f(obj.get('eta_sq_harness'),3)} & {f(obj.get('eta_sq_model'),3)} & "
            f"{f(obj.get('eta_sq_interaction'),3)} & {f(obj.get('harness_to_model_ratio'),2)}$\\times$ & {p_str} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\caption{Two-Way ANOVA variance decomposition ($\eta^2$) across balanced 4-model $\times$ 4-harness (S1/S2: \texttt{H0,H1,H5,H6}) and 4-model $\times$ 3-harness (S3: \texttt{A0,A1,A5}) 108-scenario grids.}",
        r"\label{tab:anova}",
        r"\end{table}",
    ]
    (GEN_DIR / "tab_anova.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Table 5: 5-Model Cross-Family Generalization Matrix (including KT Mi:dm 3.0 Pro!)
    lines = [
        r"\begin{table*}[t]",
        r"\centering\small",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccccccccc}",
        r"\toprule",
        r" & \multicolumn{4}{c}{Study 1 DetMCR (\%)} & \multicolumn{4}{c}{Study 2 V2R DetMCR (\%)} & \multicolumn{2}{c}{S2 VPIS (\%)} & \multicolumn{3}{c}{S3 Shift OT$\downarrow$ (\%)} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-11}\cmidrule(lr){12-14}",
        r"Generator Model & \texttt{H0} & \texttt{H1} & \texttt{H5} & \texttt{H6} & \texttt{H0} & \texttt{H1} & \texttt{H5} & \texttt{H6} & \texttt{H0} & \texttt{H6} & \texttt{A0} & \texttt{A1} & \texttt{A5} \\",
        r"\midrule",
    ]
    for m in ("solar", "qwen", "gemma", "deepseek", "midm"):
        g1 = data["study1"]["grid_models"].get(m, {})
        g2 = data["study2"]["grid_models"].get(m, {})
        g3 = data["study3"]["grid_models"].get(m, {})
        row_s = [M_TEX[m] + ("$^*$" if m == "midm" else "")]
        for h in ("H0_Raw", "H1_TTS", "H5_Full", "H6_GatedHybrid"):
            row_s.append(f"{f(g1[h]['det_mcr']*100,1)}\\%" if h in g1 else "--")
        for h in ("H0_Raw", "H1_TTS", "H5_Full", "H6_GatedHybrid"):
            row_s.append(f"{f(g2[h]['det_mcr']*100,1)}\\%" if h in g2 else "--")
        for h in ("H0_Raw", "H6_GatedHybrid"):
            row_s.append(f"{f(g2[h]['vpis']*100,1)}\\%" if (h in g2 and g2[h].get("vpis") is not None) else "--")
        for h in ("A0_RawAgent", "A1_TTS_Agent", "A5_FullAgentHarness"):
            row_s.append(f"{f(g3[h]['shift_overtransfer']*100,1)}\\%" if h in g3 else "--")
        lines.append(" & ".join(row_s) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\caption{Cross-model generalization across 5 distinct model families spanning Korea, China, and the U.S. ($^*$\texttt{KT-Mi:dm-3.0-Pro} evaluated on the balanced 36/54/54 core subsets.)}",
        r"\label{tab:crossmodel}",
        r"\end{table*}",
    ]
    (GEN_DIR / "tab_crossmodel.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Table 6: Paired Ablation Contrasts
    lines = [
        r"\begin{table}[h]",
        r"\centering\scriptsize",
        r"\setlength{\tabcolsep}{2.0pt}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{llcc}",
        r"\toprule",
        r"Study & Contrast & $\Delta$ [95\% CI] & $p_{\text{Holm}}$ \\",
        r"\midrule",
    ]
    for st_name, st_key in [("S1", "study1"), ("S2", "study2"), ("S3", "study3")]:
        for c in data[st_key]["paired_contrasts_primary"]:
            p_s = "$<10^{-4}$" if c["p_holm"] < 1e-4 else f(c["p_holm"], 4)
            lines.append(
                f"{st_name} & {H_TEX[c['left']]} $-$ {H_TEX[c['right']]} & "
                f"{c['diff']:+.3f} [{c['ci_low']:+.2f}, {c['ci_high']:+.2f}] & {p_s} \\\\"
            )
    lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\caption{Paired bootstrap 95\% CIs and Holm--Bonferroni-adjusted Wilcoxon signed-rank tests across ablation contrasts on primary models ($N=108$ scenarios/study).}",
        r"\label{tab:paired-tests}",
        r"\end{table}",
    ]
    (GEN_DIR / "tab_paired_tests.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Table 7: Order-Swapped Pairwise Head-to-Head Summary
    lines = [
        r"\begin{table*}[t]",
        r"\centering\scriptsize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lllcccc}",
        r"\toprule",
        r"Study & Model & Contrast & Judge & Flip\% & Cons.\ Win & All-Order Win [95\% CI] \\",
        r"\midrule",
    ]
    for row in data["pairwise_contrasts"]:
        left, right = row["contrast"].split("_vs_")
        ao = row["win_rate_all_order"]
        lines.append(
            f"{row['study'].upper()} & {M_TEX[row['model_alias']]} & "
            f"{H_TEX.get(left, left)}" + r" vs.\ " + f"{H_TEX.get(right, right)} & "
            f"{row['judge'].replace('_', '-')} & {f(row['flip_rate']*100,1)}\\% & "
            f"{f(row['win_rate_consistent'],3)} & {f(ao['mean'],3)} [{f(ao['ci_low'],2)}, {f(ao['ci_high'],2)}] \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\caption{Order-swapped pairwise head-to-head audits across OpenRouter judges (\texttt{nemotron}, \texttt{haiku}) and Direct Google Gemini (\texttt{gemini-direct}, \$0 API cost).}",
        r"\label{tab:pairwise}",
        r"\end{table*}",
    ]
    (GEN_DIR / "tab_pairwise.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Table 8: Multi-Judge Reliability (raw & z-score calibrated alpha)
    lines = [
        r"\begin{table}[t]",
        r"\centering\small",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lrcccc}",
        r"\toprule",
        r"Judge Pair & $n$ & Spearman $\rho$ & Raw $\alpha$ & $z$-Cal.\ $\alpha$ & OT $\kappa$ \\",
        r"\midrule",
    ]
    for jp in data["judge_pair_reliability"]:
        ka = jp["judge_a"].replace("_", "-")
        kb = jp["judge_b"].replace("_", "-")
        kot = f(jp["kappa_overtransfer"], 3) if jp["kappa_overtransfer"] is not None else "--"
        lines.append(
            f"{ka}" + r" vs.\ " + f"{kb} & {jp['n_shared']} & {f(jp['spearman_rho'],3)} & {f(jp['alpha_raw'],3)} & {f(jp['alpha_z_calibrated'],3)} & {kot} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\caption{Three-family cross-judge reliability audit showing raw vs.\ $z$-score-calibrated Krippendorff's $\alpha$, Spearman $\rho$, and binary overtransfer Cohen's $\kappa$.}",
        r"\label{tab:judge-rel}",
        r"\end{table}",
    ]
    (GEN_DIR / "tab_judge_rel.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Exported 8 v2 LaTeX tables to {GEN_DIR}")


if __name__ == "__main__":
    main()
