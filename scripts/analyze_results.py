"""Tier-3 v2 statistical analysis across Studies 1, 2, and 3 (7,218 outputs, 5 models, 3+ judges).

Adds:
- Per-type Mission Completion Rate (MCR): Adherence, Violation, V2R, Same-Scope, Shift-Scope, Live-V2R
- Norm Grounding Metrics: NormBank coverage, Runtime Norm Recognition Accuracy (NRA),
  Norm Realization Fidelity (NRF), and Recognition-to-Realization Gap (Delta_R2R)
- External judge integration (Direct Gemini + any Codex/Muse files merged via merge_external_judges.py)
- Z-score calibrated Krippendorff's alpha alongside raw alpha, Spearman rho, and order-flip rates
- 5-model cross-family tables & 4x4 balanced Two-Way ANOVA eta^2
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from normgenesis_harness.client import BudgetLedger
from normgenesis_harness.config import (
    AGENT_HARNESSES,
    ANCHOR_AGENT_HARNESSES,
    ANCHOR_SYNTH_HARNESSES,
    GENERATOR_MODELS,
    JUDGE_MODELS,
    OUTPUTS_DIR,
    PRIMARY_MODELS,
    SYNTH_HARNESSES,
)
from normgenesis_harness.normbank import normalize_category
from normgenesis_harness.stats import (
    cohen_kappa,
    holm_bonferroni,
    krippendorff_alpha_ordinal,
    paired_bootstrap_ci,
    single_bootstrap_ci,
    spearman_corr,
    two_way_anova_eta_sq,
    wilcoxon_paired_p,
)
from normgenesis_harness.verifiers import compute_mission_completion


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _mean(vals: List[float]) -> float:
    clean = [v for v in vals if v is not None and math.isfinite(v)]
    return round(float(np.mean(clean)), 4) if clean else float("nan")


def main() -> None:
    s1 = _load_jsonl(OUTPUTS_DIR / "study1_results.jsonl")
    s2 = _load_jsonl(OUTPUTS_DIR / "study2_results.jsonl")
    s3 = _load_jsonl(OUTPUTS_DIR / "study3_results.jsonl")
    rubrics = _load_jsonl(OUTPUTS_DIR / "eval_rubrics.jsonl") + _load_jsonl(OUTPUTS_DIR / "eval_external_rubrics.jsonl")
    pairwise = _load_jsonl(OUTPUTS_DIR / "eval_pairwise.jsonl") + _load_jsonl(OUTPUTS_DIR / "eval_external_pairwise.jsonl")

    all_judges = sorted({r["judge"] for r in rubrics if r.get("scores", {}).get("ok")})
    api_judges = [j for j in list(JUDGE_MODELS.keys()) if j in all_judges]
    ext_judges = [j for j in all_judges if j not in api_judges]

    # Index rubric scores by (study, model_alias, harness_id, scenario_id, judge)
    rub_idx: Dict[Tuple[str, str, str, str, str], Dict[str, Any]] = {}
    for row in rubrics:
        if row.get("scores", {}).get("ok"):
            rub_idx[(row["study"], row["model_alias"], row["harness_id"], row["scenario_id"], row["judge"])] = row["scores"]

    def avg_judge_dict(study: str, m: str, h: str, sid: str, use_judges=None) -> Dict[str, Any]:
        js = use_judges if use_judges is not None else all_judges
        dicts = [rub_idx[(study, m, h, sid, j)] for j in js if (study, m, h, sid, j) in rub_idx]
        if not dicts:
            return {}
        out: Dict[str, Any] = {}
        keys = set().union(*[d.keys() for d in dicts])
        for k in keys:
            if k == "ok":
                continue
            vals = [float(d[k]) for d in dicts if d.get(k) is not None and math.isfinite(float(d[k]))]
            if vals:
                out[k] = float(np.mean(vals))
        return out

    def avg_score(study: str, m: str, h: str, sid: str, key: str = "overall", use_judges=None) -> float:
        js = use_judges if use_judges is not None else api_judges or all_judges
        vals = [
            float(rub_idx[(study, m, h, sid, j)][key])
            for j in js
            if (study, m, h, sid, j) in rub_idx and rub_idx[(study, m, h, sid, j)].get(key) is not None
        ]
        return float(np.mean(vals)) if vals else float("nan")

    def summarize_synth(study_key: str, records: List[Dict[str, Any]], harnesses: List[str]) -> Dict[str, Any]:
        by_harness_primary = {}
        for h in harnesses:
            sub = [r for r in records if r["model_alias"] in PRIMARY_MODELS and r["harness_id"] == h]
            if not sub:
                continue
            overalls = [avg_score(study_key, r["model_alias"], h, r["scenario_id"], "overall") for r in sub]
            regs = [avg_score(study_key, r["model_alias"], h, r["scenario_id"], "register_fit") for r in sub]
            nats = [avg_score(study_key, r["model_alias"], h, r["scenario_id"], "naturalness") for r in sub]
            nrfs = [
                avg_score(study_key, r["model_alias"], h, r["scenario_id"], "cultural_norm_grounding")
                for r in sub
            ]
            det_pass = [1.0 if r["final_audit"]["pass"] else 0.0 for r in sub]
            det_rcr = [float(r["final_audit"]["register_compliance"]) for r in sub]
            det_alt = [1.0 if r["final_audit"].get("alternation_ok", True) else 0.0 for r in sub]
            det_script = [1.0 if r["final_audit"]["script_ok"] else 0.0 for r in sub]
            det_anti = [1.0 if r["final_audit"]["anti_cliche_ok"] else 0.0 for r in sub]
            det_d2 = [float(r["final_audit"]["distinct_2"]) for r in sub]
            vpis = [float(r["final_audit"]["v2r"].get("v2r_phase_integrity_score", float("nan"))) for r in sub] if study_key == "s2" else []
            pre_apol = [1.0 if r["final_audit"]["v2r"].get("premature_apology") else 0.0 for r in sub] if study_key == "s2" else []
            post_r = [float(r["final_audit"]["v2r"].get("post_repair_register_compliance", float("nan"))) for r in sub] if study_key == "s2" else []

            # Mission Completion Rate (MCR) overall and by interaction_type
            mcr_det_all, mcr_full_all = [], []
            mcr_by_type: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: {"det": [], "full": []})
            for r in sub:
                jd = avg_judge_dict(study_key, r["model_alias"], h, r["scenario_id"], use_judges=api_judges or all_judges)
                mc = compute_mission_completion(r, jd if jd else None)
                mcr_det_all.append(float(mc["det_mcr"]))
                mcr_full_all.append(float(mc["full_mcr"]))
                mcr_by_type[mc["task_type"]]["det"].append(float(mc["det_mcr"]))
                mcr_by_type[mc["task_type"]]["full"].append(float(mc["full_mcr"]))

            by_lang = {}
            for lang in ("en", "zh", "ko"):
                sl = [r for r in sub if r["lang"] == lang]
                sl_det_mcr, sl_full_mcr = [], []
                for r in sl:
                    jd = avg_judge_dict(study_key, r["model_alias"], h, r["scenario_id"], use_judges=api_judges or all_judges)
                    mc = compute_mission_completion(r, jd if jd else None)
                    sl_det_mcr.append(float(mc["det_mcr"]))
                    sl_full_mcr.append(float(mc["full_mcr"]))
                by_lang[lang] = {
                    "n": len(sl),
                    "overall": _mean([avg_score(study_key, r["model_alias"], h, r["scenario_id"], "overall") for r in sl]),
                    "nrf": _mean([avg_score(study_key, r["model_alias"], h, r["scenario_id"], "cultural_norm_grounding") for r in sl]),
                    "register_fit": _mean([avg_score(study_key, r["model_alias"], h, r["scenario_id"], "register_fit") for r in sl]),
                    "det_rcr": _mean([float(r["final_audit"]["register_compliance"]) for r in sl]),
                    "det_pass": _mean([1.0 if r["final_audit"]["pass"] else 0.0 for r in sl]),
                    "det_mcr": _mean(sl_det_mcr),
                    "full_mcr": _mean(sl_full_mcr),
                    "vpis": _mean([float(r["final_audit"]["v2r"].get("v2r_phase_integrity_score", float("nan"))) for r in sl]) if study_key == "s2" else None,
                }

            costs = [float(r["usage"]["cost_usd"]) for r in sub]
            calls = [int(r["usage"]["api_calls"]) for r in sub]
            init_sub = [r for r in sub if r.get("initial_audit") is not None]
            extra = {}
            if study_key == "s2":
                for k in ("violation_realism", "friction_recognition", "repair_appropriateness", "v2r_arc_coherence"):
                    extra[k] = _mean([avg_score(study_key, r["model_alias"], h, r["scenario_id"], k) for r in sub])
            else:
                for k in ("norm_fidelity", "cultural_pragmatics"):
                    extra[k] = _mean([avg_score(study_key, r["model_alias"], h, r["scenario_id"], k) for r in sub])

            by_harness_primary[h] = {
                "n": len(sub),
                "overall": single_bootstrap_ci(overalls),
                "nrf": single_bootstrap_ci(nrfs),
                "register_fit": _mean(regs),
                "naturalness": _mean(nats),
                "det_pass": _mean(det_pass),
                "det_rcr": _mean(det_rcr),
                "det_alt_ok": _mean(det_alt),
                "det_script": _mean(det_script),
                "det_anti_cliche": _mean(det_anti),
                "distinct_2": _mean(det_d2),
                "det_mcr": single_bootstrap_ci(mcr_det_all),
                "full_mcr": single_bootstrap_ci(mcr_full_all),
                "mcr_by_type": {t: {"det": _mean(d["det"]), "full": _mean(d["full"]), "n": len(d["det"])} for t, d in mcr_by_type.items()},
                "vpis": single_bootstrap_ci(vpis) if vpis else None,
                "premature_apology_rate": _mean(pre_apol) if pre_apol else None,
                "post_repair_rcr": _mean(post_r) if post_r else None,
                "extra_rubrics": extra,
                "by_lang": by_lang,
                "avg_calls": _mean(calls),
                "cost_per_1k_usd": round((sum(costs) / len(costs)) * 1000.0, 4) if costs else 0.0,
                "total_cost_usd": round(sum(costs), 6),
                "avg_repair_rounds": _mean([int(r.get("repair_rounds", 0)) for r in sub]),
                "det_catch_rate": round(sum(1 for r in sub if r.get("det_caught")) / len(sub), 4),
                "sem_catch_rate": round(sum(1 for r in sub if r.get("sem_caught")) / len(sub), 4),
                "post_gate_rate": round(sum(1 for r in sub if r.get("post_gate_triggered")) / len(sub), 4),
                "initial_det_pass": _mean([1.0 if r["initial_audit"]["pass"] else 0.0 for r in init_sub]) if init_sub else None,
                "final_det_pass_repaired": _mean([1.0 if r["final_audit"]["pass"] else 0.0 for r in init_sub]) if init_sub else None,
            }

        # 5-model cross-family table + balanced 4x4 ANOVA (solar, qwen, gemma, deepseek x 4 anchors)
        grid_cells = {}
        anova_vals, anova_m, anova_h = [], [], []
        anova_mcr_vals, anova_mcr_m, anova_mcr_h = [], [], []
        anova_vpis_vals, anova_vpis_m, anova_vpis_h = [], [], []
        for m in list(GENERATOR_MODELS.keys()):
            grid_cells[m] = {}
            for h in ANCHOR_SYNTH_HARNESSES:
                sub = [r for r in records if r["model_alias"] == m and r["harness_id"] == h]
                if not sub:
                    continue
                ov = [avg_score(study_key, m, h, r["scenario_id"], "overall") for r in sub]
                nrf = [avg_score(study_key, m, h, r["scenario_id"], "cultural_norm_grounding") for r in sub]
                rcr = [float(r["final_audit"]["register_compliance"]) for r in sub]
                dp = [1.0 if r["final_audit"]["pass"] else 0.0 for r in sub]
                dmcr = [float(compute_mission_completion(r, None)["det_mcr"]) for r in sub]
                fmcr = [float(compute_mission_completion(r, avg_judge_dict(study_key, m, h, r["scenario_id"], api_judges or all_judges) or None)["full_mcr"]) for r in sub]
                vp = [float(r["final_audit"]["v2r"].get("v2r_phase_integrity_score", float("nan"))) for r in sub] if study_key == "s2" else []
                costs = [float(r["usage"]["cost_usd"]) for r in sub]
                grid_cells[m][h] = {
                    "n": len(sub),
                    "overall": _mean(ov),
                    "nrf": _mean(nrf),
                    "det_rcr": _mean(rcr),
                    "det_pass": _mean(dp),
                    "det_mcr": _mean(dmcr),
                    "full_mcr": _mean(fmcr),
                    "vpis": _mean(vp) if vp else None,
                    "cost_per_1k_usd": round((sum(costs) / len(costs)) * 1000.0, 4) if costs else 0.0,
                }
                if m != "midm":  # balanced 4-model x 4-harness 108-scenario ANOVA
                    for val in ov:
                        if math.isfinite(val):
                            anova_vals.append(val); anova_m.append(m); anova_h.append(h)
                    for val in fmcr:
                        if math.isfinite(val):
                            anova_mcr_vals.append(val); anova_mcr_m.append(m); anova_mcr_h.append(h)
                    if study_key == "s2":
                        for val in vp:
                            if math.isfinite(val):
                                anova_vpis_vals.append(val); anova_vpis_m.append(m); anova_vpis_h.append(h)

        # Paired contrasts on primary models
        idx_map = {(r["model_alias"], r["harness_id"], r["scenario_id"]): r for r in records if r["model_alias"] in PRIMARY_MODELS}
        scen_keys = sorted({(r["model_alias"], r["scenario_id"]) for r in records if r["model_alias"] in PRIMARY_MODELS})
        contrasts_def = [
            ("H6_GatedHybrid", "H0_Raw"),
            ("H6_GatedHybrid", "H1_TTS"),
            ("H6_GatedHybrid", "H4_DetVerify"),
            ("H6_GatedHybrid", "H5_Full"),
            ("H5_Full", "H4_DetVerify"),
            ("H2_Contract", "H0_Raw"),
        ]
        contrast_rows, raw_ps = [], []
        for hl, hr in contrasts_def:
            va, vb = [], []
            for m, sid in scen_keys:
                if (m, hl, sid) in idx_map and (m, hr, sid) in idx_map:
                    va.append(avg_score(study_key, m, hl, sid, "overall"))
                    vb.append(avg_score(study_key, m, hr, sid, "overall"))
            ci = paired_bootstrap_ci(va, vb, seed=42)
            p = wilcoxon_paired_p(va, vb)
            raw_ps.append(p)
            contrast_rows.append({"left": hl, "right": hr, **ci, "p_raw": round(p, 6)})
        for row, ap in zip(contrast_rows, holm_bonferroni(raw_ps)):
            row["p_holm"] = ap

        return {
            "total_records": len(records),
            "by_harness_primary": by_harness_primary,
            "grid_models": grid_cells,
            "anova_overall": two_way_anova_eta_sq(anova_vals, anova_m, anova_h) if anova_vals else {},
            "anova_full_mcr": two_way_anova_eta_sq(anova_mcr_vals, anova_mcr_m, anova_mcr_h) if anova_mcr_vals else {},
            "anova_vpis": two_way_anova_eta_sq(anova_vpis_vals, anova_vpis_m, anova_vpis_h) if anova_vpis_vals else {},
            "paired_contrasts_primary": contrast_rows,
        }

    def summarize_study3(records: List[Dict[str, Any]]) -> Dict[str, Any]:
        by_harness_primary = {}
        for h in AGENT_HARNESSES:
            sub = [r for r in records if r["model_alias"] in PRIMARY_MODELS and r["harness_id"] == h]
            if not sub:
                continue
            by_regime = {}
            mcr_det_all, mcr_full_all = [], []
            nra_all, nrf_all = [], []
            for reg in ("same_scope", "shift_scope", "live_v2r"):
                sr = [r for r in sub if r["regime"] == reg]
                ov = [avg_score("s3", r["model_alias"], h, r["scenario_id"], "overall") for r in sr]
                sa = [avg_score("s3", r["model_alias"], h, r["scenario_id"], "scope_adherence") for r in sr]
                ni = [avg_score("s3", r["model_alias"], h, r["scenario_id"], "norm_inference") for r in sr]
                rf = [avg_score("s3", r["model_alias"], h, r["scenario_id"], "register_fit") for r in sr]
                ot = [avg_score("s3", r["model_alias"], h, r["scenario_id"], "overtransfer_error") for r in sr]
                vr = [avg_score("s3", r["model_alias"], h, r["scenario_id"], "v2r_recovery_quality") for r in sr] if reg == "live_v2r" else []
                det_reg = [1.0 if r["final_audit"].get("register_ok", False) else 0.0 for r in sr]
                rm_det, rm_full = [], []
                rnra = []
                for r in sr:
                    jd = avg_judge_dict("s3", r["model_alias"], h, r["scenario_id"], use_judges=api_judges or all_judges)
                    mc = compute_mission_completion(r, jd if jd else None)
                    rm_det.append(float(mc["det_mcr"])); rm_full.append(float(mc["full_mcr"]))
                    mcr_det_all.append(float(mc["det_mcr"])); mcr_full_all.append(float(mc["full_mcr"]))
                    # NRA: predicted norm category vs gold_norm_category (for scope-gated harnesses)
                    st = r.get("scope_state") or {}
                    pred_cat = st.get("induced_norm_category")
                    if pred_cat:
                        ok_cat = 1.0 if normalize_category(str(pred_cat)) == normalize_category(str(r.get("gold_norm_category", ""))) else 0.0
                        rnra.append(ok_cat); nra_all.append(ok_cat)
                    if jd.get("scope_adherence") is not None:
                        nrf_all.append(1.0 if float(jd["scope_adherence"]) >= 4.0 and int(jd.get("overtransfer_error", 0)) == 0 else 0.0)
                by_lang = {}
                for lang in ("en", "zh", "ko"):
                    srl = [r for r in sr if r["lang"] == lang]
                    sl_fmcr = []
                    for r in srl:
                        jd = avg_judge_dict("s3", r["model_alias"], h, r["scenario_id"], use_judges=api_judges or all_judges)
                        sl_fmcr.append(float(compute_mission_completion(r, jd if jd else None)["full_mcr"]))
                    by_lang[lang] = {
                        "n": len(srl),
                        "overall": _mean([avg_score("s3", r["model_alias"], h, r["scenario_id"], "overall") for r in srl]),
                        "overtransfer": _mean([avg_score("s3", r["model_alias"], h, r["scenario_id"], "overtransfer_error") for r in srl]),
                        "scope_adherence": _mean([avg_score("s3", r["model_alias"], h, r["scenario_id"], "scope_adherence") for r in srl]),
                        "full_mcr": _mean(sl_fmcr),
                        "v2r_recovery": _mean([avg_score("s3", r["model_alias"], h, r["scenario_id"], "v2r_recovery_quality") for r in srl]) if reg == "live_v2r" else None,
                    }
                by_regime[reg] = {
                    "n": len(sr),
                    "overall": single_bootstrap_ci(ov),
                    "scope_adherence": _mean(sa),
                    "norm_inference": _mean(ni),
                    "register_fit": _mean(rf),
                    "overtransfer_rate": single_bootstrap_ci(ot),
                    "v2r_recovery": single_bootstrap_ci(vr) if vr else None,
                    "det_register_ok": _mean(det_reg),
                    "det_mcr": _mean(rm_det),
                    "full_mcr": single_bootstrap_ci(rm_full),
                    "nra": _mean(rnra) if rnra else None,
                    "by_lang": by_lang,
                }
            # Preserve/override accuracy for scope-gated harnesses
            s_same = [r for r in sub if r["regime"] == "same_scope"]
            s_shift = [r for r in sub if r["regime"] == "shift_scope"]
            preserve_acc = _mean([1.0 if (r.get("scope_state") or {}).get("scope_compatibility") == "preserve" else 0.0 for r in s_same]) if h in ("A3_ScopeGated", "A4_RegisterLock", "A5_FullAgentHarness") else None
            override_acc = _mean([1.0 if (r.get("scope_state") or {}).get("scope_compatibility") == "override_due_to_shift" else 0.0 for r in s_shift]) if h in ("A3_ScopeGated", "A4_RegisterLock", "A5_FullAgentHarness") else None

            nra_mean = _mean(nra_all) if nra_all else None
            nrf_mean = _mean(nrf_all) if nrf_all else None
            gap_r2r = round(nra_mean - nrf_mean, 4) if (nra_mean is not None and math.isfinite(nra_mean) and nrf_mean is not None and math.isfinite(nrf_mean)) else None

            costs = [float(r["usage"]["cost_usd"]) for r in sub]
            by_harness_primary[h] = {
                "n": len(sub),
                "overall": single_bootstrap_ci([avg_score("s3", r["model_alias"], h, r["scenario_id"], "overall") for r in sub]),
                "overtransfer_rate": single_bootstrap_ci([avg_score("s3", r["model_alias"], h, r["scenario_id"], "overtransfer_error") for r in sub]),
                "det_register_ok": _mean([1.0 if r["final_audit"].get("register_ok", False) else 0.0 for r in sub]),
                "det_mcr": single_bootstrap_ci(mcr_det_all),
                "full_mcr": single_bootstrap_ci(mcr_full_all),
                "nra": nra_mean,
                "nrf_rate": nrf_mean,
                "delta_r2r": gap_r2r,
                "preserve_acc": preserve_acc,
                "override_acc": override_acc,
                "by_regime": by_regime,
                "avg_calls": _mean([int(r["usage"]["api_calls"]) for r in sub]),
                "cost_per_1k_usd": round((sum(costs) / len(costs)) * 1000.0, 4) if costs else 0.0,
                "total_cost_usd": round(sum(costs), 6),
                "det_catch_rate": round(sum(1 for r in sub if r.get("det_caught")) / len(sub), 4),
                "reg_repair_rate": round(sum(1 for r in sub if r.get("reg_repaired")) / len(sub), 4),
            }

        grid_cells = {}
        anova_vals, anova_m, anova_h = [], [], []
        anova_sh_vals, anova_sh_m, anova_sh_h = [], [], []
        anova_mcr_vals, anova_mcr_m, anova_mcr_h = [], [], []
        for m in list(GENERATOR_MODELS.keys()):
            grid_cells[m] = {}
            for h in ANCHOR_AGENT_HARNESSES:
                sub = [r for r in records if r["model_alias"] == m and r["harness_id"] == h]
                if not sub:
                    continue
                ov = [avg_score("s3", m, h, r["scenario_id"], "overall") for r in sub]
                sh = [r for r in sub if r["regime"] == "shift_scope"]
                sh_ot = [avg_score("s3", m, h, r["scenario_id"], "overtransfer_error") for r in sh]
                lv = [r for r in sub if r["regime"] == "live_v2r"]
                lv_rec = [avg_score("s3", m, h, r["scenario_id"], "v2r_recovery_quality") for r in lv]
                fmcr = [float(compute_mission_completion(r, avg_judge_dict("s3", m, h, r["scenario_id"], api_judges or all_judges) or None)["full_mcr"]) for r in sub]
                costs = [float(r["usage"]["cost_usd"]) for r in sub]
                grid_cells[m][h] = {
                    "n": len(sub),
                    "overall": _mean(ov),
                    "full_mcr": _mean(fmcr),
                    "shift_overtransfer": _mean(sh_ot),
                    "live_v2r_recovery": _mean(lv_rec),
                    "cost_per_1k_usd": round((sum(costs) / len(costs)) * 1000.0, 4) if costs else 0.0,
                }
                if m != "midm":
                    for val in ov:
                        if math.isfinite(val):
                            anova_vals.append(val); anova_m.append(m); anova_h.append(h)
                    for val in sh_ot:
                        if math.isfinite(val):
                            anova_sh_vals.append(val); anova_sh_m.append(m); anova_sh_h.append(h)
                    for val in fmcr:
                        if math.isfinite(val):
                            anova_mcr_vals.append(val); anova_mcr_m.append(m); anova_mcr_h.append(h)

        idx_map = {(r["model_alias"], r["harness_id"], r["scenario_id"]): r for r in records if r["model_alias"] in PRIMARY_MODELS}
        scen_keys = sorted({(r["model_alias"], r["scenario_id"]) for r in records if r["model_alias"] in PRIMARY_MODELS})
        contrasts_def = [
            ("A5_FullAgentHarness", "A0_RawAgent"),
            ("A5_FullAgentHarness", "A1_TTS_Agent"),
            ("A5_FullAgentHarness", "A2_ProfileOnly"),
            ("A3_ScopeGated", "A2_ProfileOnly"),
            ("A4_RegisterLock", "A3_ScopeGated"),
            ("A5_FullAgentHarness", "A4_RegisterLock"),
        ]
        contrast_rows, raw_ps = [], []
        for hl, hr in contrasts_def:
            va, vb = [], []
            for m, sid in scen_keys:
                if (m, hl, sid) in idx_map and (m, hr, sid) in idx_map:
                    va.append(avg_score("s3", m, hl, sid, "overall"))
                    vb.append(avg_score("s3", m, hr, sid, "overall"))
            ci = paired_bootstrap_ci(va, vb, seed=42)
            p = wilcoxon_paired_p(va, vb)
            raw_ps.append(p)
            contrast_rows.append({"left": hl, "right": hr, **ci, "p_raw": round(p, 6)})
        for row, ap in zip(contrast_rows, holm_bonferroni(raw_ps)):
            row["p_holm"] = ap

        return {
            "total_records": len(records),
            "by_harness_primary": by_harness_primary,
            "grid_models": grid_cells,
            "anova_overall": two_way_anova_eta_sq(anova_vals, anova_m, anova_h) if anova_vals else {},
            "anova_full_mcr": two_way_anova_eta_sq(anova_mcr_vals, anova_mcr_m, anova_mcr_h) if anova_mcr_vals else {},
            "anova_shift_overtransfer": two_way_anova_eta_sq(anova_sh_vals, anova_sh_m, anova_sh_h) if anova_sh_vals else {},
            "paired_contrasts_primary": contrast_rows,
        }

    # --- Multi-Judge Reliability (API Judges + External/Direct Gemini Judges) ---
    judge_stats = {}
    for j in all_judges:
        vals = [row["scores"]["overall"] for row in rubrics if row["judge"] == j and row.get("scores", {}).get("ok")]
        judge_stats[j] = {
            "n_rubrics": len(vals),
            "mean": round(float(np.mean(vals)), 4) if vals else 0.0,
            "sd": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0,
        }

    # Pairwise correlations & z-score-calibrated alpha across every pair of judges!
    keys_all = sorted({(r["study"], r["model_alias"], r["harness_id"], r["scenario_id"]) for r in rubrics})
    judge_pair_reliability = []
    for i in range(len(all_judges)):
        for k_idx in range(i + 1, len(all_judges)):
            ja, jb = all_judges[i], all_judges[k_idx]
            va, vb, ba, bb = [], [], [], []
            for key in keys_all:
                sa = rub_idx.get((*key, ja)); sb = rub_idx.get((*key, jb))
                if sa and sb:
                    va.append(sa["overall"]); vb.append(sb["overall"])
                    if key[0] == "s3":
                        ba.append(sa["overtransfer_error"]); bb.append(sb["overtransfer_error"])
            if len(va) >= 5:
                za = (np.array(va) - np.mean(va)) / max(1e-6, np.std(va, ddof=1))
                zb = (np.array(vb) - np.mean(vb)) / max(1e-6, np.std(vb, ddof=1))
                judge_pair_reliability.append({
                    "judge_a": ja,
                    "judge_b": jb,
                    "n_shared": len(va),
                    "spearman_rho": spearman_corr(va, vb),
                    "alpha_raw": krippendorff_alpha_ordinal(va, vb),
                    "alpha_z_calibrated": krippendorff_alpha_ordinal(za.tolist(), zb.tolist()),
                    "n_overtransfer": len(ba),
                    "kappa_overtransfer": cohen_kappa(ba, bb) if ba else None,
                })

    # External judge rubric breakdown per harness (e.g. Direct Gemini!)
    ext_judge_summary = {}
    for j in ext_judges:
        ext_judge_summary[j] = {}
        for st in ("s1", "s2", "s3"):
            by_h = defaultdict(list)
            for row in rubrics:
                if row["judge"] == j and row["study"] == st and row.get("scores", {}).get("ok"):
                    by_h[row["harness_id"]].append(row["scores"]["overall"])
            if by_h:
                ext_judge_summary[j][st] = {h: {"n": len(v), "mean": _mean(v)} for h, v in sorted(by_h.items())}

    # Pairwise order-swap audit
    pw_groups: Dict[Tuple[str, str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    pw_by_judge = defaultdict(lambda: {"total": 0, "consistent": 0, "flipped": 0, "identical": 0})
    for r in pairwise:
        pw_groups[(r["study"], r["model_alias"], r["contrast"], r["judge"])].append(r)
        jg = pw_by_judge[r["judge"]]
        jg["total"] += 1
        jg["consistent"] += int(bool(r.get("order_consistent")))
        jg["flipped"] += int(bool(r.get("flipped")))
        jg["identical"] += int(bool(r.get("identical")))

    pw_summary = []
    for (st, m, con, j), rows in sorted(pw_groups.items()):
        ao = [x["left_score_all_order"] for x in rows if x.get("left_score_all_order") is not None]
        cs = [x["left_score_consistent"] for x in rows if x.get("left_score_consistent") is not None]
        flips = sum(1 for x in rows if x.get("flipped"))
        pw_summary.append({
            "study": st,
            "model_alias": m,
            "contrast": con,
            "judge": j,
            "n_pairs": len(rows),
            "n_consistent": len(cs),
            "flip_rate": round(flips / len(rows), 4) if rows else 0.0,
            "win_rate_consistent": _mean(cs),
            "win_rate_all_order": single_bootstrap_ci(ao),
        })

    # Pairwise inter-judge agreement
    pw_idx = {(r["study"], r["model_alias"], r["contrast"], r["scenario_id"], r["judge"]): r for r in pairwise}
    pw_keys = sorted({(r["study"], r["model_alias"], r["contrast"], r["scenario_id"]) for r in pairwise})
    pw_agreement_pairs = []
    pw_judges = sorted({r["judge"] for r in pairwise})
    for i in range(len(pw_judges)):
        for k_idx in range(i + 1, len(pw_judges)):
            ja, jb = pw_judges[i], pw_judges[k_idx]
            va, vb = [], []
            for k in pw_keys:
                r0 = pw_idx.get((*k, ja)); r1 = pw_idx.get((*k, jb))
                if r0 and r1 and r0.get("order_consistent") and r1.get("order_consistent"):
                    va.append(r0["ab_vote"]); vb.append(r1["ab_vote"])
            if va:
                pw_agreement_pairs.append({
                    "judge_a": ja, "judge_b": jb, "n_both_consistent": len(va),
                    "exact_agreement": round(sum(1 for a, b in zip(va, vb) if a == b) / len(va), 4),
                    "cohen_kappa": cohen_kappa(va, vb),
                })

    ledger = BudgetLedger()
    cost_audit = ledger.summary()
    ledger.close()

    summary = {
        "judges_active": all_judges,
        "judge_stats": judge_stats,
        "judge_pair_reliability": judge_pair_reliability,
        "ext_judge_summary": ext_judge_summary,
        "study1": summarize_synth("s1", s1, SYNTH_HARNESSES),
        "study2": summarize_synth("s2", s2, SYNTH_HARNESSES),
        "study3": summarize_study3(s3),
        "pairwise_by_judge": {
            j: {
                **d,
                "flip_rate": round(d["flipped"] / d["total"], 4) if d["total"] else 0.0,
                "consistency_rate": round(d["consistent"] / d["total"], 4) if d["total"] else 0.0,
            }
            for j, d in pw_by_judge.items()
        },
        "pairwise_agreement": pw_agreement_pairs,
        "pairwise_contrasts": pw_summary,
        "cost_audit": cost_audit,
    }

    out_path = OUTPUTS_DIR / "analysis_summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUTPUTS_DIR / "cost_audit.json").write_text(json.dumps(cost_audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"v2 Analysis written to {out_path}")
    print(f"Active judges: {all_judges} | Total spend: ${cost_audit['total_cost_usd']:.4f} / ${cost_audit['max_budget_usd']:.2f}")
    for jp in judge_pair_reliability:
        print(f"  Rel({jp['judge_a']} vs {jp['judge_b']}, n={jp['n_shared']}): rho={jp['spearman_rho']}, raw_a={jp['alpha_raw']}, z_a={jp['alpha_z_calibrated']}, kappa_ot={jp['kappa_overtransfer']}")


if __name__ == "__main__":
    main()
