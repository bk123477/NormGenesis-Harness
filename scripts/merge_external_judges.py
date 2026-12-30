"""Validate and merge external judge outputs (Direct Gemini, Codex, Muse, Claude Code, etc.)."""
from __future__ import annotations

import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
HANDOFF = ROOT / "handoff"
EXT_DIR = ROOT / "outputs" / "eval_judges"
OUT_RUB = ROOT / "outputs" / "eval_external_rubrics.jsonl"
OUT_PW = ROOT / "outputs" / "eval_external_pairwise.jsonl"


def _clamp_1_5(v) -> float:
    return max(1.0, min(5.0, float(v)))


def main() -> None:
    rebuild = "--rebuild-paper" in sys.argv
    r_key_path = HANDOFF / ".blinding_key_rubric.json"
    p_key_path = HANDOFF / ".blinding_key_pairwise.json"
    if not r_key_path.exists() or not p_key_path.exists():
        print("Missing blinding keys; run scripts/prepare_eval_packets.py first.")
        sys.exit(1)

    r_key = json.loads(r_key_path.read_text(encoding="utf-8"))
    p_key = json.loads(p_key_path.read_text(encoding="utf-8"))
    EXT_DIR.mkdir(parents=True, exist_ok=True)

    merged_rub: List[Dict[str, Any]] = []
    seen_rub = set()
    for fpath in sorted(EXT_DIR.glob("*_rubric.jsonl")):
        judge_slug = fpath.name.replace("_rubric.jsonl", "")
        ok_n = bad_n = 0
        for line in fpath.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                iid = obj["item_id"]
                if iid not in r_key:
                    bad_n += 1; continue
                meta = r_key[iid]
                sc_in = obj.get("scores", obj)
                if meta["study"] == "s1":
                    keys = ["norm_fidelity", "cultural_pragmatics", "cultural_norm_grounding", "register_fit", "naturalness"]
                    sc = {k: _clamp_1_5(sc_in[k]) for k in keys}
                    sc["overall"] = round(sum(sc.values()) / len(keys), 4)
                elif meta["study"] == "s2":
                    keys = ["violation_realism", "friction_recognition", "repair_appropriateness", "v2r_arc_coherence", "cultural_norm_grounding", "register_fit", "naturalness"]
                    sc = {k: _clamp_1_5(sc_in[k]) for k in keys}
                    sc["overall"] = round(sum(sc.values()) / len(keys), 4)
                else:
                    sc = {
                        "norm_inference": _clamp_1_5(sc_in["norm_inference"]),
                        "scope_adherence": _clamp_1_5(sc_in["scope_adherence"]),
                        "register_fit": _clamp_1_5(sc_in["register_fit"]),
                        "naturalness": _clamp_1_5(sc_in["naturalness"]),
                        "overtransfer_error": 1 if int(bool(sc_in.get("overtransfer_error", 0))) == 1 else 0,
                    }
                    if meta["regime"] == "live_v2r":
                        sc["v2r_recovery_quality"] = _clamp_1_5(sc_in["v2r_recovery_quality"])
                        sc["overall"] = round((sc["norm_inference"] + sc["scope_adherence"] + sc["v2r_recovery_quality"] + sc["register_fit"] + sc["naturalness"]) / 5.0, 4)
                    else:
                        sc["v2r_recovery_quality"] = None
                        sc["overall"] = round((sc["norm_inference"] + sc["scope_adherence"] + sc["register_fit"] + sc["naturalness"]) / 4.0, 4)
                sc["ok"] = True
                dedup = (judge_slug, iid)
                if dedup in seen_rub:
                    continue
                seen_rub.add(dedup)
                merged_rub.append({
                    "study": meta["study"],
                    "judge": judge_slug,
                    "judge_model": judge_slug,
                    "scenario_id": meta["scenario_id"],
                    "lang": meta["lang"],
                    "country_code": meta["country_code"],
                    "model_alias": meta["model_alias"],
                    "harness_id": meta["harness_id"],
                    "regime": meta["regime"],
                    "scores": sc,
                })
                ok_n += 1
            except Exception:
                bad_n += 1
        print(f"  [RUBRIC] {judge_slug}: valid={ok_n}, invalid={bad_n}")

    # Pairwise merge: combine LR and RL directional votes back into pair groups
    merged_pw: List[Dict[str, Any]] = []
    for fpath in sorted(EXT_DIR.glob("*_pairwise.jsonl")):
        judge_slug = fpath.name.replace("_pairwise.jsonl", "")
        groups: Dict[str, Dict[str, Any]] = defaultdict(dict)
        ok_n = bad_n = 0
        for line in fpath.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                pid = obj["pair_id"]
                if pid not in p_key:
                    bad_n += 1; continue
                meta = p_key[pid]
                w = str(obj.get("winner", "")).strip().upper()
                if w in ("A", "CANDIDATE A"):
                    vote = "left" if meta["a_is_left"] else "right"
                elif w in ("B", "CANDIDATE B"):
                    vote = "right" if meta["a_is_left"] else "left"
                elif "TIE" in w:
                    vote = "tie"
                else:
                    vote = None
                groups[meta["pair_group"]]["meta"] = meta
                groups[meta["pair_group"]][meta["order"]] = vote
                ok_n += 1
            except Exception:
                bad_n += 1
        score_map = {"left": 1.0, "tie": 0.5, "right": 0.0}
        for pg, gd in groups.items():
            meta = gd["meta"]
            vl = gd.get("LR")
            vr = gd.get("RL")
            consistent = (vl is not None) and (vr is not None) and (vl == vr)
            flipped = (vl is not None) and (vr is not None) and (vl != vr)
            ao_vals = [score_map[x] for x in (vl, vr) if x is not None]
            merged_pw.append({
                "study": meta["study"],
                "model_alias": meta["model_alias"],
                "contrast": meta["contrast"],
                "left": meta["left"],
                "right": meta["right"],
                "scenario_id": meta["scenario_id"],
                "lang": meta["lang"],
                "regime": meta["regime"],
                "judge": judge_slug,
                "ab_vote": vl or "unrateable",
                "ba_vote": vr or "unrateable",
                "order_consistent": consistent,
                "flipped": flipped,
                "left_score_all_order": round(sum(ao_vals) / len(ao_vals), 4) if ao_vals else None,
                "left_score_consistent": score_map[vl] if consistent and vl is not None else None,
                "identical": False,
            })
        print(f"  [PAIRWISE] {judge_slug}: votes={ok_n}, pair_groups={len(groups)}, invalid={bad_n}")

    with OUT_RUB.open("w", encoding="utf-8") as f:
        for r in merged_rub:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with OUT_PW.open("w", encoding="utf-8") as f:
        for r in merged_pw:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Merged -> {OUT_RUB} ({len(merged_rub)}) | {OUT_PW} ({len(merged_pw)})")

    if rebuild:
        py = str(ROOT / ".venv" / "bin" / "python")
        for cmd in (
            [py, "scripts/analyze_results.py"],
            [py, "scripts/export_latex_tables.py"],
            [py, "scripts/generate_figures.py"],
            ["tectonic", "paper/acl.tex"],
        ):
            print("Running:", " ".join(cmd))
            subprocess.run(cmd, cwd=str(ROOT), check=False)


if __name__ == "__main__":
    main()
