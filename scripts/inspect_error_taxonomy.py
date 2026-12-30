"""Inspect deterministic issue-code taxonomy across Studies 1, 2, and 3."""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"


def _prefix(issue: str) -> str:
    return re.split(r"[\(:]", issue, maxsplit=1)[0].strip()


def analyze_file(fname: str, harnesses: list[str]) -> dict:
    p = OUT / fname
    if not p.exists():
        return {}
    rows = [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]
    primary = [r for r in rows if r["model_alias"] in ("solar", "qwen")]
    res = {}
    for h in harnesses:
        sub = [r for r in primary if r["harness_id"] == h]
        if not sub:
            continue
        cnt = Counter()
        for r in sub:
            for iss in r["final_audit"].get("issues", []):
                cnt[_prefix(iss)] += 1
        init_pass = fin_pass_with_init = n_init = 0
        for r in sub:
            if r.get("initial_audit") is not None:
                n_init += 1
                init_pass += int(bool(r["initial_audit"]["pass"]))
                fin_pass_with_init += int(bool(r["final_audit"]["pass"]))
        res[h] = {
            "n": len(sub),
            "det_pass_rate": round(sum(1 for r in sub if r["final_audit"]["pass"]) / len(sub), 4),
            "issue_counts": dict(cnt.most_common()),
            "total_issues": sum(cnt.values()),
            "det_caught": sum(1 for r in sub if r.get("det_caught")),
            "sem_caught": sum(1 for r in sub if r.get("sem_caught")),
            "avg_repair_rounds": round(sum(r.get("repair_rounds", 0) for r in sub) / len(sub), 3),
            "initial_det_pass": round(init_pass / n_init, 4) if n_init else None,
            "final_det_pass_on_init": round(fin_pass_with_init / n_init, 4) if n_init else None,
        }
    return res


def main() -> None:
    s_h = ["H0_Raw", "H1_TTS", "H2_Contract", "H3_V2R_FSM", "H4_DetVerify", "H5_Full", "H6_GatedHybrid"]
    a_h = ["A0_RawAgent", "A1_TTS_Agent", "A2_ProfileOnly", "A3_ScopeGated", "A4_RegisterLock", "A5_FullAgentHarness"]
    tax = {
        "study1": analyze_file("study1_results.jsonl", s_h),
        "study2": analyze_file("study2_results.jsonl", s_h),
        "study3": analyze_file("study3_results.jsonl", a_h),
    }
    out_path = OUT / "error_taxonomy.json"
    out_path.write_text(json.dumps(tax, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    for st, d in tax.items():
        if not d:
            continue
        print(f"\n=== {st.upper()} Error Taxonomy (Primary: solar + qwen) ===")
        for h, info in d.items():
            top = ", ".join(f"{k}:{v}" for k, v in list(info["issue_counts"].items())[:5])
            lift = ""
            if info["initial_det_pass"] is not None:
                lift = f" | init={info['initial_det_pass']:.1%} -> fin={info['final_det_pass_on_init']:.1%}"
            print(f"  {h:20s} | pass={info['det_pass_rate']:5.1%} | issues={info['total_issues']:3d}{lift} | top=[{top}]")


if __name__ == "__main__":
    main()
