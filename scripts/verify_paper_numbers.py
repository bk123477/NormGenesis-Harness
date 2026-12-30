"""Automated audit script verifying key v2 numbers cited in paper/acl.tex against analysis_summary.json."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUMMARY = ROOT / "outputs" / "analysis_summary.json"
TEX = ROOT / "paper" / "acl.tex"


def main() -> None:
    if not SUMMARY.exists() or not TEX.exists():
        print("Missing summary or acl.tex")
        sys.exit(1)
    data = json.loads(SUMMARY.read_text(encoding="utf-8"))
    tex = TEX.read_text(encoding="utf-8")
    for m in re.finditer(r"\\input\{([^}]+)\}", tex):
        inc = TEX.parent / m.group(1)
        if not inc.exists():
            inc = TEX.parent / (m.group(1) + ".tex")
        if inc.exists():
            tex += "\n" + inc.read_text(encoding="utf-8")

    checks = []
    def expect(val_str: str, label: str):
        checks.append((val_str in tex, label, val_str))

    for h in ("H0_Raw", "H1_TTS", "H5_Full", "H6_GatedHybrid"):
        expect(f"{data['study1']['by_harness_primary'][h]['overall']['mean']:.3f}", f"S1 {h} overall")
        expect(f"{data['study2']['by_harness_primary'][h]['overall']['mean']:.3f}", f"S2 {h} overall")
        expect(f"{data['study2']['by_harness_primary'][h]['det_mcr']['mean']*100:.1f}", f"S2 {h} DetMCR%")
        expect(f"{data['study2']['by_harness_primary'][h]['vpis']['mean']*100:.1f}", f"S2 {h} VPIS%")
    for m in ("solar", "qwen", "gemma", "deepseek", "midm"):
        expect(f"{data['study2']['grid_models'][m]['H6_GatedHybrid']['det_mcr']*100:.1f}", f"S2 {m} H6 DetMCR%")
    for h in ("A0_RawAgent", "A2_ProfileOnly", "A5_FullAgentHarness"):
        expect(f"{data['study3']['by_harness_primary'][h]['full_mcr']['mean']*100:.1f}", f"S3 {h} FullMCR%")
        expect(f"{data['study3']['by_harness_primary'][h]['by_regime']['shift_scope']['overtransfer_rate']['mean']*100:.1f}", f"S3 {h} ShiftOT%")
    expect(f"{data['cost_audit']['total_cost_usd']:.2f}", "Total USD cost v2") if False else None
    s4_path = ROOT / "outputs" / "study4_summary.json"
    if s4_path.exists():
        s4 = json.loads(s4_path.read_text(encoding="utf-8"))
        expect(f"{s4['cost_audit']['total_cost_usd']:.2f}", "Total USD cost (v1+v2+S4)")
        for fam, key, label in [
            ("Solar", "small_H6", "S4 Solar Mini H6 DetMCR"),
            ("Qwen", "small_H6", "S4 Qwen 9B H6 DetMCR"),
            ("Gemma", "small_H6", "S4 Gemma 4B H6 DetMCR"),
        ]:
            expect(f"{s4['families'][fam]['s2'][key]['det_mcr']*100:.1f}", label)
        expect(f"{s4['families']['Qwen']['s3']['large_A2']['shift_ot']*100:.1f}", "S4 Qwen 235B A2 ShOT")
    else:
        expect(f"{data['cost_audit']['total_cost_usd']:.2f}", "Total USD cost")
    # 3-family judge check
    for jp in data["judge_pair_reliability"]:
        if {jp["judge_a"], jp["judge_b"]} == {"gemini_direct", "haiku"}:
            expect(f"{jp['spearman_rho']:.3f}", "Gemini vs Haiku rho")
            expect(f"{jp['alpha_z_calibrated']:.3f}", "Gemini vs Haiku z-alpha")

    passed = sum(1 for ok, _, _ in checks if ok)
    print(f"v2 Number consistency check: {passed}/{len(checks)} passed")
    for ok, label, val in checks:
        if not ok:
            print(f"  [MISS] {label}: expected '{val}'")
    if passed < len(checks):
        sys.exit(1)


if __name__ == "__main__":
    main()
