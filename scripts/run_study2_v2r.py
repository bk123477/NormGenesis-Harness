"""Run Study 2: Multilingual Violation-to-Resolution (V2R) Synthesis (972 dialogues)."""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from normgenesis_harness.benchmarks import get_study2_scenarios
from normgenesis_harness.client import BudgetLedger, OpenRouterClient
from normgenesis_harness.config import (
    ANCHOR_SYNTH_HARNESSES,
    CROSS_MODELS,
    GENERATOR_MODELS,
    KOREAN_SOVEREIGN_MODEL,
    OUTPUTS_DIR,
    PRIMARY_MODELS,
    SYNTH_HARNESSES,
)
from normgenesis_harness.synthesis_harness import run_synthesis_harness


def build_jobs():
    scenarios = get_study2_scenarios(include_ext=True)
    jobs = []
    # Primary (solar, qwen) x 7 harnesses x 108 scenarios = 1,512
    for alias in PRIMARY_MODELS:
        for h in SYNTH_HARNESSES:
            for s in scenarios:
                jobs.append((alias, GENERATOR_MODELS[alias], h, s))
    # Cross (gemma, deepseek) x 4 anchors x 108 scenarios = 864
    for alias in CROSS_MODELS:
        for h in ANCHOR_SYNTH_HARNESSES:
            for s in scenarios:
                jobs.append((alias, GENERATOR_MODELS[alias], h, s))
    # 5th Korean Sovereign Model (KT Mi:dm 3.0 Pro) x 4 anchors x core 54 scenarios = 216
    core54 = get_study2_scenarios(include_ext=False)
    for h in ANCHOR_SYNTH_HARNESSES:
        for s in core54:
            jobs.append((KOREAN_SOVEREIGN_MODEL, GENERATOR_MODELS[KOREAN_SOVEREIGN_MODEL], h, s))
    return jobs


def main() -> None:
    t0 = time.monotonic()
    ledger = BudgetLedger()
    client = OpenRouterClient(ledger=ledger)
    jobs = build_jobs()
    print(f"Study 2 (V2R): {len(jobs)} dialogues queued | Current spend: ${ledger.total_spend_usd():.4f} / ${ledger.max_budget_usd:.2f}")

    results = []
    errors = []
    with ThreadPoolExecutor(max_workers=16) as ex:
        fut_map = {
            ex.submit(run_synthesis_harness, client, model_id, scen, h_id): (alias, h_id, scen["id"])
            for alias, model_id, h_id, scen in jobs
        }
        done = 0
        for fut in as_completed(fut_map):
            alias, h_id, sid = fut_map[fut]
            done += 1
            try:
                rec = fut.result()
                rec["model_alias"] = alias
                results.append(rec)
            except Exception as exc:
                errors.append({"model_alias": alias, "harness_id": h_id, "scenario_id": sid, "error": str(exc)})
                print(f"  [ERR] {alias}/{h_id}/{sid}: {exc}")
            if done % 100 == 0 or done == len(jobs):
                print(
                    f"  Progress: {done}/{len(jobs)} | err={len(errors)} | "
                    f"spend=${ledger.total_spend_usd():.4f} | cache_hits={client.cache_hits} live={client.live_calls} | "
                    f"elapsed={time.monotonic()-t0:.1f}s"
                )

    results.sort(key=lambda r: (r["model_alias"], r["harness_id"], r["scenario_id"]))
    out_path = OUTPUTS_DIR / "study2_results.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if errors:
        (OUTPUTS_DIR / "study2_errors.json").write_text(json.dumps(errors, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Study 2 DONE: saved {len(results)} records to {out_path} | Errors: {len(errors)} | Spend: ${ledger.total_spend_usd():.4f}")
    ledger.close()


if __name__ == "__main__":
    main()
