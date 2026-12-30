"""Run Study 4: Same-Family Small+Harness vs. Large Raw/TTS Scaling Experiment (core N=54).

Zero contamination of outputs/study{1,2,3}_results.jsonl or outputs/eval_rubrics.jsonl:
- Newly generated outputs -> outputs/study4_scaling_results.jsonl
- Newly evaluated Haiku rubrics -> outputs/study4_eval_haiku.jsonl
- Existing core-54 outputs/rubrics for `solar` and `gemma` are reused at $0.00 during analysis.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from normgenesis_harness.agent_harness import run_agent_scenario
from normgenesis_harness.benchmarks import get_study2_scenarios, get_study3_scenarios
from normgenesis_harness.client import BudgetLedger, OpenRouterClient
from normgenesis_harness.config import JUDGE_MODELS, OUTPUTS_DIR, USER_SIM_MODEL
from normgenesis_harness.evaluator import judge_study2_rubric, judge_study3_rubric
from normgenesis_harness.synthesis_harness import run_synthesis_harness

STUDY4_MODELS: Dict[str, str] = {
    "gemma4b": "google/gemma-3-4b-it",
    "gemma": "google/gemma-4-31b-it",
    "llama8b": "meta-llama/llama-3.1-8b-instruct",
    "llama70b": "meta-llama/llama-3.3-70b-instruct",
    "qwen9b": "qwen/qwen3.5-9b",
    "qwen235b": "qwen/qwen3-235b-a22b-2507",
    "solar_pro4": "upstage/solar-pro4",
}

# Only fresh generation jobs not already present in outputs/study{2,3}_results.jsonl
GEN_PLAN: List[Tuple[str, str, Tuple[str, ...]]] = [
    # (study, model_alias, harnesses)
    ("s2", "gemma4b", ("H0_Raw", "H1_TTS", "H6_GatedHybrid")),
    ("s3", "gemma4b", ("A0_RawAgent", "A2_ProfileOnly", "A5_FullAgentHarness")),
    ("s3", "gemma", ("A2_ProfileOnly",)),
    ("s2", "llama8b", ("H0_Raw", "H1_TTS", "H6_GatedHybrid")),
    ("s3", "llama8b", ("A0_RawAgent", "A2_ProfileOnly", "A5_FullAgentHarness")),
    ("s2", "llama70b", ("H0_Raw", "H1_TTS")),
    ("s3", "llama70b", ("A0_RawAgent", "A2_ProfileOnly")),
    ("s2", "qwen9b", ("H0_Raw", "H1_TTS", "H6_GatedHybrid")),
    ("s3", "qwen9b", ("A0_RawAgent", "A2_ProfileOnly", "A5_FullAgentHarness")),
    ("s2", "qwen235b", ("H0_Raw", "H1_TTS")),
    ("s3", "qwen235b", ("A0_RawAgent", "A2_ProfileOnly")),
    ("s2", "solar_pro4", ("H0_Raw", "H1_TTS")),
    ("s3", "solar_pro4", ("A0_RawAgent", "A2_ProfileOnly")),
]

GEN_OUT = OUTPUTS_DIR / "study4_scaling_results.jsonl"
EVAL_OUT = OUTPUTS_DIR / "study4_eval_haiku.jsonl"
GEN_ABORT_USD = 6.10  # Keep >= $0.30 inside $6.40 cap for Haiku evaluation


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def run_generation(ledger: BudgetLedger, client: OpenRouterClient) -> List[Dict[str, Any]]:
    s2_core = get_study2_scenarios(include_ext=False)
    s3_core = get_study3_scenarios(include_ext=False)

    existing = {
        (r["study"], r["model_alias"], r["harness_id"], r["scenario_id"]): r
        for r in _load_jsonl(GEN_OUT)
    }

    jobs = []
    for study, alias, harnesses in GEN_PLAN:
        scenarios = s2_core if study == "s2" else s3_core
        study_tag = "study2" if study == "s2" else "study3"
        for h in harnesses:
            for s in scenarios:
                key = (study_tag, alias, h, s["id"])
                if key in existing:
                    continue
                jobs.append((study, alias, STUDY4_MODELS[alias], h, s))

    print(
        f"Study 4 Generation: {len(jobs)} new jobs queued ({len(existing)} already in {GEN_OUT.name}) | "
        f"Spend: ${ledger.total_spend_usd():.4f} / ${ledger.max_budget_usd:.2f}"
    )

    if not jobs:
        return list(existing.values())

    t0 = time.monotonic()
    results = list(existing.values())
    errors = []

    def _run_one(job):
        study, alias, model_id, h_id, scen = job
        if ledger.total_spend_usd() >= GEN_ABORT_USD:
            raise RuntimeError(f"Budget abort guard hit (${ledger.total_spend_usd():.4f} >= ${GEN_ABORT_USD:.2f})")
        if study == "s2":
            rec = run_synthesis_harness(client, model_id, scen, h_id)
        else:
            rec = run_agent_scenario(client, model_id, scen, h_id, user_sim_model=USER_SIM_MODEL)
        rec["model_alias"] = alias
        return rec

    with ThreadPoolExecutor(max_workers=12) as ex:
        fut_map = {ex.submit(_run_one, job): job for job in jobs}
        done = 0
        for fut in as_completed(fut_map):
            study, alias, _, h_id, scen = fut_map[fut]
            done += 1
            try:
                rec = fut.result()
                results.append(rec)
            except Exception as exc:
                errors.append({"study": study, "model_alias": alias, "harness_id": h_id, "scenario_id": scen["id"], "error": str(exc)})
                print(f"  [ERR] {study}/{alias}/{h_id}/{scen['id']}: {exc}")
            if done % 100 == 0 or done == len(jobs):
                print(
                    f"  Gen progress: {done}/{len(jobs)} | err={len(errors)} | "
                    f"spend=${ledger.total_spend_usd():.4f} | cache_hits={client.cache_hits} live={client.live_calls} | "
                    f"elapsed={time.monotonic()-t0:.1f}s"
                )
                # Checkpoint to disk every 100 items
                results.sort(key=lambda r: (r["study"], r["model_alias"], r["harness_id"], r["scenario_id"]))
                _write_jsonl(GEN_OUT, results)

    results.sort(key=lambda r: (r["study"], r["model_alias"], r["harness_id"], r["scenario_id"]))
    _write_jsonl(GEN_OUT, results)
    print(f"Study 4 Generation done: total={len(results)}, err={len(errors)}, spend=${ledger.total_spend_usd():.4f}")
    return results


def run_evaluation(ledger: BudgetLedger, client: OpenRouterClient) -> List[Dict[str, Any]]:
    s2_core = {s["id"]: s for s in get_study2_scenarios(include_ext=False)}
    s3_core = {s["id"]: s for s in get_study3_scenarios(include_ext=False)}

    # Collect target records: all Study 4 generated + gemma/H1_TTS S2 core54 from study2_results.jsonl
    to_eval = list(_load_jsonl(GEN_OUT))
    for r in _load_jsonl(OUTPUTS_DIR / "study2_results.jsonl"):
        if r["model_alias"] == "gemma" and r["harness_id"] == "H1_TTS" and r["scenario_id"] in s2_core:
            to_eval.append(r)

    existing_eval = {
        (r["study"], r["model_alias"], r["harness_id"], r["scenario_id"]): r
        for r in _load_jsonl(EVAL_OUT)
        if r.get("scores", {}).get("ok")
    }

    jobs = []
    for r in to_eval:
        st_key = "s2" if (r["study"] == "s2" or r["study"].startswith("study2")) else "s3"
        if (st_key, r["model_alias"], r["harness_id"], r["scenario_id"]) in existing_eval:
            continue
        jobs.append((st_key, r))

    judge_model = JUDGE_MODELS["haiku"]
    print(
        f"Study 4 Haiku Eval: {len(jobs)} new rubrics queued ({len(existing_eval)} already in {EVAL_OUT.name}) | "
        f"Judge: {judge_model} | Spend: ${ledger.total_spend_usd():.4f} / ${ledger.max_budget_usd:.2f}"
    )

    if not jobs:
        return list(existing_eval.values())

    t0 = time.monotonic()
    eval_rows = list(existing_eval.values())
    errors = []

    def _eval_one(item):
        st_key, rec = item
        if st_key == "s2":
            scen = s2_core[rec["scenario_id"]]
            scores = judge_study2_rubric(client, judge_model, scen, rec)
            regime = None
        else:
            scen = s3_core[rec["scenario_id"]]
            scores = judge_study3_rubric(client, judge_model, scen, rec)
            regime = scen["regime"]
        return {
            "study": st_key,
            "judge": "haiku",
            "judge_model": judge_model,
            "scenario_id": rec["scenario_id"],
            "lang": rec["lang"],
            "country_code": rec.get("country_code", {"en": "US", "zh": "CN", "ko": "KR"}[rec["lang"]]),
            "model_alias": rec["model_alias"],
            "harness_id": rec["harness_id"],
            "regime": regime,
            "scores": scores,
        }

    with ThreadPoolExecutor(max_workers=12) as ex:
        fut_map = {ex.submit(_eval_one, item): item for item in jobs}
        done = 0
        for fut in as_completed(fut_map):
            st_key, rec = fut_map[fut]
            done += 1
            try:
                out = fut.result()
                if not out["scores"].get("ok"):
                    errors.append({"study": st_key, "key": (rec["model_alias"], rec["harness_id"], rec["scenario_id"]), "error": "invalid_json"})
                else:
                    eval_rows.append(out)
            except Exception as exc:
                errors.append({"study": st_key, "key": (rec["model_alias"], rec["harness_id"], rec["scenario_id"]), "error": str(exc)})
                print(f"  [ERR-EVAL] {st_key}/{rec['model_alias']}/{rec['harness_id']}/{rec['scenario_id']}: {exc}")
            if done % 150 == 0 or done == len(jobs):
                print(
                    f"  Eval progress: {done}/{len(jobs)} | err={len(errors)} | "
                    f"spend=${ledger.total_spend_usd():.4f} | cache_hits={client.cache_hits} live={client.live_calls} | "
                    f"elapsed={time.monotonic()-t0:.1f}s"
                )
                eval_rows.sort(key=lambda r: (r["study"], r["model_alias"], r["harness_id"], r["scenario_id"]))
                _write_jsonl(EVAL_OUT, eval_rows)

    eval_rows.sort(key=lambda r: (r["study"], r["model_alias"], r["harness_id"], r["scenario_id"]))
    _write_jsonl(EVAL_OUT, eval_rows)
    print(f"Study 4 Haiku Eval done: total={len(eval_rows)}, err={len(errors)}, spend=${ledger.total_spend_usd():.4f}")
    return eval_rows


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    ledger = BudgetLedger()
    client = OpenRouterClient(ledger=ledger)
    if mode in ("gen", "all"):
        run_generation(ledger, client)
    if mode in ("eval", "all"):
        run_evaluation(ledger, client)


if __name__ == "__main__":
    main()
