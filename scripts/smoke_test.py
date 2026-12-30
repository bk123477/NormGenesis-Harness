"""Smoke test all candidate generator, judge, and user-simulator models on OpenRouter."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from normgenesis_harness.client import BudgetLedger, OpenRouterClient
from normgenesis_harness.config import (
    GENERATOR_FALLBACKS,
    GENERATOR_MODELS,
    JUDGE_FALLBACKS,
    JUDGE_MODELS,
    OUTPUTS_DIR,
    USER_SIM_FALLBACKS,
    USER_SIM_MODEL,
)

TEST_MESSAGES = [
    {
        "role": "system",
        "content": "Return ONLY a valid JSON object with keys en, zh, ko. Each value is one natural polite greeting to a manager.",
    },
    {"role": "user", "content": "Say good morning politely to your team manager in English, Chinese, and Korean."},
]


def probe_model(client: OpenRouterClient, role: str, alias: str, candidates: list[str]) -> dict:
    for mid in candidates:
        try:
            res = client.complete(
                model=mid,
                messages=TEST_MESSAGES,
                temperature=0.2,
                max_tokens=300,
                json_mode=True,
                tag="smoke_test",
                cache_salt="smoke_v1",
            )
            p = res.parsed or {}
            ok_keys = all(k in p and isinstance(p[k], str) and len(p[k]) > 2 for k in ("en", "zh", "ko"))
            # Basic script sanity
            has_zh = any("\u4e00" <= ch <= "\u9fff" for ch in p.get("zh", ""))
            has_ko = any("\uac00" <= ch <= "\ud7a3" for ch in p.get("ko", ""))
            if ok_keys and has_zh and has_ko:
                return {
                    "role": role,
                    "alias": alias,
                    "model": mid,
                    "status": "OK",
                    "latency_s": round(res.latency_s, 2),
                    "prompt_tokens": res.prompt_tokens,
                    "completion_tokens": res.completion_tokens,
                    "cost_usd": round(res.cost_usd, 6),
                    "sample": p,
                }
            else:
                print(f"  [WARN] {alias} -> {mid} incomplete JSON/CJK: {p}")
        except Exception as exc:
            print(f"  [FAIL] {alias} -> {mid}: {exc}")
    return {"role": role, "alias": alias, "model": candidates[0], "status": "FAILED"}


def main() -> None:
    ledger = BudgetLedger()
    client = OpenRouterClient(ledger=ledger, max_retries=2, timeout_s=45.0)
    results = []

    print("=== Testing Generator Models ===")
    for alias, primary in GENERATOR_MODELS.items():
        cands = [primary] + GENERATOR_FALLBACKS.get(alias, [])
        r = probe_model(client, "generator", alias, cands)
        print(f"  [{r['status']}] gen/{alias}: {r['model']} ({r.get('latency_s','-')}s, ${r.get('cost_usd',0):.6f})")
        results.append(r)

    print("=== Testing Cross-Family Judge Models ===")
    for alias, primary in JUDGE_MODELS.items():
        cands = [primary] + JUDGE_FALLBACKS.get(alias, [])
        r = probe_model(client, "judge", alias, cands)
        print(f"  [{r['status']}] judge/{alias}: {r['model']} ({r.get('latency_s','-')}s, ${r.get('cost_usd',0):.6f})")
        results.append(r)

    print("=== Testing User Simulator Model ===")
    r_sim = probe_model(client, "user_sim", "usersim", [USER_SIM_MODEL] + USER_SIM_FALLBACKS)
    print(f"  [{r_sim['status']}] sim/usersim: {r_sim['model']} ({r_sim.get('latency_s','-')}s, ${r_sim.get('cost_usd',0):.6f})")
    results.append(r_sim)

    summary = ledger.summary()
    out = {"models": results, "budget_summary": summary}
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUTS_DIR / "smoke_test.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSmoke test saved to {out_path}")
    print(f"Total smoke cost: ${summary['total_cost_usd']:.6f} / ${summary['max_budget_usd']:.2f}")
    ledger.close()


if __name__ == "__main__":
    main()
