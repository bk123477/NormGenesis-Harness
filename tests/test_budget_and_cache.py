import pytest
from pathlib import Path
from normgenesis_harness.client import BudgetExceededError, BudgetLedger, OpenRouterClient, extract_json_object


def test_budget_ledger_cap_and_cache(tmp_path: Path):
    db = tmp_path / "test_cache.sqlite"
    ledger = BudgetLedger(db_path=db, max_budget_usd=0.01)
    client = OpenRouterClient(
        ledger=ledger,
        mock_fn=lambda m, msgs, jm: '{"ok": true}' if jm else "hello",
    )
    r1 = client.complete(model="qwen/qwen4-35b-a3b", messages=[{"role": "user", "content": "hi"}], json_mode=True)
    assert not r1.cached and r1.parsed == {"ok": True}
    r2 = client.complete(model="qwen/qwen4-35b-a3b", messages=[{"role": "user", "content": "hi"}], json_mode=True)
    assert r2.cached and r2.parsed == {"ok": True}
    assert client.cache_hits == 1 and client.live_calls == 1

    # Cap enforcement
    with pytest.raises(BudgetExceededError):
        ledger.reserve(0.05)
    ledger.close()


def test_extract_json_object_variants():
    assert extract_json_object('{"a": 1}') == {"a": 1}
    assert extract_json_object('```json\n{"a": 2}\n```') == {"a": 2}
    assert extract_json_object('<think>reasoning</think>\nSure: {"a": 3,}') == {"a": 3}
