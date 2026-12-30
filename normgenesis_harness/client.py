"""Cached, thread-safe OpenRouter client with SQLite BudgetLedger and robust JSON parsing."""
from __future__ import annotations

import hashlib
import json
import random
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .config import (
    CACHE_DB_PATH,
    MAX_BUDGET_USD,
    MODEL_PRICING_PER_M,
    OPENROUTER_BASE_URL,
    OUTPUTS_DIR,
    estimate_cost_usd,
    load_openrouter_api_key,
)


class BudgetExceededError(RuntimeError):
    """Raised when a projected API call would exceed MAX_BUDGET_USD."""


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha256_key(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def extract_json_object(text: str) -> Dict[str, Any]:
    """Robustly parse a JSON object from model output (raw, fenced, or embedded)."""
    if not text:
        raise ValueError("Empty model response")
    cleaned = text.strip()
    # Strip <think>...</think> blocks if any model emits them
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()
    # Try direct parse
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    # Try fenced ```json ... ``` blocks
    for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL):
        try:
            parsed = json.loads(m.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    # Try balanced brace scan from first '{' to last '}'
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        candidate = cleaned[start : end + 1]
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            # Repair trailing commas
            fixed = re.sub(r",\s*([}\]])", r"\1", candidate)
            try:
                parsed = json.loads(fixed)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
    raise ValueError(f"Could not extract JSON object from response: {cleaned[:280]!r}")


@dataclass
class LLMResult:
    text: str
    parsed: Optional[Dict[str, Any]]
    model: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    latency_s: float
    cached: bool
    cache_key: str


class BudgetLedger:
    """Thread-safe SQLite request cache and strict USD spend ledger."""

    def __init__(self, db_path: Path = CACHE_DB_PATH, max_budget_usd: float = MAX_BUDGET_USD):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_budget_usd = float(max_budget_usd)
        self._lock = threading.Lock()
        self._reserved_usd = 0.0
        self._conn = sqlite3.connect(str(self.db_path), timeout=60.0, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS calls (
                key TEXT PRIMARY KEY,
                tag TEXT,
                model TEXT,
                request_json TEXT,
                response_text TEXT,
                prompt_tokens INTEGER,
                completion_tokens INTEGER,
                cost_usd REAL,
                latency_s REAL,
                created_at REAL
            )
            """
        )
        self._conn.commit()

    def get_cached(self, key: str) -> Optional[LLMResult]:
        with self._lock:
            row = self._conn.execute(
                "SELECT model, response_text, prompt_tokens, completion_tokens, cost_usd, latency_s "
                "FROM calls WHERE key = ?",
                (key,),
            ).fetchone()
        if row is None:
            return None
        model, text, pt, ct, cost, lat = row
        return LLMResult(
            text=text,
            parsed=None,
            model=model,
            prompt_tokens=int(pt or 0),
            completion_tokens=int(ct or 0),
            cost_usd=float(cost or 0.0),
            latency_s=float(lat or 0.0),
            cached=True,
            cache_key=key,
        )

    def total_spend_usd(self) -> float:
        with self._lock:
            row = self._conn.execute("SELECT COALESCE(SUM(cost_usd), 0.0) FROM calls").fetchone()
            return float(row[0] or 0.0)

    def reserve(self, est_usd: float) -> float:
        with self._lock:
            spent = float(
                self._conn.execute("SELECT COALESCE(SUM(cost_usd), 0.0) FROM calls").fetchone()[0] or 0.0
            )
            if spent + self._reserved_usd + est_usd > self.max_budget_usd:
                raise BudgetExceededError(
                    f"Budget cap exceeded: spent=${spent:.4f} + reserved=${self._reserved_usd:.4f} "
                    f"+ est=${est_usd:.4f} > cap=${self.max_budget_usd:.2f}"
                )
            self._reserved_usd += est_usd
            return est_usd

    def release_and_record(
        self,
        est_usd: float,
        *,
        key: str,
        tag: str,
        model: str,
        request_json: str,
        response_text: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
        latency_s: float,
        store: bool = True,
    ) -> None:
        with self._lock:
            self._reserved_usd = max(0.0, self._reserved_usd - est_usd)
            if store:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO calls
                    (key, tag, model, request_json, response_text, prompt_tokens, completion_tokens, cost_usd, latency_s, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        key,
                        tag,
                        model,
                        request_json,
                        response_text,
                        int(prompt_tokens),
                        int(completion_tokens),
                        float(cost_usd),
                        float(latency_s),
                        time.time(),
                    ),
                )
                self._conn.commit()

    def release_only(self, est_usd: float) -> None:
        with self._lock:
            self._reserved_usd = max(0.0, self._reserved_usd - est_usd)

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            total_calls, total_pt, total_ct, total_cost = self._conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(prompt_tokens),0), COALESCE(SUM(completion_tokens),0), COALESCE(SUM(cost_usd),0.0) FROM calls"
            ).fetchone()
            by_model = self._conn.execute(
                "SELECT model, COUNT(*), COALESCE(SUM(prompt_tokens),0), COALESCE(SUM(completion_tokens),0), COALESCE(SUM(cost_usd),0.0) "
                "FROM calls GROUP BY model ORDER BY SUM(cost_usd) DESC"
            ).fetchall()
            by_tag = self._conn.execute(
                "SELECT tag, COUNT(*), COALESCE(SUM(cost_usd),0.0) FROM calls GROUP BY tag ORDER BY SUM(cost_usd) DESC"
            ).fetchall()
        return {
            "total_calls": int(total_calls),
            "total_prompt_tokens": int(total_pt),
            "total_completion_tokens": int(total_ct),
            "total_cost_usd": round(float(total_cost), 6),
            "max_budget_usd": self.max_budget_usd,
            "remaining_usd": round(self.max_budget_usd - float(total_cost), 6),
            "by_model": [
                {
                    "model": m,
                    "calls": int(c),
                    "prompt_tokens": int(pt),
                    "completion_tokens": int(ct),
                    "cost_usd": round(float(cost), 6),
                }
                for m, c, pt, ct, cost in by_model
            ],
            "by_tag": [
                {"tag": t, "calls": int(c), "cost_usd": round(float(cost), 6)}
                for t, c, cost in by_tag
            ],
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class OpenRouterClient:
    """Thread-safe OpenRouter client with caching, retries, budget guard, and optional mock mode."""

    def __init__(
        self,
        ledger: Optional[BudgetLedger] = None,
        api_key: Optional[str] = None,
        base_url: str = OPENROUTER_BASE_URL,
        timeout_s: float = 90.0,
        max_retries: int = 5,
        mock_fn: Optional[Callable[[str, List[Dict[str, str]], bool], str]] = None,
    ):
        self.ledger = ledger or BudgetLedger()
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.mock_fn = mock_fn
        self._api_key = api_key if api_key is not None else ("" if mock_fn else load_openrouter_api_key())
        self.cache_hits = 0
        self.live_calls = 0
        self._stat_lock = threading.Lock()

    def _estimate_request_cost(
        self, model: str, messages: List[Dict[str, str]], max_tokens: int
    ) -> float:
        est_chars = sum(len(m.get("content", "")) for m in messages)
        est_prompt_tokens = max(64, int(est_chars / 2.2) + 64)
        return estimate_cost_usd(model, est_prompt_tokens, max_tokens)

    def complete(
        self,
        *,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 1024,
        json_mode: bool = False,
        tag: str = "default",
        cache_salt: str = "",
        disable_reasoning: bool = True,
    ) -> LLMResult:
        req_sig = {
            "model": model,
            "messages": messages,
            "temperature": round(float(temperature), 4),
            "max_tokens": int(max_tokens),
            "json_mode": bool(json_mode),
            "salt": cache_salt,
        }
        key = sha256_key(req_sig)
        cached = self.ledger.get_cached(key)
        if cached is not None:
            parsed = None
            if json_mode:
                try:
                    parsed = extract_json_object(cached.text)
                except ValueError:
                    parsed = None
            cached.parsed = parsed
            with self._stat_lock:
                self.cache_hits += 1
            return cached

        if self.mock_fn is not None:
            t0 = time.monotonic()
            text = self.mock_fn(model, messages, json_mode)
            lat = time.monotonic() - t0
            parsed = extract_json_object(text) if json_mode else None
            self.ledger.release_and_record(
                0.0,
                key=key,
                tag=tag,
                model=model,
                request_json=canonical_json(req_sig),
                response_text=text,
                prompt_tokens=100,
                completion_tokens=100,
                cost_usd=0.0,
                latency_s=lat,
            )
            with self._stat_lock:
                self.live_calls += 1
            return LLMResult(text, parsed, model, 100, 100, 0.0, lat, False, key)

        est_usd = self._estimate_request_cost(model, messages, max_tokens)
        self.ledger.reserve(est_usd)

        body: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if disable_reasoning and not model.startswith("openai/gpt-5"):
            body["reasoning"] = {"enabled": False}
        # Note: gpt-5-nano sometimes uses reasoning tokens and rejects reasoning.enabled=False or temp!=1;
        # handle gently below if API returns 400.

        raw_bytes = canonical_json(body).encode("utf-8")
        last_err: Optional[Exception] = None
        recorded = False
        try:
            for attempt in range(self.max_retries):
                t0 = time.monotonic()
                req = urllib.request.Request(
                    f"{self.base_url}/chat/completions",
                    data=raw_bytes,
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {self._api_key}",
                        "HTTP-Referer": "https://github.com/bk123477/NormGenesis-Harness",
                        "X-Title": "NormGenesis-Harness",
                    },
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                        raw = json.loads(resp.read().decode("utf-8"))
                    if isinstance(raw.get("error"), dict):
                        err_code = raw["error"].get("code")
                        err_msg = str(raw["error"].get("message", raw["error"]))
                        if err_code in (429, 500, 502, 503, 504):
                            raise RuntimeError(f"Transient provider error {err_code}: {err_msg}")
                        raise ValueError(f"Provider error {err_code}: {err_msg}")
                    choices = raw.get("choices") or []
                    if not choices:
                        raise RuntimeError(f"Empty choices in response: {str(raw)[:200]}")
                    msg = choices[0].get("message") or {}
                    text = msg.get("content") or ""
                    if isinstance(text, list):
                        text = "".join(
                            part.get("text", "") if isinstance(part, dict) else str(part)
                            for part in text
                        )
                    text = str(text)
                    usage = raw.get("usage") or {}
                    pt = int(usage.get("prompt_tokens") or 0)
                    ct = int(usage.get("completion_tokens") or 0)
                    # OpenRouter often returns exact billed USD in usage.cost
                    if "cost" in usage and usage["cost"] is not None:
                        try:
                            cost_usd = float(usage["cost"])
                        except (TypeError, ValueError):
                            cost_usd = estimate_cost_usd(model, pt, ct)
                    else:
                        cost_usd = estimate_cost_usd(model, pt, ct)
                    lat = time.monotonic() - t0
                    parsed = None
                    if json_mode:
                        parsed = extract_json_object(text)
                    self.ledger.release_and_record(
                        est_usd,
                        key=key,
                        tag=tag,
                        model=model,
                        request_json=canonical_json(req_sig),
                        response_text=text,
                        prompt_tokens=pt,
                        completion_tokens=ct,
                        cost_usd=cost_usd,
                        latency_s=lat,
                        store=True,
                    )
                    recorded = True
                    with self._stat_lock:
                        self.live_calls += 1
                    return LLMResult(text, parsed, model, pt, ct, cost_usd, lat, False, key)
                except urllib.error.HTTPError as exc:
                    err_body = ""
                    try:
                        err_body = exc.read().decode("utf-8", errors="replace")
                    except Exception:
                        pass
                    last_err = RuntimeError(f"HTTP {exc.code} for {model}: {err_body[:400]}")
                    # Auto-adapt body on known 400 parameter incompatibilities
                    if exc.code == 400:
                        modified = False
                        low = err_body.lower()
                        if "reasoning" in low and "reasoning" in body:
                            body.pop("reasoning", None)
                            modified = True
                        if "response_format" in low and "response_format" in body:
                            body.pop("response_format", None)
                            modified = True
                        if "temperature" in low and "temperature" in body:
                            body.pop("temperature", None)
                            modified = True
                        if modified:
                            raw_bytes = canonical_json(body).encode("utf-8")
                            continue
                        raise last_err
                    if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < self.max_retries:
                        wait_s = min(30.0, (1.5 ** attempt) * 1.5 + random.uniform(0.1, 0.8))
                        time.sleep(wait_s)
                        continue
                    raise last_err
                except ValueError as exc:
                    # JSON parse failure — retry once or twice with fresh sample
                    last_err = exc
                    if attempt + 1 < min(3, self.max_retries):
                        time.sleep(0.5 + random.uniform(0.0, 0.5))
                        continue
                    raise
                except (urllib.error.URLError, TimeoutError, RuntimeError, OSError) as exc:
                    last_err = exc
                    if attempt + 1 < self.max_retries:
                        wait_s = min(30.0, (1.5 ** attempt) * 1.5 + random.uniform(0.1, 0.8))
                        time.sleep(wait_s)
                        continue
                    raise
        finally:
            if not recorded:
                self.ledger.release_only(est_usd)
        raise RuntimeError(f"Exhausted retries for {model}: {last_err}")

    def complete_json_safe(
        self,
        *,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 1024,
        tag: str = "default",
        cache_salt: str = "",
        default: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[LLMResult]]:
        """Call complete with json_mode=True, retrying once without strict response_format if needed."""
        try:
            res = self.complete(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=True,
                tag=tag,
                cache_salt=cache_salt,
            )
            if res.parsed is not None:
                return res.parsed, res
        except Exception:
            pass
        try:
            res = self.complete(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=False,
                tag=tag,
                cache_salt=cache_salt + ":fallback_plain",
            )
            parsed = extract_json_object(res.text)
            res.parsed = parsed
            return parsed, res
        except Exception:
            return default, None
