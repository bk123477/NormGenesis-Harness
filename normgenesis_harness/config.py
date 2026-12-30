"""Configuration, model roster, verified OpenRouter pricing, and budget caps."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Tuple

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = ROOT / "outputs"
CACHE_DB_PATH = OUTPUTS_DIR / "cache.sqlite"
PAPER_DIR = ROOT / "paper"
GENERATED_TEX_DIR = PAPER_DIR / "generated"
FIGURES_DIR = PAPER_DIR / "figures"

# Strict global hard cap for all OpenRouter API spend in this repository.
MAX_BUDGET_USD = 6.40
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Fallback .env path from sibling NormGenesis-Evo repo (read-only).
FALLBACK_ENV_FILE = ROOT.parent / "NormGenesis-Evo" / ".env"

# Candidate generator models (5 distinct families/origins).
# Verified via scripts/smoke_test.py; KT Mi:dm 3.0 Pro added in v2 as Korean sovereign flagship.
GENERATOR_MODELS: Dict[str, str] = {
    "solar": "upstage/solar-mini-4-5",
    "qwen": "qwen/qwen4-35b-a3b",
    "gemma": "google/gemma-4-31b-it",
    "deepseek": "deepseek/deepseek-v4.1-flash-1214",
    "midm": "kt/midm-k-3.0-pro",
}

GENERATOR_FALLBACKS: Dict[str, list[str]] = {
    "solar": ["upstage/solar-pro4"],
    "qwen": ["qwen/qwen3.7-flash", "qwen/qwen3.5-9b"],
    "gemma": ["google/gemma-4-26b-a4b-it", "google/gemma-3-12b-it"],
    "deepseek": ["deepseek/deepseek-v4-flash", "deepseek/deepseek-v3.2"],
    "midm": ["upstage/solar-pro4"],
}

PRIMARY_MODELS = ["solar", "qwen"]
CROSS_MODELS = ["gemma", "deepseek"]
KOREAN_SOVEREIGN_MODEL = "midm"

# Two independent cross-family judges (ZERO overlap with generator families).
# Verified via scripts/smoke_test.py (openai/gpt-5-nano returned empty response, switched to verified fallback claude-haiku-5.5).
JUDGE_MODELS: Dict[str, str] = {
    "nemotron": "nvidia/nemotron-3.5-lightning",
    "haiku": "anthropic/claude-haiku-5.5",
}

JUDGE_FALLBACKS: Dict[str, list[str]] = {
    "nemotron": ["nvidia/nemotron-3-super-120b-a12b"],
    "haiku": ["openai/gpt-4o-mini"],
}

# Fixed user simulator for Study 3 Live V2R (independent of both judge models).
USER_SIM_MODEL = "google/gemini-2.5-flash-lite"
USER_SIM_FALLBACKS = ["qwen/qwen3.7-flash", "mistralai/mistral-small-3.2-24b-instruct"]

# Verified conservative pricing table (USD per 1M tokens: (prompt, completion)).
# Exact billed cost from OpenRouter response/usage is used when returned;
# this table is used for pre-call budget reservation and fallback cost computation.
MODEL_PRICING_PER_M: Dict[str, Tuple[float, float]] = {
    "upstage/solar-mini-4-5": (0.030, 0.120),
    "upstage/solar-pro4": (0.150, 0.600),
    "kt/midm-k-3.0-pro": (0.200, 0.800),
    "qwen/qwen4-35b-a3b": (0.020, 0.150),
    "qwen/qwen3.7-flash": (0.030, 0.130),
    "qwen/qwen3.5-9b": (0.085, 0.125),
    "google/gemma-4-31b-it": (0.080, 0.133),
    "google/gemma-4-26b-a4b-it": (0.064, 0.191),
    "google/gemma-3-12b-it": (0.050, 0.150),
    "google/gemma-3-4b-it": (0.050, 0.100),
    "meta-llama/llama-3.1-8b-instruct": (0.020, 0.040),
    "meta-llama/llama-3.3-70b-instruct": (0.590, 0.790),
    "qwen/qwen3-235b-a22b-2507": (0.090, 0.550),
    "deepseek/deepseek-v4.1-flash-1214": (0.020, 0.100),
    "deepseek/deepseek-v4-flash": (0.090, 0.180),
    "deepseek/deepseek-v3.2": (0.260, 0.380),
    "nvidia/nemotron-3.5-lightning": (0.050, 0.160),
    "nvidia/nemotron-3-super-120b-a12b": (0.075, 0.400),
    "openai/gpt-5-nano": (0.050, 0.400),
    "anthropic/claude-haiku-5.5": (0.100, 0.500),
    "openai/gpt-4o-mini": (0.150, 0.600),
    "google/gemini-2.5-flash-lite": (0.100, 0.400),
    "mistralai/mistral-small-3.2-24b-instruct": (0.075, 0.250),
}

MODEL_LABELS: Dict[str, str] = {
    "solar": "Solar-Mini-4.5",
    "qwen": "Qwen4-35B-A3B",
    "gemma": "Gemma-4-31B",
    "deepseek": "DeepSeek-V4.1-Flash",
    "midm": "KT-Mi:dm-3.0-Pro",
    "gemma4b": "Gemma-3-4B",
    "llama8b": "Llama-3.1-8B",
    "llama70b": "Llama-3.3-70B",
    "qwen9b": "Qwen3.5-9B",
    "qwen235b": "Qwen3-235B-A22B",
    "solar_pro4": "Solar-Pro-4",
    "nemotron": "Nemotron-3.5-Lightning",
    "haiku": "Claude-Haiku-5.5",
    "gemini_direct": "Gemini-Direct",
}

SYNTH_HARNESSES = [
    "H0_Raw",
    "H1_TTS",
    "H2_Contract",
    "H3_V2R_FSM",
    "H4_DetVerify",
    "H5_Full",
    "H6_GatedHybrid",
]

ANCHOR_SYNTH_HARNESSES = ["H0_Raw", "H1_TTS", "H5_Full", "H6_GatedHybrid"]

AGENT_HARNESSES = [
    "A0_RawAgent",
    "A1_TTS_Agent",
    "A2_ProfileOnly",
    "A3_ScopeGated",
    "A4_RegisterLock",
    "A5_FullAgentHarness",
]

ANCHOR_AGENT_HARNESSES = ["A0_RawAgent", "A1_TTS_Agent", "A5_FullAgentHarness"]


def load_openrouter_api_key() -> str:
    """Load OpenRouter API key from env or fallback read-only .env file without printing it."""
    for var in ("OPENROUTER_API_KEY", "NGE_API_KEY"):
        val = os.environ.get(var, "").strip()
        if val:
            return val
    for env_path in (ROOT / ".env", FALLBACK_ENV_FILE):
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k in ("OPENROUTER_API_KEY", "NGE_API_KEY") and v:
                    return v
    raise RuntimeError(
        "OpenRouter API key not found. Set OPENROUTER_API_KEY or ensure NGE_API_KEY exists in sibling .env."
    )


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Compute conservative USD cost from token counts using MODEL_PRICING_PER_M."""
    if model not in MODEL_PRICING_PER_M:
        # Conservative default for unknown cheap models: $0.25/$1.00 per M
        pr, cp = 0.25, 1.00
    else:
        pr, cp = MODEL_PRICING_PER_M[model]
    return (prompt_tokens * pr + completion_tokens * cp) / 1_000_000.0
