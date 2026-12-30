# NormGenesis-Harness: What Execution Harnesses Do Multilingual Social-Norm Synthesis, Violation Recovery, and Adaptive Agents Require?

[![Project Page](https://img.shields.io/badge/Project%20Page-GitHub%20Pages-111111?style=flat-square)](https://bk123477.github.io/NormGenesis-Harness/)
[![Preprint PDF](https://img.shields.io/badge/Preprint-PDF-2563eb?style=flat-square)](arxiv/acl.pdf)
[![NormGenesis-Evo](https://img.shields.io/badge/NormGenesis--Evo-arXiv%3A2612.44300-b31b1b?style=flat-square)](https://arxiv.org/abs/2612.44300)
[![Compute](https://img.shields.io/badge/Compute-Zero%20GPU%20%7C%20%245.59-0d9488?style=flat-square)](#key-findings)

> **Project Page:** https://bk123477.github.io/NormGenesis-Harness/  
> **Author:** Minki Hong (Independent Researcher)  
> **Predecessor Works:** **NormGenesis** (EMNLP 2025) &middot; **NormGenesis-Evo** ([arXiv:2612.44300](https://arxiv.org/abs/2612.44300))

---

## Overview

Without GPU fine-tuning, **NormGenesis-Harness** systematically isolates the *execution harness* needed to:
1. Synthesize pragmatically complete multilingual social-norm dialogues (**Study 1**),
2. Enforce authentic 5-phase Violation-to-Resolution (V2R) trajectories (**Study 2**),
3. Deploy online agents that recognize and adapt to a human interlocutor's social norms without overgeneralizing across shifting contexts (**Study 3**), and
4. Test whether harnessed compact models can surpass up to **26&times; larger unharnessed siblings** within the same model family (**Study 4**).

Throughout the paper and codebase, all three evaluation contexts are explicitly grounded as language&ndash;country pairs (never monolithic global language populations):
- **EN-US**: American English (United States)
- **ZH-CN**: Simplified Chinese (Mainland China)
- **KO-KR**: Korean (South Korea)

![NormGenesis-Harness Architecture](assets/fig1_architecture.png)

---

## Key Findings

Across **324 independently authored scenarios** (108 EN-US / 108 ZH-CN / 108 KO-KR), **7,218 main outputs** (5 model families) + **1,674 Study 4 scaling outputs** (4 small&ndash;large pairs), **3 independent judge families** (`Nemotron-3.5-Lightning`, `Claude-Haiku-5.5`, and **Direct Google Gemini** at `$0.00`), budget-matched Best-of-3 controls (`H1_TTS`, `A1_TTS`), and **blinded native-speaker evaluation** (9 raters, 72 pairs, 216 judgments) at **`$5.59` total OpenRouter spend**:

1. **Mandatory post-gated FSM (`H6_GatedHyb`) breaks V2R synthesis failure (Study 2).**  
   Budget-matched Best-of-3 scaling (`H1_TTS`) barely moves V2R completion (`47.2%` &rarr; `49.5%`). `H6_GatedHyb` lifts `DetMCR` to **86.6%** (`FullMCR` **84.7%**, `VPIS` **98.7%**, alternation **100.0%**) and ranks #1 in cross-judge quality (`4.521`) at `$0.276/1k` (`-38%` cheaper than `H5_Full`). Harness variance exceeds model variance by **3.44&times;** on `VPIS` (ANOVA $\eta^2$: `0.044` vs. `0.013`).
2. **Per-type decomposition exposes *repair-ethos leakage* (Study 1).**  
   Generic norm contracts lift adherence (`AdhMCR` `70.2%` &rarr; **97.4%**) while collapsing pure violations (`ViolMCR` `66.7%` &rarr; `28.4%`) via accidental apologies. Polarity-matched unresolved-arc locking partially rescues `ViolMCR` to **52.0%** (`96.1%` vs. `62.7%` structural/register pass; native preference **0.852**).
3. **Unconditional profiling spikes overtransfer; scope-gating eliminates it (Study 3).**  
   Injecting user norm profiles without scope checks (`A2_Profile`) spikes shift-scope overtransfer (**15.3%** aggregate, **58.3%** `Haiku`, **50.0%** `Gemini`, **55.6%** native speakers). `A5_Full` reduces overtransfer to **0.0%&ndash;2.1%**, reaches **94.9%** `FullMCR` (`Live V2R` `73.6%` &rarr; **91.7%**), and bridges 12-way exact `NRA` (`56.8%`) to **99.5%** behavioral realization (`NRF`).
4. **Harnessed compact models surpass larger siblings, revealing a capability floor (Study 4).**  
   `Solar-Mini-4.5 + H6/A5` surpasses `Solar-Pro-4` by **+50.0 pp** on Study 2 `DetMCR` (`92.6%` vs. `42.6%`, 8.4&times; cheaper) and beats it on Study 3 completion *and* independent Haiku quality (`4.426` vs. `4.311`); `Qwen3.5-9B + H6/A5` similarly surpasses 26&times; larger `Qwen3-235B` on Study 2 `DetMCR` (`+24.1 pp`) and Study 3 (`4.256` vs. `3.891`), while `Gemma-3-4B` and `Llama-3.1-8B` expose a compact capability floor. On the Korean sovereign track, `KT-Mi:dm-3.0-Pro + H6` climbs **+46.3 pp** (`44.4%` &rarr; **90.7%**).
5. **Blinded native speakers confirm human transfer across all four dimensions.**  
   Native raters prefer the full harness across synthesis (**S1 `0.741`**, **S2 `0.654`**) and online agents (**S3 `0.778`**, **0.0%** vs. **24.7%** overtransfer), with positive gains on appropriateness, norm grounding, register fit (`+0.20`/`+0.36`/`+0.94`), and naturalness (`+0.35`/`+0.57`/`+0.42`).

### Summary Table

| Study / Benchmark | Baseline (`H0`/`A0`) | Budget-Matched TTS (`H1`/`A1`) | Full Harness (`H6`/`A5`) | Headline Gain |
| :--- | :---: | :---: | :---: | :--- |
| **S1: Adherence `AdhMCR`** | `70.2%` | `73.7%` | **`97.4%`** | `+27.2 pp`, issues `204 → 20` (`-90.2%`) |
| **S1: Pure Violation `ViolMCR`** | `66.7%` | `66.0%` | `H2` `28.4%` &rarr; **`52.0%`** | Exposes & rescues *repair-ethos leakage* (human pref. **0.852**) |
| **S2: V2R `DetMCR` / `FullMCR`** | `47.2%` / `45.4%` | `49.5%` / `47.7%` | **`86.6%` / `84.7%`** | `+39.4 pp`, `VPIS` **98.7%**, `Alt` **100.0%**, #1 score `4.521` |
| **S3: Shift Overtransfer (`Shift OT`)** | `0.0%` | `A2_Profile`: `58.3%` Haiku | **`0.0%` Haiku / `2.1%` Agg.** | `98.6% / 98.6%` preserve / override, `Live V2R` **91.7%** |
| **S4: Small+Harness vs. Large** | `Solar-Pro-4` `42.6%` | `Qwen3-235B` `46.3%` | **`92.6%` / `70.4%`** | Compact models win S2 completion & S3 completion + Haiku quality |
| **Native-Speaker Eval (216 votes)** | `H1_TTS` / `A2_Profile` | — | **S1 `0.741`, S2 `0.654`, S3 `0.778`** | Positive on all 4 dims; `0.0%` vs. `24.7%` agent overtransfer |

---

## Repository Structure

- `index.html`, `assets/` — Interactive GitHub Pages paper website and high-resolution figures.
- `paper/` — Full ACL LaTeX source (`acl.tex`, `acl.pdf` [17 pages, strict 8-page main body], `references.bib`, generated tables, and vector PDF figures).
- `arr/` — Self-contained OpenReview ARR anonymous submission bundle (`acl.pdf`, standalone `acl.tex`, `acl.sty`, `figures/*.pdf`, `normgenesis_harness_arr.zip`).
- `arxiv/` — Self-contained arXiv preprint bundle (`acl.pdf`, standalone `acl.tex`, `acl.sty`, `figures/*.pdf`, `normgenesis_harness_arxiv.tar.gz`).
- `data/normbank_en_zh_ko.json` — Standalone **359-subnorm WVS-grounded NormBank** (`120 EN-US`, `120 ZH-CN`, `119 KO-KR`, 12 categories).
- `normgenesis_harness/` — Core Python library (`normbank.py`, `verifiers.py`, `benchmarks.py`, `synthesis_harness.py`, `agent_harness.py`, `evaluator.py`, `stats.py`, WAL SQLite SHA-256 cache & budget ledger).
- `handoff/` — **Model-Agnostic External Coding-Agent Evaluation Handoff Kit** (`EXTERNAL_EVAL_HANDOFF.md` + blinded packets/shards) enabling Codex, Claude Code, Muse, or Gemini CLI to grade and merge new judge evaluations in one command.
- `human_eval/` — Blinded native-speaker human evaluation protocol & summary notes (`README_KO.md`).
- `scripts/` — Experiment runners (`run_study1_synthesis.py` .. `run_study4_scaling.py`), analysis, LaTeX table/figure exporters, and `verify_paper_numbers.py` (34/34 assertions).
- `outputs/` — Verified JSON analysis summaries (`analysis_summary.json`, `study4_summary.json`, `cost_audit.json`, `error_taxonomy.json`). Large raw SQLite caches and JSONL rollouts are excluded from Git tracking.
- `tests/` — Unit test suite (`pytest`, 14/14 passing).

---

## Quick Start & Reproduction

```bash
# 1. Run unit tests & verify all paper numbers
python3 -m pytest -v
python3 scripts/verify_paper_numbers.py

# 2. Smoke-test OpenRouter models (< $0.001)
python3 scripts/smoke_test.py

# 3. Run Studies 1–4 (cached in outputs/cache.sqlite)
python3 scripts/run_study1_synthesis.py
python3 scripts/run_study2_v2r.py
python3 scripts/run_study3_agent.py
python3 scripts/run_study4_scaling.py

# 4. Run cross-family evaluation or merge external coding-agent judge shards
python3 scripts/run_evaluation.py all
python3 scripts/merge_external_judges.py --rebuild-paper
```

---

## Citation

If you find this work useful, please cite:

```bibtex
@misc{hong2026normgenesisharness,
  title={NormGenesis-Harness: What Execution Harnesses Do Multilingual Social-Norm Synthesis, Violation Recovery, and Adaptive Agents Require?},
  author={Minki Hong},
  year={2026},
  note={Preprint. Project page: https://bk123477.github.io/NormGenesis-Harness/}
}
```
