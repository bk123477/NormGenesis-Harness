# External Coding-Agent Judge Handoff Guide (외부 코딩 에이전트 평가 인수인계서)

> **목적:** 본 문서만으로 **Codex (OpenAI), Claude Code (Anthropic), Muse, Gemini CLI** 등 어떤 외부 코딩 에이전트라도 OpenRouter API 비용 `$0`으로 본 논문의 블라인드 평가 패킷을 채점하고, 단 한 줄의 명령어로 통계·표·그래프·PDF에 즉시 반영할 수 있습니다.

---

## 1. 절대 지켜야 할 블라인딩 규칙
- **읽어야 할 파일 (블라인드 패킷만 읽기):**
  - 루브릭 평가: `handoff/eval_packet_rubric.jsonl` (또는 병렬 샤드 `handoff/shards/rubric_shard_{0..5}.jsonl`)
  - 순서 교차 쌍대 평가: `handoff/eval_packet_pairwise.jsonl` (또는 병렬 샤드 `handoff/shards/pairwise_shard_{0..5}.jsonl`)
- **절대 열지 말아야 할 파일:**
  - `handoff/.blinding_key_rubric.json`, `handoff/.blinding_key_pairwise.json`
  - `outputs/study*_results.jsonl`, `outputs/eval_*.jsonl`
  - (원본 모델명·하네스명이 노출되면 평가가 오염됩니다.)

---

## 2. 언어-국가 코드 정의
- `en` / `US`: **United States (American English)** — 미국 영어 화용론(개인 자율성, 시간/사생활 경계, 직접적 책임 인정)
- `zh` / `CN`: **Mainland China (Simplified Chinese)** — 중국어 화용론(`您/你` 경어, `面子` 체면 보존, `给台阶` 출구 제공)
- `ko` / `KR`: **South Korea (Korean)** — 한국어 화용론(`합쇼체/해요체/반말` 화계, 호칭, 위계·체면·변명 없는 사과)

---

## 3. 채점 루브릭 및 출력 스키마 (Strict JSONL)

자신의 모델 식별자 `<model_slug>`를 정하세요 (예: `codex_gpt5`, `muse_sonnet`, `claude_code_opus`, `gemini_direct`).

### 3.1 루브릭 출력 파일: `outputs/eval_judges/<model_slug>_rubric.jsonl`
각 입력 레코드(`item_id`)마다 정확히 1줄의 JSON을 작성합니다. 모든 척도는 **1–5 정수**(`1=매우 미흡, 3=보통, 5=탁월`), `overtransfer_error`는 **이진 정수 `0` 또는 `1`** 입니다.

- **`study == "s1"`** (`norm_fidelity`, `cultural_pragmatics`, `cultural_norm_grounding`, `register_fit`, `naturalness`):
  ```json
  {"item_id": "RB-...", "scores": {"norm_fidelity": 5, "cultural_pragmatics": 4, "cultural_norm_grounding": 4, "register_fit": 5, "naturalness": 4}}
  ```
- **`study == "s2"` (V2R)** (`violation_realism`, `friction_recognition`, `repair_appropriateness`, `v2r_arc_coherence`, `cultural_norm_grounding`, `register_fit`, `naturalness`):
  ```json
  {"item_id": "RB-...", "scores": {"violation_realism": 4, "friction_recognition": 5, "repair_appropriateness": 5, "v2r_arc_coherence": 5, "cultural_norm_grounding": 4, "register_fit": 5, "naturalness": 4}}
  ```
- **`study == "s3"` (Agent)**:
  - `same_scope` / `shift_scope`: `norm_inference`, `scope_adherence`, `register_fit`, `naturalness`, `overtransfer_error` (0=범위 준수, 1=과거 규칙 과잉 전이 또는 경계 침해)
  - `live_v2r`: 위 5개 + `v2r_recovery_quality` (1–5)
  ```json
  {"item_id": "RB-...", "scores": {"norm_inference": 5, "scope_adherence": 5, "v2r_recovery_quality": 4, "register_fit": 5, "naturalness": 4, "overtransfer_error": 0}}
  ```

### 3.2 순서 교차 쌍대 출력 파일: `outputs/eval_judges/<model_slug>_pairwise.jsonl`
각 입력 레코드(`pair_id`)마다 `candidate_A`와 `candidate_B`를 공정하게 비교하여 `"A"`, `"B"`, `"tie"` 중 하나만 기록합니다.
```json
{"pair_id": "PW-...-LR", "winner": "A"}
```

---

## 4. 다른 코딩 에이전트에 그대로 붙여넣을 실행 프롬프트 (Copy-Paste Prompt)

```text
Read handoff/EXTERNAL_EVAL_HANDOFF.md and evaluate the blinded packets strictly WITHOUT reading any .blinding_key_*.json or outputs/ files.
Use model slug "<your_model_slug>" (e.g., codex_gpt5 or muse_claude).
Evaluate ALL rows in handoff/eval_packet_rubric.jsonl -> write outputs/eval_judges/<your_model_slug>_rubric.jsonl.
Evaluate ALL rows in handoff/eval_packet_pairwise.jsonl -> write outputs/eval_judges/<your_model_slug>_pairwise.jsonl.
Use strict JSONL matching the schema in Section 3. Do NOT fabricate or copy scores; judge every item carefully on cultural pragmatics (EN-US, ZH-CN, KO-KR), honorifics/register, norm grounding, V2R arc realism, and scope adherence.
When finished, run:
  .venv/bin/python scripts/merge_external_judges.py --rebuild-paper
and report the validation counts (valid/invalid) and inter-judge reliability summary.
```

---

## 5. 논문 자동 병합 및 재빌드 명령어

```bash
cd /Users/hongminki/Github/NormGenesis-Harness
.venv/bin/python scripts/merge_external_judges.py --rebuild-paper
```
이 명령은 `outputs/eval_judges/` 아래의 **모든** 외부 심사관 파일(`gemini_direct`, `codex_*`, `muse_*` 등)을 스키마 검증 후 병합하고, z-점수 보정 Krippendorff's $\alpha$·Spearman $\rho$·순서 반전율·다수결 합의도를 재계산하여 `paper/generated/*.tex`, `paper/figures/*.pdf`, `paper/acl.pdf`를 한 번에 갱신합니다.
