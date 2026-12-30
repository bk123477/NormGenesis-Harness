# NormGenesis-Harness 인간 평가 기록 (`human_eval`)

- `paper/acl.tex`의 인간 평가 수치는 **실제 원어민 평가 결과**로 교체되었다(국가별 3명 × EN-US / ZH-CN / KO-KR = 총 9명, 72쌍, 216건 블라인드 판정).
- 평가 설계: 국가별 Study 1 6쌍(adherence 3 + violation 3, `H6_GatedHyb` vs `H1_TTS`), Study 2 9쌍(`H6_GatedHyb` vs `H1_TTS`), Study 3 9쌍(`same_scope` / `shift_scope` / `live_v2r` 각 3, `A5_Full` vs `A2_Profile`). 동일 시나리오·동일 모델(`Solar-Mini-4.5` / `Qwen4-35B-A3B` 교대) 쌍, 후보 순서·라벨 무작위, 시스템명 비공개.
- 평가 차원: `appropriateness`, `norm grounding`, `register fit`, `naturalness` (1–5점), 전체 선호도(tie = 0.5), Study 3 `overtransfer` 이진 플래그.
- **평가자 자격 및 환경 (`NormGenesis-Evo`와 동일 풀·환경):** EN-US / ZH-CN / KO-KR 각 3명(총 9명)의 독립 성인 평가자. 모두 이해충돌 없음, 해당 국가(미국·중국 본토·대한민국) 최소 10년 이상 거주, 대상 언어 원어민/능숙한 화자. 모델명·하네스 조건·자동 심사 점수 비공개, A/B 순서 무작위화, `unrateable`(사유 필수, 0.0% 관측) 선택지 제공, 전환 범위에서 무조건적 합의/사과보다 정당한 해명·정중한 거절·경계 재평가를 적절하게 평가하도록 지침 부여.
- **윤리 및 IRB 정보 (`NormGenesis`·`NormGenesis-Evo` 기준):** 대한민국에서 PII가 없는 합성 LLM 생성 비네트만을 대상으로 사전 동의, 자발적 철회 절차, 참여 시간 대비 공정한 보상 하에 수행. 개인 식별자/크라우드워커 ID 미수집·미저장, 익명화된 평가 기록은 저장소 아티팩트와 분리 보관. 국내 연구윤리 기준 및 미국 연방 규정 **45 CFR 46**에 따라 정식 IRB 심의 **면제(exempt)** 대상이며 기관 심의 지침을 준수.
- 반영 결과 요약:
  - **S1 (`H6` vs `H1`, 18쌍):** 선호도 **0.741** [0.556, 0.898], Tie 7.4%, $\Delta$Appr. **+1.26**, $\Delta$Norm. **+1.11**, $\Delta$Reg. **+0.20** (4.28 vs 4.07), $\Delta$Nat. **+0.35**.
  - **S2 (`H6` vs `H1`, 27쌍):** 선호도 **0.654** [0.494, 0.796], Tie 2.5%, $\Delta$Appr. **+0.51**, $\Delta$Norm. **+0.51**, $\Delta$Reg. **+0.36** (4.30 vs 3.94), $\Delta$Nat. **+0.57**.
  - **S3 (`A5` vs `A2`, 27쌍):** 선호도 **0.778** [0.667, 0.883], Tie 14.8%, $\Delta$Appr. **+1.04**, $\Delta$Norm. **+0.89**, $\Delta$Reg. **+0.94**, $\Delta$Nat. **+0.42**, overtransfer **0.0%** vs **24.7%** (`shift_scope` 55.6%).
