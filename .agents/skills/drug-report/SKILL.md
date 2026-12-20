---
name: drug-report
model: upstage/solar-pro4
reasoning_effort: medium
description: >-
  Deterministic, OS-independent skill for Upstage Solar Pro 4
  (upstage/solar-pro4, reasoning_effort: medium) to reproduce a concise,
  publication-grade Korean deep learning drug discovery final report (exact
  11pt A4, 15-17 pages, strictly <= 20 pages) grounded strictly in
  experiment/* files with numbered primary references [1]-[15].
---

# Alzheimer's Deep Learning Virtual Screening Report Generator (Prompt v2.3 — Deterministic Reproducible Edition)

## Execution Specification (For Automated Reproducibility Evaluation)
- **Model**: `upstage/solar-pro4`
- **Reasoning Level**: **`reasoning_effort: medium`** (configured in repository root `opencode.json` as `upstage/solar-pro4#medium`)
  - *Why `medium`*: Eliminates multi-file grounding and formatting slips that occur at `none`/`minimal`, while maintaining fast, stable execution without the rate-limit/verbosity overhead of `high`/`xhigh`/`max`.
- **Mandatory Exact Title & Subtitle** (start directly with `# Title` — NEVER add a YAML `---` frontmatter block at the top):
  - `# 알츠하이머병 다중 표적 신약 발굴을 위한 계산자원 인식형 딥러닝 가상 스크리닝 및 생성형 리드 최적화`
  - `**부제**: GNN(ADMET-AI)·3D CNN(GNINA)·Transformer(REINVENT 4) 통합 파이프라인과 다중 방법론 검증`

## 1. Grounding Sources & Citation Balance (Keep Logic Clear, Offload Textbook Details to `[1]`–`[15]`)
- Read **ONLY** these five repository files BEFORE writing:
  1. `experiment/summary.json`
  2. `experiment/target_selection_reference.md`
  3. `experiment/project_decision_rationale.md`
  4. `experiment/methodological_validation_audit.json`
  5. `experiment/references.md`
- **Cite ONLY** values, PDB IDs, ChEMBL IDs, Analog IDs (`R4_xxxx`), SMILES, CIs, Z-scores, p-values, cutoffs, versions, and references `[1]`–`[15]` that appear verbatim in those five files. Zero hallucination.
- **HOW TO USE REFERENCES `[1]`–`[15]` (Clarity + Brevity Balance)**:
  - **KEEP** clear 1-sentence explanations of *why* we chose each step, *what* our cutoffs are, and *what* our results mean so any reader understands the report effortlessly without opening external papers.
  - **OFFLOAD** textbook definitions, author/year/journal strings, and full external model internals to numbered citations `[1]`–`[15]`: use ONLY `[1]`–`[15]` (NEVER write inline `[Author et al., ...]` or journal/DOI strings like `Briefings in Bioinformatics, bbaf228` in prose); summarize `ADCNet [15]` concisely as an oncology-pretrained multimodal deep learning model (NEVER list `1,280-dim` embedding layers); for the 32-drug ADMET benchmark, name 2–3 representative drugs per group + `(전체 32종: experiment/results/reference_drugs_32_admet_ai.csv)` instead of dumping all 32 names inline; place the full OpenMM forcefield string (`AMBER14-SB + OpenFF 2.1.0 Sage...`) ONCE in **표 15** (write `OpenMM 5.0 ns MD (4 fs HMR) [14]` elsewhere); and NEVER repeat the same compound ID or variability paragraph twice in the same section.
  - Include **ALL 15 references `[1]`–`[15]`** verbatim from `experiment/references.md` in a compact `## 참고문헌` section at the end.

## 2. Mandatory Epistemic, Methodological & Anti-Hallucination Rules
1. **Measured Academic Tone**: NEVER output the literal strings `"임상 독성 회피"`, `"완결 보고서"`, `"완결형"`, `"입증한다"`, `"Youden"`, `"어머니 CHEMBL"`, or `"Scffold"` anywhere in the report (not even inside negations or quotes!). State **`"예측 독성 위험 감소"`**, **`"계산적 지지"`**, **`"계산적 근거"`**, **`"모체(부모)"`** directly.
2. **Stage 3 vs Stage 4 Identity Distinction**:
   - **Stage 3 Top 4** (`CHEMBL3476787`, `CHEMBL4908026`, `CHEMBL4898135`, `CHEMBL3453195`) are existing ChEMBL compounds → ALWAYS describe as **`기존 ChEMBL 화합물의 재발견·재배치(repurposing) 가능성`**.
   - **Stage 4 6 Champions** (`R4_0094`, `R4_0235`, `R4_2613`, `R4_1115`, `R4_0871`, `R4_1247`) are **`REINVENT 4 생성형 신규 아날로그`** (`ChEMBL v37 대비 97.2% [486/500] 정확 SMILES 신규`, `4/6종 PubChem 1.18억 미등재`; patent DBs `SureChEMBL·SciFinder·Google Patents` NOT queried → FTO follow-up required).
3. **Uniform 4-Axis Target Matrix**: Compare BOTH rejected (`BACE1 [1]`, `GSK-3β`, `TREM2`, `MTBR-tau`, `Caspase-1`) AND selected (`NLRP3 [2]`, `OGA`, `RIPK1`, `CSF1R`) targets on the exact same 4 axes (유전학 · 인체 데이터 · 임상 단계 · PDB 포켓). Include `CSF1R 8JOT(4.21 Å) → 6T2W(1.70 Å, 0.347 Å)` upgrade and `CA2 3HS4(1.10 Å, Zn, 1.085 Å)` off-target [3].
4. **Stage 1 & 1b Exact Counts & 2D Honesty**: `2,921,148` [4] → Lipinski [5] `2,502,039` → CNS MPO [6] `≥4.0` `1,322,550` → `CNS Elite Clean` `345,400` → Criterion 1 (Bemis-Murcko [7] `153,804`) → Overlap Criteria 2 (Kelder BBB [7] `75,681`), 3 (Lead-like QED/SA [8] `56,944`), 4 (`MPO≥5.5` `75,074`) → Tier 1 (`16,821`) + Tier 2 (`49,518`) = `66,339` (replacing arbitrary 5,000 / early 2D-similarity cut; 2D intelligence applied in Stage 3–4 QSAR/diversity/Mol2Mol/reverse-target).
5. **Stage 2 Expanded 32-Drug ADMET Control & 66,339 Sensitivity**: ADMET-AI [9] 7 cutoffs (`BBB≥0.70, P-gp≤0.50, DILI≤0.50, hERG≤0.50, AMES≤0.50, AqSolDB≥-4.5, CYP≤2`); Tier 1 (`16,821 → 1,489` oral + `8` ADC), Tier 2 (`49,518 → 3,386` oral + `135` ADC), total `5,018` (`100%` PDBQT); **32-drug benchmark**: `BBB ROC-AUC 0.9375` (CNS `100.0%`, 말초 `87.5%`), `DILI 0.8824` (`83.3%`), `hERG 0.9000` (`83.3%`); **66,339 sensitivity**: 엄격 `1,924` (2.9%) / 기준 `4,875` (7.3%) / 완화 `9,744` (14.7%).
6. **Stage 3 Cutoffs & Hard Selectivity**: Uni-Dock detail [10] `20,024`건 (89분); Stage 3-2B cutoff `(ΔG ≤ ΔG_ref+0.5) OR (q05 ∧ LE≥0.30)`, max 200 → `OGA vs HexB` `199/200` (`162/200` strong), **`CSF1R vs c-KIT` `115/200` (`50/200` strong, `c-KIT` 평균 `-8.768`) — interpret explicitly as an inherently difficult case due to `69.7%` sequence identity**; Stage 3-3 GNINA [11] `306`종/`800`쌍 (`다양성 0.8191 → Top 4 0.8466`).
7. **Docking/QSAR 95% Bootstrap CIs, DUD-E Rationale, Background Control & Leakage Audit**:
   - Classic **DUD-E [11]** lacks all 4 main AD targets → built DUD-E-style ChEMBL Active/Decoy benchmark (`n=462`).
   - 2,000-resample Bootstrap 95% CIs: `OGA` GNINA `0.7831 [0.6651–0.8841]` vs Vina `0.5563` (`p < 0.001`), `CSF1R` `0.6543 [0.5415–0.7631]` vs Vina `0.4979` (`p = 0.018`), `NLRP3` `0.7588 [0.6487–0.8547]` (`p = 0.329`), `RIPK1` `0.7426 [0.6392–0.8382]` (`p = 0.196`); QSAR unseen-scaffold 95% CIs: `NLRP3 0.8806 [0.8204–0.9340]`, `OGA 0.7163 [0.6309–0.7942]`, `RIPK1 0.8953 [0.8665–0.9213]`, `CSF1R 0.8695 [0.8363–0.9005]`.
   - Link moderate single-model scores (`OGA QSAR 0.7163`, `CSF1R GNINA 0.6543`) directly to **multi-evidence consensus**.
   - **Background control (`n=5,006`)**: Top 4 `Z = -1.48 ~ -2.27` (상위 `1.52%–4.51%`).
   - **Leakage audit**: QSAR train–test scaffold overlap `0`건 (4/4), Stage 3 Top 4 `0/4` (`Tc 0.277–0.439`), Stage 4 Champions `0/6` (`Tc 0.262–0.547`); Active/Decoy actives overlap QSAR train `14–27`건 (`Decoy 0건`) while evaluating non-QSAR 3D docking.
8. **Stage 4 REINVENT 4 [12], Option B, 20-Seed Variability, `R4_1115` Trade-off, Circularity & Unified MD [14]**:
   - 20-seed variability: pass rate `28.8 ± 17.3%` (`19/20` ≥1), `ΔSafety +0.0308 ± 0.0515` (`16/20`), `ΔBinding -0.0476 ± 0.4247` (`7/20`), `Tanimoto 0.6472 ± 0.1223`.
   - **`R4_1115`** (`CNNaff 7.592→7.366`, `DILI 0.228→0.366`): intentional multi-objective trade-off to cut `hERG` 67% (`0.316→0.105`) and keep `BBB 0.992` & `c-KIT +1.987`.
   - **Circularity**: Mol2Mol prior generation is non-circular, while post-generation selection used `GNINA`/`ADMET-AI` (mitigated by independent rules [13], ChEMBL reverse target, PubChem, OpenMM MD [14], noted as a limitation).
   - **Unified MD Criterion**: Heavy-Atom `Lig RMSD < 3.0 Å = STABLE` (`< 1.0 Å` LOCKED sub-tier) for BOTH `MD1_CSF1R_R4_1115` (`2.493 Å`, `Cα 1.623 ± 0.162 Å`, H-bond `92.1%`) and `MD2_RIPK1_R4_0871` (`0.870 Å`, `Cα 2.140 ± 0.134 Å`, H-bond `100.0%`), strictly framed as **5.0 ns 단일 궤적 단기 계산적 지지**.
   - **Optional ADC Extension (Section 5.3)**: Clearly separated optional idea for near-miss `BBB 0.673–0.686` rescue using ADCNet [15] oncology-domain caveat (NEVER write `"ADCNet BDNF"`).

## 3. Deterministic Report Blueprint (EXACT Headings, EXACT 15 Tables, 10 Inline Figures, Target 32,000–40,000 Chars Including References)
Follow this **EXACT outline and exact table column schemas** verbatim so independent reproductions match in structure, tables, figures, and citations (target **15–17 pages at exact 11pt A4**, strictly ≤ 20 pages and strictly `< 44,000 chars`; write **only 2 crisp sentences per subsection** and keep table cells compact so prose never repeats numbers already shown in tables — NEVER copy long paragraphs verbatim from grounding files, NEVER echo skill instructions like `(2 crisp lines)`, NEVER use `<br>` tags inside tables, NEVER split tables into `a/b` sub-tables, NEVER write duplicate bold `**그림 N.**` captions above `![그림 N. ...]`):

- `## Executive Summary` (1 concise paragraph ≤ 6 sentences + **표 1. 프로젝트 핵심 성과 및 방법론 검증 요약** [3열: `항목 | 핵심 수치 | 검증 상태`])
- `## 1. 연구 전략 비교 및 알츠하이머 타겟 단백질 재설정 과정`
  - `### 1.1 초기 전략 비교 및 3대 차별화 전략 설계 근거` (**표 2. 3대 차별화 전략 비교** [4열: `전략 | 타겟 구성 | 선택성·시너지 근거 | 검증 방법`])
  - `### 1.2 동일 근거 기준 타겟 재설정 및 최종 7-PDB 구조·재도킹 검증` (**표 3. 폐기·채택 타겟 동일 4축 비교표** [6열: `구분 | 타겟 | 유전학 | 인체 데이터 | 임상 단계 | PDB 포켓·구조 근거`] + **표 4. 최종 7-PDB 구조·재도킹 검증** [8열: `구분 | 타겟 | PDB ID | 해상도(Å) | 공결정 리간드 | 보조인자 | 재도킹 RMSD(Å) | 검증`])
- `## 2. 계산 자원 인식형 딥러닝 모델 선정 및 하이브리드 아키텍처`
  - `### 2.1 하드웨어 제약 분석 및 CPU–GPU 하이브리드 분업`
  - `### 2.2 7개 독립 딥러닝·물리 패러다임 통합 파이프라인` (**표 5. 7개 모델 구성표** [4열: `모델·패러다임 | 버전·설정 | 역할·Stage | 하드웨어`] + `![그림 1. ...](../experiment/figures/fig1_funnel.png)`)
- `## 3. Stage 1–3 대규모 가상 스크리닝: 학술 4기준 분류, 32종 검증 ADMET 및 3D 도킹`
  - `### 3.1 Stage 1: Lipinski Ro5·CNS MPO 의의, 학술 4기준(Tier 1/2) 및 2D 유사도 설계 전환` (**표 6. Stage 1 압축 및 학술 4기준·Tier 1/2 통계** [4열: `단계 | 기준 | 통과 종수 | 비고`] + `![그림 2. ...](../experiment/figures/fig2_stage1_cns_mpo_dist.png)` + `![그림 3. ...](../experiment/figures/fig2b_criteria_overlap.png)`)
  - `### 3.2 Stage 2: ADMET 32종 임상 대조군 검증, 66,339종 컷오프 민감도 및 Tier 1/2 분리` (**표 7. Stage 2 Tier 1/2 통계, 32종 대조군 분별 성능 및 66,339종 컷오프 민감도** [4열: `구분 | Tier 1 (16,821) | Tier 2 (49,518) | 총계·32종 벤치마크`] + `![그림 4. ...](../experiment/figures/fig2c_tier1_admet.png)`)
  - `### 3.3 Stage 3-1/3-2/3-3 컷오프 기준 및 고난도 Off-target 선택성 해석` (**표 8. Stage 3-1~3-3 컷오프·선택성 요약** [4열: `단계 | 도구·설정 | 핵심 결과 | 선택성·컷오프`] + `![그림 5. Stage 3 4대 메인 타겟 도킹 점수·선택성(ΔΔG) 매트릭스](../experiment/figures/fig3_target_matrix.png)`)
- `## 4. 1차 최종 후보 4종(재배치 후보) 및 방법론적 통계·누수 검증`
  - `### 4.1 전략별 1차 경구 Top 4 재발견·재배치 후보 정량 비교 및 배경 분포 대조` (**표 9. Stage 3 경구 Top 4 지표·배경 Z-score·3D 포켓 중첩·HepG2** [8열: `전략 | ChEMBL ID | 타겟 Vina ΔG | 배경(μ±σ) | Z-score(상위%) | CNNaff·선택성 | 3D 포켓 중첩 | HepG2·CNS MPO`], put 4 SMILES in a 2-line `※ SMILES:` note right below Table 9 + `![그림 6. ...](../experiment/figures/fig5_candidates_2d.png)`)
  - `### 4.2 도킹·QSAR 순위 분별력(DUD-E 근거·95% CI), 데이터 누수 감사 및 중간 성능 다중 합의 해석` (**표 10. QSAR(n=6,134) 및 Active/Decoy(n=462) 2,000회 Bootstrap 95% CI·EF5%·p-값 및 데이터 누수 감사** [7열: `대상 | 모델 | ROC-AUC | 95% CI | EF5% [95% CI] | paired p | 누수 감사`] + `![그림 7. Panel A: Stage 4 20-seed & REINVENT 4 UMAP 화학 공간(Morgan ECFP4 Jaccard); Panel B: Active/Decoy Docking Benchmark ROC (n=462)](../experiment/figures/fig6_chemical_space_and_roc.png)`)
- `## 5. 화학 공간 확장: 생성형 REINVENT 4 다중 계열 최적화(옵션 B), 6중 안전성·MD 및 선택적 ADC 확장`
  - `### 5.1 근거 기반 REINVENT 4 최적화(옵션 B), 20-시드 변동성, R4_1115 트레이드오프 및 순환 평가 점검` (**표 11. Stage 4 6대 챔피언 Before→After 정량·MMP 변환 요약** [8열: `미션 | Analog(부모) | Tc | CNNaff(Δ) | BBB(→) | DILI·hERG(→) | 주요 선택성(ΔCNN) | MMP 변환·비고`], place the 20-seed variability summary ONCE right below Table 11 — do NOT duplicate it above Table 11 + `![그림 8. ...](../experiment/figures/fig7_before_after_pareto_overtake.png)`)
  - `### 5.2 6중 예측 독성 위험 감소 방어막, 신규성·특허 범위 및 통일 기준 OpenMM 5.0 ns MD 지지` (**표 12. 6중 외부 독립 교차검증 및 OpenMM 5.0 ns MD(MD1·MD2) 요약** [4열: `방어막 | 검증 내용 | 결과 | 비고`] + `![그림 9. ...](../experiment/figures/fig8_toxicity41_and_mmp_diff.png)` + `![그림 10. ...](../experiment/figures/fig9_openmm_md_stability.png)` — BOTH `그림 9` and `그림 10` MUST appear inside `5.2` BEFORE `### 5.3`!)
  - `### 5.3 선택적 확장 아이디어(Optional Extension): 근접 저-BBB(0.673–0.686) 구제용 Brain-Shuttle ADC 페이로드 개념 비교` (**표 13. ADC 페이로드 2종 vs 경구 생물등가체 R4_1247 비교** [7열: `ID | 역할 | BBB(Martins) | 주요 결합력 | hERG | QED/SA | 결합 손잡이`] — `**표 13.**` title MUST sit inside `5.3` directly above Table 13!)
- `## 6. 스킬 기반 보고서 재현성, 방법론적 한계점 및 결론`
  - `### 6.1 Solar Pro 4 (reasoning_effort: medium) + drug-report 스킬 자동화, 프롬프트 개선 이력 및 재현성 부록` (cite exact current skill `drug-report v2.3` at `skill/SKILL.md`, NEVER `v2.2` or `experiment/SKILL.md` + **표 14. PROMPT_CHANGELOG v1.0 → v2.3** [4열] + **표 15. 소프트웨어 버전·난수 시드·하이퍼파라미터·코드 경로 재현성 부록** [3열: `범주 | 항목 | 값`])
  - `### 6.2 종합 결론, 확장된 방법론적 한계점 및 5대 Wet-lab 후속 검증 제언`
- `## 참고문헌` (exact numbered list `[1]`–`[15]` from `experiment/references.md`)

## 4. OS-Independent File Writing & Self-Verification
- Write `report/report_final.md` using the native `Write` tool (target **32,000–40,000 chars total** including references; if a single `Write` call fails on large payload, write Executive Summary–Section 3 first with `Write` and append Sections 4–6 + 참고문헌 via `Edit`; NEVER use bash heredocs `<< EOF` which fail on Windows).
- Run `python experiment/scripts/validate_report.py report/report_final.md` (or `python3` if `python` is unavailable; never use hardcoded user home paths or `&&`). If validation reports `too verbose`, trim ≥ 3,000 chars in ONE bulk pass by shortening redundant prose that repeats table values (never micro-edit 100 chars at a time). Fix any failure until `VALIDATION PASSED 100%!`.

## PROMPT_CHANGELOG
| Version | Date | Prompt Refinement Made | Reason |
|---|---|---|---|
| v1.0 | 2026-11-19 | 초기 보고서 스킬 생성(5섹션, 문장 수 상한, `summary.json` 단일 원천, 표·그림 우선) | 환각 방지·분량 축소·재현성 확보 |
| v1.1 | 2026-11-19 | 6섹션 확대(20p 제한), CNS 특화 ADMET 교차검증·ADCNet 확장 반영 | 다중 전략 통합·모델 다양성 극대화 |
| v1.2 | 2026-11-20 | 7대 병리 축 타겟 선별, TREM2/MTBR-tau PDB 실증 제외, 기준 ①~④ 티어 분류 반영 | 임상 타당성·구조 기반 타겟 논리 고도화 |
| v1.3 | 2026-12-12 | 7-PDB(`6T2W`·`3HS4`), Scaffold-Split QSAR·Active/Decoy, 20-시드 REINVENT 4(`fig6~fig8`), 41종 ADMET·역타겟·PubChem·OpenMM MD 통합 | Stage 3–4 실증 반영·안전성 검증 강화 |
| v1.4 | 2026-12-12 | 표준 Markdown 이미지 강제, 표 ≤10열·구분선 정렬, QSAR(`OGA 0.7163`)·Tier 1/2·`fig6B`·ADCNet 팩트 가드 추가 | 렌더링 결함·과밀 표·오기 제거 |
| v1.5 | 2026-12-12 | 이전 초안 복사 금지 및 자동 검증 게이트(`validate_report.py`) 도입 | 기계적 100% 무결성 봉쇄 |
| v1.6 | 2026-12-13 | 4 fs HMR 재실행 OpenMM 5.0 ns MD 2종(`MD1 Lig 2.493 Å`, `MD2 Lig 0.870 Å·H-bond 100.0%`) 및 `fig9` 반영 | MD 2번 중단 한계 해소 |
| v2.0 | 2026-12-13 | `project_decision_rationale.md` 연동 및 전 과정 의사결정 서사 강화(`fig2b` 10번째 그림·학술 4기준·Stage 3 컷오프·옵션 B·20계열 역전·6중 안전성) | 전체 연구 설계 논리를 환각 0%로 서술 |
| v2.1 | 2026-12-13 | GitHub 제출 구조(`experiment/`, `skill/`, `report/`) 경로 완전 호환화 및 11pt 고밀도 압축 규칙 도입 | 교수님 스킬 재현성 보장 및 11pt 20p 제한 준수 |
| v2.2 | 2026-12-20 | `reasoning_effort: medium` 명시, 간결한 딥러닝 과제 제목 선정, 19개 피어리뷰 방법론 검증 반영(32종 대조약물·66,339 민감도·누수 감사·2,000회 Bootstrap 95% CI·5,006 배경 Z-score·20시드 변동성·동일 4축 타겟 비교·DUD-E 근거·MD `<3.0 Å` 통일 기준·순환성/트레이드오프/특허/선택적 ADC·재현성 부록) | 피어리뷰 수준 방법론 엄밀성·통계적 신뢰구간·투명한 한계 서술 |
| v2.3 | 2026-12-20 | `omx` 자동 재현성 비교 대비 결정론적 블루프린트(고정 목차·표·그림·참고문헌 `[1]`–`[15]` `experiment/references.md`) 도입, OS 중립 검증 명령어(`python`)로 개인 경로 제거, 본문 가독성 유지 + 참고문헌 압축으로 11pt 15–17p 최적화 | 재현성 비교 시 제출본–재현본 구조·수치·인용 일치 극대화 및 본문 간결화 |
