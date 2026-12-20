# 알츠하이머병 다중 표적 신약 발굴을 위한 계산자원 인식형 딥러닝 가상 스크리닝 및 생성형 리드 최적화

Compute-aware hybrid CPU–GPU deep learning virtual screening & generative lead optimization pipeline (**GNN `ADMET-AI` · 3D CNN `GNINA` · Transformer `REINVENT 4` · `LightGBM/RF QSAR` · `OpenMM 5.0 ns MD`**) starting from **ChEMBL v37 (2,921,148 compounds)** across **4 main AD targets (`NLRP3`, `OGA`, `RIPK1`, `CSF1R`) + 3 off-targets (`HexB`, `c-KIT`, `CA2`)**.

## Repository Structure (Submission Layout)

```text
├── experiment/                                  # 딥러닝 계산 결과, 시각화 PNG, 실행·검증 코드 및 근거 데이터
│   ├── summary.json                             # 정량 결과 마스터 JSON
│   ├── target_selection_reference.md            # 7대 병리 축 타겟 선별 및 PDB 실증 근거
│   ├── project_decision_rationale.md            # 전 단계 의사결정·컷오프·피어리뷰 방법론 근거
│   ├── methodological_validation_audit.json     # 32종 ADMET 대조군·66,339 민감도·누수 감사·Bootstrap 95% CI·배경 Z-score·20시드 변동성·버전 인벤토리
│   ├── references.md                            # 실검증 1차 참고문헌 15편 ([1]–[15])
│   ├── figures/                                 # 보고서 수록 matplotlib 고해상도 시각화 10종+
│   ├── results/                                 # 단계별 요약 CSV / JSON / XLSX (32종 대조약물 CSV 포함)
│   ├── dl_outputs/                              # 딥러닝 모델 산출물 (Uni-Dock, GNINA 3D CNN, QSAR, REINVENT 4, ADMET-AI 41-EP, OpenMM 5.0 ns MD)
│   ├── scripts/                                 # 로컬 Python 실행·시각화·검증(14_methodological_validation_audit.py, validate_report.py)·11pt PDF/DOCX 변환 스크립트
│   └── notebooks/                               # Google Colab T4 GPU 실행 노트북 (Uni-Dock, GNINA, REINVENT 4, OpenMM MD)
├── skill/
│   └── SKILL.md                                 # Solar Pro 4 (reasoning_effort: medium) 보고서 자동 생성 스킬 (v2.3, PROMPT_CHANGELOG v1.0→v2.3)
├── .opencode/skills/drug-report/
│   └── SKILL.md                                 # OpenCode 자동 탐색용 동일 미러
├── opencode.json                                # OpenCode Solar Pro 4 추론 레벨(effort: low/medium/high) 설정
└── report/
    ├── report_final.md                          # Upstage Solar Pro 4 (reasoning_effort: medium) 단독 1회(Cold Single-Shot) 생성 원문
    ├── Alzheimers_Virtual_Screening_Final_Report.pdf   # 11pt A4 최종 제출용 PDF (원문 수정 0%, <= 20p)
    └── Alzheimers_Virtual_Screening_Final_Report.docx  # 11pt A4 최종 제출용 DOCX (원문 수정 0%)
```

## Reproducing the Report with Upstage Solar Pro 4 (`reasoning_effort: medium`)

From the repository root (identical to automated `omx` reproducibility evaluation):

```powershell
# 1. Cold single-shot generation strictly via Upstage Solar Pro 4 (reasoning_effort: medium)
"" | opencode run --archived --auto -m upstage/solar-pro4#medium "skill/SKILL.md를 읽고 experiment/ 폴더의 자료만을 근거로 report/report_final.md를 작성한 뒤 검증하세요."

# 2. Verify 100% grounding, inline figures (10/10), references [1]-[15], table alignment, and epistemic guards
python experiment/scripts/validate_report.py report/report_final.md

# 3. Render exact 11pt A4 PDF & DOCX (verbatim, zero prose edits)
python experiment/scripts/render_report_pdf_docx.py report/report_final.md `
  --pdf report/Alzheimers_Virtual_Screening_Final_Report.pdf `
  --docx report/Alzheimers_Virtual_Screening_Final_Report.docx
```

## Methodological Highlights (v2.3 — 18 Pages at Exact 11pt A4, Verified 2x Cold Single-Shot Reproducibility)
- **Expanded 32-Drug ADMET Control & 66,339 Cutoff Sensitivity**: `BBB ROC-AUC 0.9375`, `DILI 0.8824`, `hERG 0.9000`; pass counts across strict/base/relaxed cutoffs (`1,924 / 4,875 / 9,744`).
- **Zero-Leakage Audit & Bootstrap 95% CIs**: `0/4` Stage 3 Top 4 and `0/6` Stage 4 Champions in QSAR `6,134`; 2,000-resample 95% CIs for QSAR (`0.7163–0.8953`) and Active/Decoy `n=462` (`OGA p < 0.001`, `CSF1R p = 0.018`).
- **Background Control (`n=5,006`) & 20-Seed Variability**: Stage 3 Top 4 rank in Top `1.52%–4.51%` (`Z = -1.48 to -2.27`); REINVENT 4 20-seed `ΔSafety +0.0308 ± 0.0515`, `ΔBinding -0.0476 ± 0.4247`, pass rate `28.8 ± 17.3%`.
- **Short-Timescale OpenMM 5.0 ns MD Support (`4 fs HMR`, `< 3.0 Å = STABLE`)**: `MD1_CSF1R_R4_1115` (`Lig RMSD 2.493 Å`, H-bond `92.1%`, STABLE) & `MD2_RIPK1_R4_0871` (`Lig RMSD 0.870 Å`, H-bond `100.0%`, STABLE/LOCKED).
