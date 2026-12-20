# Stage 4 설계 프로토콜 — 문제 기반 다중 계열 리드 최적화(REINVENT 4) 및 논문 표준 다중 독성·부작용·동역학 검증

> **작성 배경**: Stage 1~3 가상 스크리닝에서 도출된 실제 실험 데이터와 최신 학술 논문 워크플로우(2023–2025 *Journal of Cheminformatics*, *Journal of Medicinal Chemistry*, *JCIM* SBVS 심사 기준)를 결합하여, "무에서 유를 창조하는" 막연한 신규 분자 생성이 아니라 **실제 약점 근거 기반의 다중 스캐폴드 리드 최적화(Multi-Series Lead Optimization)**와 **빈틈없는 독성·부작용·안정성 검증**을 수행한다.

---

## 1. 학술 문헌 기반 핵심 설계 근거

1. **REINVENT 4 `Mol2Mol` 리드 최적화 표준 (*J. Cheminformatics*, Loeffler et al. 2024)**
   - 기존 선도물질(Seed)을 조건부 입력으로 받아 핵심 약효 골격은 유지(Tanimoto 유사도 제약)하면서 다목적 물성·안전성(MPO)을 동시 개선.
2. **실제 제약사 Hit-to-Lead 다중 계열 원칙 (Multi-Series Lead Optimization)**
   - 각 타겟의 도킹 1위 하나만 최적화하면 국소 최적해(Local optimum)에 갇힐 위험이 크므로, **서로 다른 화학 골격(Murcko Scaffold, Tanimoto < 0.4)을 가진 ~20개 시드**를 동시에 투입하여 2~5위권 또는 Near-miss 후보의 역전 가능성까지 검증.
3. **실제 `MCC950` 임상 실패 해결 문헌 (*J. Med. Chem.* 2023–2025)**
   - 임상 2상 탈락 주범인 **푸란 고리(Furan moiety)**의 CYP450 반응성 대사체 → 간독성(DILI) 해결 여부(푸란 제거 SMARTS 검증) 및 화학 프로테오믹스로 규명된 오프타겟 **탄산탈수효소 2 (`CA2`)** 교차 도킹 반영.
4. **2024–2025 SBVS 논문 심사 체크리스트 반영**
   - **활성 vs 비활성(Decoy) 분별력 검증 (`ROC-AUC`, `EF5%`/`EF10%`)**: ChEMBL 실제 실험 활성 약물(`IC50 < 100 nM`)과 물성 매칭 비활성군으로 도킹 모델의 실제 유의미성 정량 증명.
   - **리간드 기반 QSAR 합의 검증 (`LightGBM`, Scaffold Split)**: 3D 구조 기반 도킹(SBVS)과 실제 ChEMBL `pIC50` 학습 2D AI 모델(LBVS) 교차 합의.
   - **3D 핵심 아미노산 결합 프로파일링**: 도킹 점수뿐 아니라 기준 결정 리간드와 공유하는 핵심 수소결합·소수성·π-스태킹 잔기 비교.
   - **명시적 용매 분자동역학 시뮬레이션 (`OpenMM` 5–10 ns, Colab T4 GPU)**: 최종 대표 복합체 1~2개의 리간드 RMSD, 단백질 백본 RMSD, 수소결합 유지율 확인.

---

## 2. 다중 스캐폴드 시드(~20개) 구성 전략

| 시드 그룹 | 개수 | 선정 기준 | 최적화 목적 |
| :--- | :---: | :--- | :--- |
| **그룹 A: 4대 전략 다양성 상위 계열** | 12–16개 | `NLRP3`, `OGA(vs HexB)`, `CSF1R(vs c-KIT)`, `RIPK1+CSF1R` 각 전략별 서로 다른 스캐폴드(Tanimoto < 0.4) Top 3–4개 (1위 포함, 숨은 약점 보완 + 2~4위 역전 탐색) | 예: `CHEMBL4908026`의 숨은 `c-KIT` 결합 제거, `CHEMBL3453195`의 `DILI/hERG` 안전마진 강화, `CHEMBL3476787`의 합성성(`SA`) 개선, 2~4위 계열의 1위 역전 탐색 |
| **그룹 B: 결합력 최상위 Near-Miss / 저-BBB 구제 풀** | 3–4개 | Stage 3 도킹 최상위권이나 `-COOH`/`-NH2` 등으로 인해 `BBB` 경계 탈락 (`CHEMBL3450036`, `CHEMBL3483093` 등) | (A) 경구용 `BBB > 0.85` 생물등가체 개조 vs (B) 원형 관능기 보존 **`ADCNet` 뇌셔틀 ADC** 비교 |
| **그룹 C: 임상 실패 기준약 구제** | 1개 | **`MCC950`** (`NLRP3` 임상 2상 탈락; Stage 2 실측 `DILI 0.907, BBB 0.293`) | 푸란 고리 제거 + `DILI < 0.40` + `BBB > 0.85` + `CA2` 오프타겟 회피 |

---

## 3. 생성 분자 6중 독성·부작용·안정성 검증 관문

1. **1중 — 구조 경고등 5종 (RDKit)**: `PAINS`, `Brenk`, `NIH`, `ZINC`, `SureChEMBL` + `MCC950` 전용 푸란 고리 제거 여부.
2. **2중 — 전신·세포 독성 41종 풀스캔 (`ADMET-AI` 전체 패널)**:
   - 장기/치명 독성: `DILI`, `hERG`, `AMES`, `ClinTox`, `Carcinogens_Lagunin`, `LD50_Zhu`, `Skin_Reaction`
   - 내분비·세포 스트레스 (**Tox21 12종 전체**): `NR-AR`, `NR-AR-LBD`, `NR-AhR`, `NR-Aromatase`, `NR-ER`, `NR-ER-LBD`, `NR-PPAR-gamma`, `SR-ARE`, `SR-ATAD5`, `SR-HSE`, `SR-MMP`, `SR-p53`
   - 노인 다약제 상호작용: `CYP1A2`, `CYP2C19`, `CYP2C9`, `CYP2D6`, `CYP3A4` 억제 위험 + `BBB_Martins`, `Pgp_Broccatelli`
3. **3중 — 3D 교차 도킹 (6+1 타겟, `Uni-Dock detail` + `GNINA v1.3.3`)**: 메인 4개(`NLRP3`, `OGA`, `RIPK1`, `CSF1R`) + 오프타겟 3개(`HexB`, `c-KIT`, **`CA2`**) 전수 교차 검증 + **QSAR `pIC50` 교차 예측**.
4. **4중 — 예기치 못한 오프타겟 전수 역탐색 (`SwissTargetPrediction`)**: 최종 후보군을 인간 단백질 전체(~3,000종)에 대해 역추적하여 미지 이온채널·GPCR·키나아제 부작용 가능성 확인.
5. **5중 — 제3자 독립 AI 독성 교차 검증 (`ProTox 3.0` / `ADMETlab 3.0` / `SwissADME`)**: 로컬 `ADMET-AI` 외 독립 서버에서 안전성 다중 합의 확인 + ChEMBL 37 중복 여부(신규성) 및 `SA Score ≤ 4.0` 확인.
6. **6중 — 3D 결합 잔기 프로파일링 & `OpenMM` 분자동역학 시뮬레이션 (5–10 ns, Colab T4 GPU)**: 최종 대표 복합체 1~2개의 명시적 용매(TIP3P) 내 동적 안정성(Ligand RMSD, Backbone RMSD, H-bond occupancy) 실증.

---

## 4. 단계별 실행 계획 및 폴더 구조

- **Step 4-1 (로컬 CPU)**: `scripts/07_stage4_prep_qsar_seeds_ca2.py`
  - 저장 폴더: `data/stage4_1_QSAR_검증세트_다중시드/`
  - 산출물: 4개 타겟 ChEMBL QSAR(LightGBM) 모델 + 활성/비활성 Decoy 검증 세트 + `CA2` 오프타겟(`3HS4`) PDBQT 전처리 & 재도킹 + Top 4 3D 결합 잔기 분석 + **~20개 다중 시드 테이블** + Colab 입력 패키지(`stage4_colab_bundle.zip`).
- **Step 4-2 (Colab T4 GPU)**: `notebooks/Stage4_Colab_REINVENT4_GNINA_MD.ipynb`
  - 저장 폴더: `data/stage4_2_REINVENT4_도킹_MD/`
  - 산출물: Active/Decoy `ROC-AUC`/`EF` 검증 결과 + REINVENT 4(`Mol2Mol`) 생성 분자 풀 + 6+1 타겟 GNINA 교차 도킹 + OpenMM 5–10 ns MD 궤적 및 RMSD/H-bond 지표.
- **Step 4-3 (로컬 CPU + 외부 웹 서버)**: `scripts/08_process_stage4_toxicity_md_umap.py`
  - 저장 폴더: `data/stage4_3_독성41종_외부교차검증_ADCNet/`
  - 산출물: 41종 ADMET-AI 풀스캔 + 5종 구조경고등 + Before-vs-After 비교표 + `SwissTargetPrediction` & `ProTox 3.0`/`ADMETlab 3.0` & `ADCNet` 결과 + `fig6_chemical_space.png` (UMAP) + `fig7_stage4_opt_safety_md.png`.
