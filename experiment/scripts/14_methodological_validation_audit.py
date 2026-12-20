"""
Stage 5 Methodological Validation Audit (Local CPU, ad-drug conda env)
Addresses rigorous peer-review checks with 100% real data:
  1. Expanded 32-drug curated ADMET-AI control benchmark (BBB+, BBB-/P-gp+, DILI+, hERG+)
     + 66,339-compound Stage 2 cutoff sensitivity analysis.
  2. Exact Data Leakage & QSAR training overlap audit across QSAR train/test,
     Active/Decoy (n=462), Stage 3 Top 4, and Stage 4 6 Champions (InChIKey/SMILES/ChEMBL ID + Max Tanimoto).
  3. 2,000-resample Bootstrap 95% CIs for Active/Decoy GNINA vs Vina ROC-AUC & EF5%/EF10%
     (plus paired bootstrap p-values) and Scaffold-Split QSAR ROC-AUC.
  4. Background library docking distribution control (n=5,006) vs Stage 3 Top 4 (Z-score & percentile).
  5. REINVENT 4 20-seed variability statistics (mean +/- SD, median [IQR], min-max).
  6. Exact software/version/seed/parameter reproducibility inventory.
"""

# CRITICAL on Windows: import torch & admet_ai BEFORE lightgbm/joblib!
import torch  # noqa: F401
from admet_ai import ADMETModel

import json
import platform
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
import rdkit
import sklearn
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, inchi, rdMolDescriptors
from sklearn.metrics import roc_auc_score

RDLogger.DisableLog("rdApp.*")

BASE = Path(r"C:\Users\csbin\.gemini\antigravity\scratch\alzheimers-drug-discovery")


# 1. Curated 32-drug clinical control benchmark (verified canonical SMILES)
CONTROL_DRUGS_32 = [
    # CNS Approved BBB+ (12)
    ("Donepezil", "COc1cc2c(cc1OC)C(=O)C(CC1CCN(Cc3ccccc3)CC1)C2", "CNS_BBB+"),
    ("Rivastigmine", "CCN(C)C(=O)Oc1cccc([C@H](C)N(C)C)c1", "CNS_BBB+"),
    ("Galantamine", "COc1ccc2c3c1O[C@H]1C[C@@H](O)C=C[C@@]31CCN(C)C2", "CNS_BBB+"),
    ("Memantine", "CC12CC3CC(C)(C1)CC(N)(C3)C2", "CNS_BBB+"),
    ("Haloperidol", "O=C(CCCN1CCC(O)(c2ccc(Cl)cc2)CC1)c1ccc(F)cc1", "CNS_BBB+"),
    ("Risperidone", "Cc1nc2n(c(=O)c1CCN1CCC(c3noc4cc(F)ccc34)CC1)CCCC2", "CNS_BBB+"),
    ("Olanzapine", "Cc1cc2c(s1)Nc1ccccc1N=C2N1CCN(C)CC1", "CNS_BBB+"),
    ("Diazepam", "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21", "CNS_BBB+"),
    ("Fluoxetine", "CNCCC(Oc1ccc(C(F)(F)F)cc1)c1ccccc1", "CNS_BBB+"),
    ("Sertraline", "CN[C@H]1CC[C@@H](c2ccc(Cl)c(Cl)c2)c2ccccc21", "CNS_BBB+"),
    ("Carbamazepine", "NC(=O)N1c2ccccc2C=Cc2ccccc21", "CNS_BBB+"),
    ("Lamotrigine", "Nc1nnc(-c2cccc(Cl)c2Cl)c(N)n1", "CNS_BBB+"),
    # Peripheral BBB- / P-gp+ (8)
    ("Atenolol", "CC(C)NCC(O)COc1ccc(CC(N)=O)cc1", "Peripheral_BBB-"),
    ("Loperamide", "CN(C)C(=O)C(CCN1CCC(O)(c2ccc(Cl)cc2)CC1)(c1ccccc1)c1ccccc1", "Peripheral_Pgp+"),
    ("Nadolol", "CC(C)(C)NCC(O)COc1cccc2c1C[C@H](O)[C@H](O)C2", "Peripheral_BBB-"),
    ("Fexofenadine", "CC(C)(C(=O)O)c1ccc(C(O)CCCN2CCC(C(O)(c3ccccc3)c3ccccc3)CC2)cc1", "Peripheral_Pgp+"),
    ("Domperidone", "O=c1[nH]c2ccc(Cl)cc2n1CCCN1CCC(n2c(=O)[nH]c3ccccc32)CC1", "Peripheral_Pgp+"),
    ("Cetirizine", "O=C(O)COCCN1CCN(C(c2ccccc2)c2ccc(Cl)cc2)CC1", "Peripheral_BBB-"),
    ("Metformin", "CN(C)C(=N)NC(=N)N", "Peripheral_BBB-"),
    ("Cimetidine", "CN/C(=N\\C#N)NCCSCc1nc[nH]c1C", "Peripheral_BBB-"),
    # Clinical DILI Withdrawn / Boxed-Warning / Phase 2 Fail (6)
    ("Tacrine", "Nc1c2c(nc3ccccc13)CCCC2", "Clinical_DILI+"),
    ("Troglitazone", "Cc1c(C)c2c(c(C)c1O)CCC(C)(COc1ccc(CC3SC(=O)NC3=O)cc1)O2", "Clinical_DILI+"),
    ("Bromfenac", "Nc1c(CC(=O)O)cccc1C(=O)c1ccc(Br)cc1", "Clinical_DILI+"),
    ("Nefazodone", "CCc1nn(CCCN2CCN(c3cccc(Cl)c3)CC2)c(=O)n1CCOc1ccccc1", "Clinical_DILI+"),
    ("MCC950", "CC(C)(O)c1coc(S(=O)(=O)NC(=O)Nc2c3c(cc4c2CCC4)CCC3)c1", "Clinical_DILI+"),
    ("Verubecestat", "C[C@@]1(c2cc(NC(=O)c3ccc(F)cn3)ccc2F)CC(=O)N(C)C(=N)N1", "Clinical_DILI+"),
    # Clinical hERG / QT-Prolongation Withdrawn (6)
    ("Cisapride", "COc1cc(N)c(Cl)cc1C(=O)N[C@H]1CCN(CCCOc2ccc(F)cc2)C[C@@H]1OC", "Clinical_hERG+"),
    ("Terfenadine", "CC(C)(C)c1ccc(C(O)CCCN2CCC(C(O)(c3ccccc3)c3ccccc3)CC2)cc1", "Clinical_hERG+"),
    ("Astemizole", "COc1ccc(CCN2CCC(Nc3nc4ccccc4n3Cc3ccc(F)cc3)CC2)cc1", "Clinical_hERG+"),
    ("Sertindole", "O=C1NCCN1CCN1CCC(c2cn(c3ccc(F)cc3)c3ccc(Cl)cc23)CC1", "Clinical_hERG+"),
    ("Thioridazine", "CSc1ccc2c(c1)N(CCC1CCCCN1C)c1ccccc1S2", "Clinical_hERG+"),
    ("Grepafloxacin", "Cc1c(F)c(N2CCNC(C)C2)cc2c1c(=O)c(C(=O)O)cn2C1CC1", "Clinical_hERG+"),
]


def canon_and_inchikey(smi: str):
    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        return None, None, None
    c_smi = Chem.MolToSmiles(m, canonical=True)
    ik = inchi.MolToInchiKey(m)[:14]  # connectivity block (stereoisomer-safe leakage check)
    fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
    return c_smi, ik, fp


def featurize_qsar(smiles_list):
    X, valid = [], []
    for i, s in enumerate(smiles_list):
        m = Chem.MolFromSmiles(str(s))
        if m is None:
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
        arr = np.zeros((2048,), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp, arr)
        physchem = np.array([
            Descriptors.MolWt(m) / 500.0,
            Descriptors.MolLogP(m) / 5.0,
            rdMolDescriptors.CalcTPSA(m) / 150.0,
            rdMolDescriptors.CalcNumHBD(m) / 5.0,
            rdMolDescriptors.CalcNumHBA(m) / 10.0,
            rdMolDescriptors.CalcNumRotatableBonds(m) / 10.0,
            rdMolDescriptors.CalcNumAromaticRings(m) / 5.0,
            Descriptors.FractionCSP3(m),
        ], dtype=np.float32)
        X.append(np.concatenate([arr, physchem]))
        valid.append(i)
    return np.vstack(X), valid


def scaffold_split_indices(scaffolds, test_frac=0.2, seed=42):
    rng = np.random.default_rng(seed)
    scaf_to_idx = {}
    for i, s in enumerate(scaffolds):
        scaf_to_idx.setdefault(s if isinstance(s, str) else "", []).append(i)
    groups = sorted(scaf_to_idx.values(), key=lambda g: len(g), reverse=True)
    n_total = len(scaffolds)
    n_test_target = int(round(n_total * test_frac))
    train_idx, test_idx = [], []
    for g in groups:
        if len(train_idx) + len(g) <= n_total - n_test_target:
            train_idx.extend(g)
        else:
            test_idx.extend(g)
    if len(test_idx) < max(20, int(0.1 * n_total)):
        perm = rng.permutation(n_total)
        cut = int(round(n_total * (1 - test_frac)))
        train_idx, test_idx = perm[:cut].tolist(), perm[cut:].tolist()
    return np.array(train_idx), np.array(test_idx)


def enrichment_factor(y_true, y_score, frac=0.05):
    n = len(y_true)
    n_act = int(np.sum(y_true))
    if n == 0 or n_act == 0:
        return 0.0
    k = max(1, int(np.ceil(n * frac)))
    order = np.argsort(-y_score)
    hits = int(np.sum(y_true[order[:k]]))
    return float((hits / k) / (n_act / n))


def bootstrap_auc_ef(y_true, y_score, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n = len(y_true)
    aucs, ef5s, ef10s = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if len(np.unique(yb)) < 2:
            continue
        sb = y_score[idx]
        aucs.append(roc_auc_score(yb, sb))
        ef5s.append(enrichment_factor(yb, sb, 0.05))
        ef10s.append(enrichment_factor(yb, sb, 0.10))
    return {
        "auc": round(float(roc_auc_score(y_true, y_score)), 4),
        "auc_ci95": [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)],
        "ef5": round(float(enrichment_factor(y_true, y_score, 0.05)), 2),
        "ef5_ci95": [round(float(np.percentile(ef5s, 2.5)), 2), round(float(np.percentile(ef5s, 97.5)), 2)],
        "ef10": round(float(enrichment_factor(y_true, y_score, 0.10)), 2),
        "ef10_ci95": [round(float(np.percentile(ef10s, 2.5)), 2), round(float(np.percentile(ef10s, 97.5)), 2)],
    }


def main():
    out = {}

    # =========================================================================
    # 1. Expanded 32-drug ADMET-AI control benchmark + 66,339 sensitivity analysis
    # =========================================================================
    print("[1/6] Running ADMET-AI on 32 curated clinical control drugs...")
    model = ADMETModel()
    c_df = pd.DataFrame(CONTROL_DRUGS_32, columns=["drug", "smiles", "cohort"])
    preds = model.predict(smiles=c_df["smiles"].tolist()).reset_index(drop=True)
    key_cols = ["BBB_Martins", "Pgp_Broccatelli", "DILI", "hERG", "AMES", "ClinTox", "Solubility_AqSolDB"]
    ctrl_full = pd.concat([c_df, preds[key_cols].round(4)], axis=1)
    ctrl_full.to_csv(BASE / "results" / "reference_drugs_32_admet_ai.csv", index=False, encoding="utf-8-sig")

    # Control discrimination metrics
    bbb_sub = ctrl_full[ctrl_full["cohort"].isin(["CNS_BBB+", "Peripheral_BBB-", "Peripheral_Pgp+"])].copy()
    bbb_y = (bbb_sub["cohort"] == "CNS_BBB+").astype(int).values
    bbb_auc = round(float(roc_auc_score(bbb_y, bbb_sub["BBB_Martins"].values)), 4)
    bbb_sens_07 = round(float((bbb_sub[bbb_sub["cohort"] == "CNS_BBB+"]["BBB_Martins"] >= 0.70).mean()), 4)
    bbb_spec_07 = round(float(((bbb_sub[bbb_sub["cohort"] != "CNS_BBB+"]["BBB_Martins"] < 0.70) | (bbb_sub[bbb_sub["cohort"] != "CNS_BBB+"]["Pgp_Broccatelli"] > 0.50)).mean()), 4)

    dili_sub = ctrl_full[ctrl_full["cohort"].isin(["Clinical_DILI+", "CNS_BBB+", "Peripheral_BBB-"])].copy()
    dili_y = (dili_sub["cohort"] == "Clinical_DILI+").astype(int).values
    dili_auc = round(float(roc_auc_score(dili_y, dili_sub["DILI"].values)), 4)
    dili_sens_05 = round(float((ctrl_full[ctrl_full["cohort"] == "Clinical_DILI+"]["DILI"] > 0.50).mean()), 4)

    herg_sub = ctrl_full[ctrl_full["cohort"].isin(["Clinical_hERG+", "Peripheral_BBB-"])].copy()
    herg_y = (herg_sub["cohort"] == "Clinical_hERG+").astype(int).values
    herg_auc = round(float(roc_auc_score(herg_y, herg_sub["hERG"].values)), 4)
    herg_sens_05 = round(float((ctrl_full[ctrl_full["cohort"] == "Clinical_hERG+"]["hERG"] > 0.50).mean()), 4)

    # Cutoff sensitivity analysis on all 66,339 Stage 2 compounds
    t1 = pd.read_parquet(BASE / "data/stage2_Tier1_3of3/01_Tier1_ADMET_전체예측_16821개.parquet")
    t2 = pd.read_parquet(BASE / "data/stage2_Tier2_2of3/01_Tier2_ADMET_전체예측_49518개.parquet")
    s2 = pd.concat([t1, t2], ignore_index=True)
    cyp_cols = [c for c in ["CYP2D6_Veith", "CYP3A4_Veith", "CYP2C9_Veith", "CYP1A2_Veith", "CYP2C19_Veith"] if c in s2.columns]
    if "cyp_inhib_count" not in s2.columns:
        s2["cyp_inhib_count"] = (s2[cyp_cols] >= 0.5).sum(axis=1)

    def count_pass(bbb_min=0.70, pgp_max=0.50, dili_max=0.50, herg_max=0.50, ames_max=0.50):
        m = (
            (s2["BBB_Martins"] >= bbb_min)
            & (s2["Pgp_Broccatelli"] <= pgp_max)
            & (s2["DILI"] <= dili_max)
            & (s2["hERG"] <= herg_max)
            & (s2["AMES"] <= ames_max)
            & (s2["Solubility_AqSolDB"] >= -4.5)
            & (s2["cyp_inhib_count"] <= 2)
        )
        return int(m.sum())

    sens_grid = {
        "baseline_BBB070_DILI050_hERG050_Pgp050": count_pass(0.70, 0.50, 0.50, 0.50),
        "strict_BBB080_DILI040_hERG040_Pgp040": count_pass(0.80, 0.40, 0.40, 0.40),
        "relaxed_BBB060_DILI060_hERG060_Pgp060": count_pass(0.60, 0.60, 0.60, 0.60),
        "vary_BBB_060": count_pass(bbb_min=0.60),
        "vary_BBB_070": count_pass(bbb_min=0.70),
        "vary_BBB_080": count_pass(bbb_min=0.80),
        "vary_DILI_040": count_pass(dili_max=0.40),
        "vary_DILI_050": count_pass(dili_max=0.50),
        "vary_DILI_060": count_pass(dili_max=0.60),
        "vary_hERG_040": count_pass(herg_max=0.40),
        "vary_hERG_050": count_pass(herg_max=0.50),
        "vary_hERG_060": count_pass(herg_max=0.60),
    }
    out["admet_32drug_and_sensitivity"] = {
        "n_controls": len(ctrl_full),
        "cohort_counts": ctrl_full["cohort"].value_counts().to_dict(),
        "bbb_auc_cns_vs_periph": bbb_auc,
        "bbb_sensitivity_ge070_cns": bbb_sens_07,
        "bbb_pgp_specificity_periph": bbb_spec_07,
        "dili_auc_dili_vs_other": dili_auc,
        "dili_recall_gt050": dili_sens_05,
        "herg_auc_herg_vs_periph": herg_auc,
        "herg_recall_gt050": herg_sens_05,
        "cohort_means": ctrl_full.groupby("cohort")[["BBB_Martins", "Pgp_Broccatelli", "DILI", "hERG", "AMES"]].mean().round(4).to_dict(orient="index"),
        "stage2_66339_sensitivity_grid": sens_grid,
    }
    print(f"  32-drug AUC: BBB={bbb_auc}, DILI={dili_auc} (recall={dili_sens_05}), hERG={herg_auc} (recall={herg_sens_05})")
    print(f"  66,339 sensitivity: strict={sens_grid['strict_BBB080_DILI040_hERG040_Pgp040']:,}, base={sens_grid['baseline_BBB070_DILI050_hERG050_Pgp050']:,}, relaxed={sens_grid['relaxed_BBB060_DILI060_hERG060_Pgp060']:,}")

    # =========================================================================
    # 2. Data Leakage & QSAR Training Overlap Audit + QSAR Bootstrap 95% CI
    # =========================================================================
    print("[2/6] Running Data Leakage Audit & QSAR Bootstrap 95% CIs...")
    bio_map = {
        "NLRP3": BASE / "data/stage4_1_QSAR_검증세트_다중시드/chembl_bioactivity/NLRP3_CHEMBL1741208_clean.csv",
        "OGA": BASE / "data/stage4_1_QSAR_검증세트_다중시드/chembl_bioactivity/OGA_CHEMBL5921_clean.csv",
        "RIPK1": BASE / "data/stage4_1_QSAR_검증세트_다중시드/chembl_bioactivity/RIPK1_CHEMBL5464_clean.csv",
        "CSF1R": BASE / "data/stage4_1_QSAR_검증세트_다중시드/chembl_bioactivity/CSF1R_CHEMBL1844_clean.csv",
    }
    top4_df = pd.read_csv(BASE / "results/top_candidates.csv")
    champ_df = pd.read_csv(BASE / "results/stage4_champions_before_after.csv")
    bench_df = pd.read_csv(BASE / "data/stage4_2_REINVENT4_도킹_MD/extracted_part1/stage4_benchmark_scores.csv")

    all_qsar_ik, all_qsar_cid, all_qsar_fps = set(), set(), []
    qsar_train_ik_by_t, qsar_test_ik_by_t = {}, {}
    qsar_boot = {}
    train_test_leakage = {}

    for tk, p in bio_map.items():
        df = pd.read_csv(p)
        tr_idx, te_idx = scaffold_split_indices(df["scaffold"].tolist(), test_frac=0.2, seed=42)
        iks, fps = [], []
        for smi in df["smiles"]:
            _, ik, fp = canon_and_inchikey(smi)
            iks.append(ik)
            if fp is not None:
                fps.append(fp)
        df["_ik"] = iks
        tr_iks = set(df.iloc[tr_idx]["_ik"].dropna())
        te_iks = set(df.iloc[te_idx]["_ik"].dropna())
        tr_scafs = set(df.iloc[tr_idx]["scaffold"].dropna())
        te_scafs = set(df.iloc[te_idx]["scaffold"].dropna())
        qsar_train_ik_by_t[tk] = tr_iks
        qsar_test_ik_by_t[tk] = te_iks
        all_qsar_ik.update(tr_iks | te_iks)
        all_qsar_cid.update(df["molecule_chembl_id"].astype(str).tolist())
        all_qsar_fps.extend(fps)
        train_test_leakage[tk] = {
            "n_train": int(len(tr_idx)),
            "n_test": int(len(te_idx)),
            "inchikey14_overlap_train_test": int(len(tr_iks & te_iks)),
            "scaffold_overlap_train_test": int(len(tr_scafs & te_scafs)),
        }

        # QSAR true unseen scaffold-split test-set bootstrap CI (fit strictly on train_idx ONLY!)
        X_all, valid = featurize_qsar(df["smiles"].tolist())
        df_v = df.iloc[valid].reset_index(drop=True)
        tr_v, te_v = scaffold_split_indices(df_v["scaffold"].tolist(), test_frac=0.2, seed=42)
        y_all = df_v["active_label"].values.astype(int)
        clf_strict = lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=31,
            subsample=0.8, colsample_bytree=0.7, min_child_samples=15,
            class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1
        )
        clf_strict.fit(X_all[tr_v], y_all[tr_v])
        y_te = y_all[te_v]
        prob = clf_strict.predict_proba(X_all[te_v])[:, 1]
        rng = np.random.default_rng(42)
        aucs = []
        for _ in range(2000):
            b = rng.integers(0, len(y_te), size=len(y_te))
            if len(np.unique(y_te[b])) < 2:
                continue
            aucs.append(roc_auc_score(y_te[b], prob[b]))
        qsar_boot[tk] = {
            "lgbm_roc_auc_unseen_scaffold": round(float(roc_auc_score(y_te, prob)), 4),
            "ci95": [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)],
        }

    # Check Stage 3 Top 4 overlap with QSAR 6,134 bioactivity dataset
    top4_audit = []
    for _, r in top4_df.iterrows():
        cid = str(r["chembl_id"])
        _, ik, fp = canon_and_inchikey(r["smiles"])
        max_sim = max(DataStructs.BulkTanimotoSimilarity(fp, all_qsar_fps)) if fp else 0.0
        top4_audit.append({
            "chembl_id": cid,
            "strategy": r["selected_strategy"],
            "in_qsar_6134_chembl_id": cid in all_qsar_cid,
            "in_qsar_6134_inchikey14": ik in all_qsar_ik,
            "max_tanimoto_to_qsar_6134": round(float(max_sim), 4),
        })

    # Check Stage 4 6 Champions overlap with QSAR 6,134 dataset
    champ_audit = []
    for _, r in champ_df.iterrows():
        aid = str(r["analog_id"])
        _, ik, fp = canon_and_inchikey(r["After_SMILES"])
        max_sim = max(DataStructs.BulkTanimotoSimilarity(fp, all_qsar_fps)) if fp else 0.0
        champ_audit.append({
            "analog_id": aid,
            "mission": r["mission"],
            "in_qsar_6134_inchikey14": ik in all_qsar_ik,
            "max_tanimoto_to_qsar_6134": round(float(max_sim), 4),
        })

    # Check Active/Decoy n=462 overlap with QSAR bioactivity dataset
    bench_leak = {}
    for tk in ["NLRP3", "OGA", "RIPK1", "CSF1R"]:
        sub = bench_df[bench_df["target_x"] == tk]
        act = sub[sub["label"] == 1]
        dec = sub[sub["label"] == 0]
        act_iks = {canon_and_inchikey(s)[1] for s in act["smiles"]} - {None}
        dec_iks = {canon_and_inchikey(s)[1] for s in dec["smiles"]} - {None}
        tr_set = qsar_train_ik_by_t[tk]
        te_set = qsar_test_ik_by_t[tk]
        bench_leak[tk] = {
            "n_actives": int(len(act)),
            "n_decoys": int(len(dec)),
            "actives_in_qsar_train": int(len(act_iks & tr_set)),
            "actives_in_qsar_test": int(len(act_iks & te_set)),
            "decoys_in_qsar_train": int(len(dec_iks & tr_set)),
            "decoys_in_qsar_all6134": int(len(dec_iks & all_qsar_ik)),
        }

    out["data_leakage_audit"] = {
        "qsar_train_vs_test": train_test_leakage,
        "stage3_top4_vs_qsar6134": top4_audit,
        "stage4_champions_vs_qsar6134": champ_audit,
        "active_decoy_vs_qsar": bench_leak,
        "note": "Active/Decoy n=462 evaluates 3D physics/CNN docking (GNINA & Vina, zero training on our QSAR split), whereas Actives were sampled from ChEMBL bioactivity records; Top 4 & 6 Champions overlap with QSAR 6,134 is explicitly audited.",
    }
    out["qsar_bootstrap_ci95"] = qsar_boot
    print("  QSAR Bootstrap CIs:", qsar_boot)
    print("  Top 4 in QSAR 6,134:", [(x["chembl_id"], x["in_qsar_6134_inchikey14"], x["max_tanimoto_to_qsar_6134"]) for x in top4_audit])

    # =========================================================================
    # 3. Active/Decoy n=462 Bootstrap 95% CIs & Paired p-values (GNINA vs Vina)
    # =========================================================================
    print("[3/6] Computing Active/Decoy Bootstrap 95% CIs (n_boot=2,000)...")
    ad_boot = {}
    for tk in ["NLRP3", "OGA", "RIPK1", "CSF1R"]:
        sub = bench_df[bench_df["target_x"] == tk].dropna(subset=["CNNaff", "best_dG"])
        y = sub["label"].values.astype(int)
        s_gn = sub["CNNaff"].values.astype(float)
        s_vn = -sub["best_dG"].values.astype(float)  # more negative dG = higher affinity
        g_stat = bootstrap_auc_ef(y, s_gn, n_boot=2000, seed=42)
        v_stat = bootstrap_auc_ef(y, s_vn, n_boot=2000, seed=42)
        # Paired bootstrap p-value (one-sided: GNINA AUC > Vina AUC)
        rng = np.random.default_rng(42)
        diffs = []
        n = len(y)
        for _ in range(2000):
            idx = rng.integers(0, n, size=n)
            if len(np.unique(y[idx])) < 2:
                continue
            diffs.append(roc_auc_score(y[idx], s_gn[idx]) - roc_auc_score(y[idx], s_vn[idx]))
        p_val = float(np.mean(np.array(diffs) <= 0.0))
        ad_boot[tk] = {
            "n_eval": int(n),
            "n_actives": int(y.sum()),
            "n_decoys": int(n - y.sum()),
            "gnina": g_stat,
            "vina": v_stat,
            "delta_auc_gnina_minus_vina": round(g_stat["auc"] - v_stat["auc"], 4),
            "paired_boot_p_gnina_gt_vina": round(p_val, 4),
        }
    out["active_decoy_bootstrap_ci95"] = ad_boot
    for tk, v in ad_boot.items():
        print(f"  {tk}: GNINA {v['gnina']['auc']} {v['gnina']['auc_ci95']} vs Vina {v['vina']['auc']} {v['vina']['auc_ci95']} (p={v['paired_boot_p_gnina_gt_vina']})")

    # =========================================================================
    # 4. Background Library Docking Distribution Control (n=5,006) vs Top 4
    # =========================================================================
    print("[4/6] Computing Background Library Control Distribution (n=5,006)...")
    ud = pd.read_parquet(BASE / "data/stage3_Colab_GPU패키지/extracted_results/unidock_all_5018_with_offtarget.parquet")
    bg_stats = {}
    for tk in ["NLRP3", "OGA", "RIPK1", "CSF1R"]:
        s = ud[f"vina_{tk}"].dropna()
        bg_stats[tk] = {
            "n": int(len(s)),
            "mean": round(float(s.mean()), 3),
            "sd": round(float(s.std()), 3),
            "median": round(float(s.median()), 3),
            "iqr": [round(float(s.quantile(0.25)), 3), round(float(s.quantile(0.75)), 3)],
            "q05": round(float(s.quantile(0.05)), 3),
            "q01": round(float(s.quantile(0.01)), 3),
        }
    top4_vs_bg = []
    target_for_strategy = {
        "Strategy3_NLRP3_Neuroinflammation": ["NLRP3"],
        "Strategy1A_Selective_OGA_vs_HexB": ["OGA"],
        "Strategy1B_Selective_CSF1R_vs_cKIT": ["CSF1R"],
        "Strategy2_DualTarget_RIPK1+CSF1R": ["RIPK1", "CSF1R"],
    }
    for _, r in top4_df.iterrows():
        cid = r["chembl_id"]
        strat = r["selected_strategy"]
        for tk in target_for_strategy.get(strat, []):
            val = float(r[f"vina_{tk}"])
            s = ud[f"vina_{tk}"].dropna()
            z = (val - float(s.mean())) / float(s.std())
            pct = float((s <= val).mean() * 100.0)
            top4_vs_bg.append({
                "chembl_id": cid,
                "target": tk,
                "vina_dG": round(val, 3),
                "bg_mean_sd": f"{bg_stats[tk]['mean']:.3f} +/- {bg_stats[tk]['sd']:.3f}",
                "z_score": round(float(z), 2),
                "top_percentile_pct": round(float(pct), 2),
            })
    out["background_docking_control_5006"] = {
        "target_distributions": bg_stats,
        "top4_vs_background": top4_vs_bg,
    }
    print("  Top 4 vs 5,006 background:", top4_vs_bg)

    # =========================================================================
    # 5. REINVENT 4 20-Seed Variability Statistics
    # =========================================================================
    print("[5/6] Computing REINVENT 4 20-Seed Variability Statistics...")
    s20 = pd.read_csv(BASE / "data/stage4_3_독성41종_외부교차검증_ADCNet/03_Before_vs_After_20개시드_개선성적표.csv")
    s20["pass_rate_pct"] = (s20["n_strict_safe_pass"] / s20["n_generated_docked"].replace(0, np.nan) * 100.0).fillna(0.0)

    def summarize_vec(v):
        v = pd.Series(v).dropna()
        return {
            "mean": round(float(v.mean()), 4),
            "sd": round(float(v.std()), 4),
            "median": round(float(v.median()), 4),
            "iqr": [round(float(v.quantile(0.25)), 4), round(float(v.quantile(0.75)), 4)],
            "min": round(float(v.min()), 4),
            "max": round(float(v.max()), 4),
        }

    out["reinvent4_20seed_variability"] = {
        "n_seeds": int(len(s20)),
        "seeds_with_safe_pass_ge1": int((s20["n_strict_safe_pass"] >= 1).sum()),
        "seeds_safety_improved": int((s20["Delta_Safety"] > 0).sum()),
        "seeds_binding_improved": int((s20["Delta_Binding"] > 0).sum()),
        "n_generated_docked_per_seed": summarize_vec(s20["n_generated_docked"]),
        "n_strict_safe_pass_per_seed": summarize_vec(s20["n_strict_safe_pass"]),
        "pass_rate_pct_per_seed": summarize_vec(s20["pass_rate_pct"]),
        "delta_binding": summarize_vec(s20["Delta_Binding"]),
        "delta_safety": summarize_vec(s20["Delta_Safety"]),
        "tanimoto_to_parent": summarize_vec(s20["tanimoto_to_parent"]),
    }
    print("  20-seed Delta_Safety:", out["reinvent4_20seed_variability"]["delta_safety"])
    print("  20-seed Delta_Binding:", out["reinvent4_20seed_variability"]["delta_binding"])

    # =========================================================================
    # 6. Software Versions, Seeds & Parameter Reproducibility Inventory
    # =========================================================================
    print("[6/6] Collecting Software/Seed Reproducibility Inventory...")
    out["reproducibility_inventory"] = {
        "local_env": {
            "os": f"{platform.system()} {platform.release()}",
            "python": sys.version.split()[0],
            "conda_env": "ad-drug",
            "rdkit": rdkit.__version__,
            "lightgbm": lgb.__version__,
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
            "torch": torch.__version__,
            "admet_ai": "2.0.x (Chemprop GNN 41-endpoint)",
        },
        "colab_gpu_env": {
            "gpu": "NVIDIA Tesla T4 (16 GB VRAM, Google Colab Free)",
            "unidock": "Uni-Dock v1.2.0 (search_mode=detail, exhaustiveness=512)",
            "gnina": "GNINA v1.3.3 (CUDA 12.8; Stage 3 exh=16 num_modes=5 seed=42; Stage 4 --minimize)",
            "reinvent4": "REINVENT 4.9.34 (Python 3.11 env; mol2mol_medium_similarity + mol2mol_similarity priors, Zenodo 15641297)",
            "openmm_md": "OpenMM 8.x (OpenCL Tesla T4; AMBER14-SB + OpenFF 2.1.0 Sage SMIRNOFF + TIP3P + 0.15 M NaCl, dt=4 fs HMR 4.0 amu, 300 K, 1 bar NPT, 5.0 ns, 250 frames)",
        },
        "random_seeds_and_report": {
            "docking_qsar_bootstrap_seed": 42,
            "report_llm": "Upstage Solar Pro 4 (upstage/solar-pro4, reasoning_effort=medium via OpenCode)",
            "report_skill_version": "v2.2 (skill/SKILL.md)",
            "report_validator": "experiment/scripts/validate_report.py",
            "report_renderer": "experiment/scripts/render_report_pdf_docx.py (exact 11pt A4 PDF & DOCX)",
        },
    }

    out_path = BASE / "results" / "methodological_validation_audit.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved complete audit -> {out_path}")


if __name__ == "__main__":
    main()
