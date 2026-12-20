"""
Stage 4-1: Local Preparation for Multi-Series REINVENT 4 Lead Optimization & Validation
=====================================================================================
1. Verify canonical MCC950 (CHEMBL3545110) via ChEMBL API & baseline 41-endpoint ADMET-AI.
2. Fetch real ChEMBL bioactivity data (IC50/Ki/Kd in nM) for 4 Main Targets
   (NLRP3, OGA, RIPK1, CSF1R) and train Scaffold-Split QSAR models (LightGBM & RF).
3. Build property-matched Active (30) vs Decoy (90) benchmark sets per target (480 total)
   for quantitative docking enrichment validation (ROC-AUC, EF5%, EF10%).
4. Fetch & prepare 7th receptor: Human Carbonic Anhydrase II (CA2, PDB: 3HS4, 1.10 A,
   retaining catalytic ZN ion) + AutoDock Vina redocking RMSD validation.
5. Perform 3D protein-ligand residue interaction profiling (H-bonds, hydrophobic, aromatic,
   key pocket residue overlap) on Stage 3 Top 4 vs native crystal ligands.
6. Select ~20 structurally diverse Multi-Series Seeds (Tanimoto < 0.40) across:
   - Group A: 4 strategies x Top 4 diverse scaffolds (16 seeds)
   - Group B: Top 3 diverse high-affinity Near-Miss / ADCNet rescue hits (3 seeds)
   - Group C: Verified clinical-failure benchmark MCC950 (1 seed)
   Compute full 41-endpoint ADMET-AI + 5-filter RDKit alert + QSAR pIC50 baselines.
7. Package `stage4_colab_bundle.zip` for Colab T4 GPU (REINVENT 4 + GNINA + OpenMM MD).
"""

import os
import sys
import json
import gzip
import math
import time
import shutil
import zipfile
import warnings
import subprocess
from pathlib import Path

import torch  # MUST be imported before lightgbm/sklearn on Windows to avoid shm.dll conflict
from admet_ai import ADMETModel
import numpy as np
import pandas as pd
import requests
import joblib
from scipy.stats import spearmanr
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import r2_score, mean_squared_error, roc_auc_score, average_precision_score, f1_score
import lightgbm as lgb

from rdkit import Chem, DataStructs, RDConfig, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors, QED, FilterCatalog
from rdkit.Chem.Scaffolds import MurckoScaffold
sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

ROOT = Path(r"C:\Users\csbin\.gemini\antigravity\scratch\alzheimers-drug-discovery")
OUT_DIR = ROOT / "data" / "stage4_1_QSAR_검증세트_다중시드"
BIO_DIR = OUT_DIR / "chembl_bioactivity"
MODEL_DIR = OUT_DIR / "qsar_models"
CA2_DIR = OUT_DIR / "CA2_3HS4_오프타겟"
TMP_ASCII = ROOT / "data" / "processed" / "_stage4_ascii_tmp"
RESULTS_DIR = ROOT / "results"

for d in [OUT_DIR, BIO_DIR, MODEL_DIR, CA2_DIR, TMP_ASCII]:
    d.mkdir(parents=True, exist_ok=True)

MAIN_TARGETS = {
    "NLRP3": {"chembl_id": "CHEMBL1741208", "pdb": "7ALV", "ref_lig": "RM5"},
    "OGA":   {"chembl_id": "CHEMBL5921",    "pdb": "5M7S", "ref_lig": "NHT"},
    "RIPK1": {"chembl_id": "CHEMBL5464",    "pdb": "4ITJ", "ref_lig": "1HX"},
    "CSF1R": {"chembl_id": "CHEMBL1844",    "pdb": "6T2W", "ref_lig": "M9T"},
}


# ---------------------------------------------------------------------------
# Helpers: SMILES, Fingerprints, Descriptors, Structural Alerts
# ---------------------------------------------------------------------------
def canon_smiles(smi: str):
    if not isinstance(smi, str) or not smi.strip():
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    # Strip salts by keeping largest organic fragment
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if len(frags) > 1:
        mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    try:
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    except Exception:
        return None


def morgan_fp(mol, radius=2, nbits=2048):
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nbits)


def featurize_smiles_list(smiles_list):
    X = []
    valid_idx = []
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        fp = morgan_fp(mol)
        arr = np.zeros((2048,), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp, arr)
        physchem = np.array([
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            rdMolDescriptors.CalcTPSA(mol),
            rdMolDescriptors.CalcNumHBD(mol),
            rdMolDescriptors.CalcNumHBA(mol),
            rdMolDescriptors.CalcNumRotatableBonds(mol),
            rdMolDescriptors.CalcNumAromaticRings(mol),
            rdMolDescriptors.CalcFractionCSP3(mol),
        ], dtype=np.float32)
        X.append(np.concatenate([arr, physchem]))
        valid_idx.append(i)
    return np.vstack(X), valid_idx


def build_alert_catalogs():
    cats = {}
    for name, enum_val in [
        ("PAINS", FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS),
        ("Brenk", FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK),
        ("NIH",   FilterCatalog.FilterCatalogParams.FilterCatalogs.NIH),
        ("ZINC",  FilterCatalog.FilterCatalogParams.FilterCatalogs.ZINC),
    ]:
        p = FilterCatalog.FilterCatalogParams()
        p.AddCatalog(enum_val)
        cats[name] = FilterCatalog.FilterCatalog(p)
    return cats


ALERT_CATALOGS = build_alert_catalogs()
FURAN_SMARTS = Chem.MolFromSmarts("c1ccoc1")
REACTIVE_WARHEADS = {
    "Michael_acceptor": Chem.MolFromSmarts("[CX3]=[CX3][CX3]=[OX1]"),
    "Aldehyde":         Chem.MolFromSmarts("[CX3H1](=O)[#6]"),
    "Epoxide":          Chem.MolFromSmarts("C1OC1"),
    "Nitro_aromatic":   Chem.MolFromSmarts("[$(c[N+](=O)[O-]),$(cN(=O)=O)]"),
    "Acyl_halide":      Chem.MolFromSmarts("[CX3](=[OX1])[F,Cl,Br,I]"),
    "Thiourea":         Chem.MolFromSmarts("[NX3][CX3](=[SX1])[NX3]"),
}


def compute_structural_alerts(smi: str) -> dict:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return {}
    out = {}
    for name, cat in ALERT_CATALOGS.items():
        out[f"alert_{name}"] = int(cat.HasMatch(mol))
    warhead_hits = [k for k, patt in REACTIVE_WARHEADS.items() if patt and mol.HasSubstructMatch(patt)]
    out["alert_SureChEMBL_reactive"] = len(warhead_hits)
    out["reactive_groups"] = ";".join(warhead_hits) if warhead_hits else "None"
    out["has_furan_ring"] = int(mol.HasSubstructMatch(FURAN_SMARTS))
    out["total_alert_flags"] = out["alert_PAINS"] + out["alert_Brenk"] + out["alert_NIH"] + out["alert_ZINC"] + (1 if warhead_hits else 0)
    out["MW"] = round(Descriptors.MolWt(mol), 2)
    out["LogP"] = round(Descriptors.MolLogP(mol), 3)
    out["TPSA"] = round(rdMolDescriptors.CalcTPSA(mol), 2)
    out["HBD"] = rdMolDescriptors.CalcNumHBD(mol)
    out["HBA"] = rdMolDescriptors.CalcNumHBA(mol)
    out["RotB"] = rdMolDescriptors.CalcNumRotatableBonds(mol)
    out["QED"] = round(QED.qed(mol), 4)
    out["SA_Score"] = round(sascorer.calculateScore(mol), 3)
    try:
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:
        scaf = ""
    out["murcko_scaffold"] = scaf
    return out


# ---------------------------------------------------------------------------
# Step 1: Verify Real Clinical MCC950 (CHEMBL3183703 / PubChem CID 9910393)
# ---------------------------------------------------------------------------
def fetch_real_mcc950():
    print("\n[1/7] Verifying real clinical MCC950 (CHEMBL3183703 / PubChem CID 9910393) via ChEMBL API...")
    url = "https://www.ebi.ac.uk/chembl/api/data/molecule/CHEMBL3183703.json"
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    data = r.json()
    raw_smi = data["molecule_structures"]["canonical_smiles"]
    smi = canon_smiles(raw_smi)
    pref_name = data.get("pref_name") or "MCC950 (CRID3)"
    alerts = compute_structural_alerts(smi)
    assert alerts["has_furan_ring"] == 1, f"Expected furan ring in MCC950, got {smi}"
    print(f"  Verified {pref_name} (CHEMBL3183703): {smi}")
    print(f"  MW={alerts['MW']}, LogP={alerts['LogP']}, TPSA={alerts['TPSA']}, has_furan={alerts['has_furan_ring']}")
    return {
        "chembl_id": "CHEMBL3183703",
        "pubchem_cid": 9910393,
        "name": "MCC950",
        "pref_name": pref_name,
        "smiles": smi,
        **alerts,
    }


# ---------------------------------------------------------------------------
# Step 2: Fetch Real ChEMBL Bioactivity Data & Train Scaffold-Split QSAR
# ---------------------------------------------------------------------------
def fetch_chembl_activities(target_key: str, target_chembl_id: str, max_records: int = 4000) -> pd.DataFrame:
    cache_path = BIO_DIR / f"{target_key}_{target_chembl_id}_clean.csv"
    if cache_path.exists():
        df = pd.read_csv(cache_path)
        print(f"  [Cache] {target_key} ({target_chembl_id}): {len(df)} unique compounds")
        return df

    print(f"  Fetching ChEMBL bioactivity for {target_key} ({target_chembl_id})...")
    rows = []
    offset = 0
    limit = 1000
    base_url = "https://www.ebi.ac.uk/chembl/api/data/activity.json"

    while offset < max_records:
        params = {
            "target_chembl_id": target_chembl_id,
            "standard_type__in": "IC50,Ki,Kd",
            "standard_units": "nM",
            "limit": limit,
            "offset": offset,
        }
        r = requests.get(base_url, params=params, timeout=45)
        r.raise_for_status()
        payload = r.json()
        acts = payload.get("activities", [])
        if not acts:
            break
        for a in acts:
            smi = a.get("canonical_smiles")
            val = a.get("standard_value")
            rel = a.get("standard_relation")
            if not smi or val is None:
                continue
            try:
                val_f = float(val)
            except Exception:
                continue
            if val_f <= 0:
                continue
            # Keep exact '=' measurements, plus '>' inactives (>10 uM) for better inactive coverage
            if rel not in ("=", ">", ">="):
                continue
            if rel in (">", ">=") and val_f < 5000:
                continue
            pchembl = 9.0 - math.log10(val_f)
            if pchembl < 3.0 or pchembl > 11.5:
                continue
            rows.append({
                "molecule_chembl_id": a.get("molecule_chembl_id", ""),
                "raw_smiles": smi,
                "standard_type": a.get("standard_type", ""),
                "standard_relation": rel,
                "standard_value_nM": val_f,
                "pChEMBL": pchembl,
            })
        if not payload.get("page_meta", {}).get("next"):
            break
        offset += limit
        time.sleep(0.15)

    df_raw = pd.DataFrame(rows)
    if df_raw.empty:
        raise RuntimeError(f"No ChEMBL bioactivity rows found for {target_key} ({target_chembl_id})")

    # Canonicalize & filter small organic drug-like molecules
    df_raw["smiles"] = df_raw["raw_smiles"].apply(canon_smiles)
    df_raw = df_raw.dropna(subset=["smiles"]).copy()

    # Deduplicate by canonical SMILES (median pChEMBL)
    agg = df_raw.groupby("smiles", as_index=False).agg(
        molecule_chembl_id=("molecule_chembl_id", "first"),
        pChEMBL=("pChEMBL", "median"),
        n_measurements=("pChEMBL", "count"),
        min_nM=("standard_value_nM", "min"),
        relation=("standard_relation", "first"),
    )

    # Filter reasonable MW & compute descriptors + Murcko scaffold
    keep_rows = []
    for rec in agg.to_dict("records"):
        mol = Chem.MolFromSmiles(rec["smiles"])
        if mol is None:
            continue
        mw = Descriptors.MolWt(mol)
        if mw < 150 or mw > 700:
            continue
        rec["MW"] = round(mw, 2)
        rec["LogP"] = round(Descriptors.MolLogP(mol), 3)
        rec["HBD"] = rdMolDescriptors.CalcNumHBD(mol)
        rec["HBA"] = rdMolDescriptors.CalcNumHBA(mol)
        rec["RotB"] = rdMolDescriptors.CalcNumRotatableBonds(mol)
        rec["TPSA"] = round(rdMolDescriptors.CalcTPSA(mol), 2)
        try:
            rec["scaffold"] = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        except Exception:
            rec["scaffold"] = ""
        rec["active_label"] = int(rec["pChEMBL"] >= 6.5)  # IC50 <= 316 nM
        keep_rows.append(rec)

    df_clean = pd.DataFrame(keep_rows)
    df_clean.to_csv(cache_path, index=False)
    print(f"  Saved {target_key}: {len(df_clean)} unique molecules (Active pChEMBL>=6.5: {df_clean['active_label'].sum()})")
    return df_clean


def scaffold_split_indices(scaffolds, test_frac=0.2, seed=42):
    rng = np.random.default_rng(seed)
    scaf_to_idx = {}
    for i, s in enumerate(scaffolds):
        scaf_to_idx.setdefault(s if isinstance(s, str) else "", []).append(i)
    # Sort largest scaffolds first (classic DeepChem/MoleculeNet deterministic scaffold split)
    groups = sorted(scaf_to_idx.values(), key=lambda g: len(g), reverse=True)
    n_total = len(scaffolds)
    n_test_target = int(round(n_total * test_frac))
    train_idx, test_idx = [], []
    # Put larger scaffolds in train, smaller/novel scaffolds in test (strict generalization test)
    for g in groups:
        if len(train_idx) + len(g) <= n_total - n_test_target:
            train_idx.extend(g)
        else:
            test_idx.extend(g)
    # Fallback if test set ended up tiny or single-class
    if len(test_idx) < max(20, int(0.1 * n_total)):
        perm = rng.permutation(n_total)
        cut = int(round(n_total * (1 - test_frac)))
        train_idx, test_idx = perm[:cut].tolist(), perm[cut:].tolist()
    return np.array(train_idx), np.array(test_idx)


def train_qsar_models():
    print("\n[2/7] Fetching ChEMBL Bioactivity & Training Scaffold-Split QSAR Models (LightGBM vs RF)...")
    bio_dfs = {}
    metrics_rows = []
    trained_models = {}

    for tkey, info in MAIN_TARGETS.items():
        df = fetch_chembl_activities(tkey, info["chembl_id"])
        bio_dfs[tkey] = df

        X, valid_idx = featurize_smiles_list(df["smiles"].tolist())
        df_v = df.iloc[valid_idx].reset_index(drop=True)
        y_reg = df_v["pChEMBL"].values.astype(np.float32)
        y_cls = df_v["active_label"].values.astype(np.int32)

        tr_idx, te_idx = scaffold_split_indices(df_v["scaffold"].tolist(), test_frac=0.20, seed=42)
        # Ensure test has both classes
        if len(np.unique(y_cls[te_idx])) < 2:
            rng = np.random.default_rng(42)
            # group-level random split preserving scaffolds
            scafs = list(df_v["scaffold"].unique())
            rng.shuffle(scafs)
            tr_idx, te_idx = [], []
            for s in scafs:
                idxs = df_v.index[df_v["scaffold"] == s].tolist()
                if len(te_idx) < int(0.2 * len(df_v)):
                    te_idx.extend(idxs)
                else:
                    tr_idx.extend(idxs)
            tr_idx, te_idx = np.array(tr_idx), np.array(te_idx)

        X_tr, X_te = X[tr_idx], X[te_idx]
        yr_tr, yr_te = y_reg[tr_idx], y_reg[te_idx]
        yc_tr, yc_te = y_cls[tr_idx], y_cls[te_idx]

        # 1. LightGBM Regressor & Classifier
        lgb_reg = lgb.LGBMRegressor(
            n_estimators=400, learning_rate=0.05, num_leaves=31,
            subsample=0.8, colsample_bytree=0.7, min_child_samples=15,
            random_state=42, n_jobs=-1, verbose=-1
        )
        lgb_reg.fit(X_tr, yr_tr)
        pred_r_lgb = lgb_reg.predict(X_te)

        lgb_cls = lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=31,
            subsample=0.8, colsample_bytree=0.7, min_child_samples=15,
            class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1
        )
        lgb_cls.fit(X_tr, yc_tr)
        prob_lgb = lgb_cls.predict_proba(X_te)[:, 1]

        # 2. Random Forest Baseline
        rf_reg = RandomForestRegressor(n_estimators=200, max_features="sqrt", random_state=42, n_jobs=-1)
        rf_reg.fit(X_tr, yr_tr)
        pred_r_rf = rf_reg.predict(X_te)

        rf_cls = RandomForestClassifier(n_estimators=200, max_features="sqrt", class_weight="balanced", random_state=42, n_jobs=-1)
        rf_cls.fit(X_tr, yc_tr)
        prob_rf = rf_cls.predict_proba(X_te)[:, 1]

        # Refit final production LightGBM on 100% data for Stage 4 candidate scoring
        lgb_reg_full = lgb.LGBMRegressor(
            n_estimators=400, learning_rate=0.05, num_leaves=31,
            subsample=0.8, colsample_bytree=0.7, min_child_samples=15,
            random_state=42, n_jobs=-1, verbose=-1
        ).fit(X, y_reg)
        lgb_cls_full = lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=31,
            subsample=0.8, colsample_bytree=0.7, min_child_samples=15,
            class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1
        ).fit(X, y_cls)

        joblib.dump({"reg": lgb_reg_full, "cls": lgb_cls_full}, MODEL_DIR / f"qsar_lgbm_{tkey}.joblib")
        trained_models[tkey] = {"reg": lgb_reg_full, "cls": lgb_cls_full}

        row = {
            "target": tkey,
            "chembl_target_id": info["chembl_id"],
            "n_total": int(len(df_v)),
            "n_active_p65": int(y_cls.sum()),
            "n_train": int(len(tr_idx)),
            "n_test_unseen_scaffold": int(len(te_idx)),
            "LGBM_R2": round(float(r2_score(yr_te, pred_r_lgb)), 4),
            "LGBM_RMSE": round(float(math.sqrt(mean_squared_error(yr_te, pred_r_lgb))), 4),
            "LGBM_Spearman": round(float(spearmanr(yr_te, pred_r_lgb).statistic), 4),
            "LGBM_ROCAUC": round(float(roc_auc_score(yc_te, prob_lgb)), 4),
            "LGBM_PRAUC": round(float(average_precision_score(yc_te, prob_lgb)), 4),
            "LGBM_F1": round(float(f1_score(yc_te, (prob_lgb >= 0.5).astype(int))), 4),
            "RF_R2": round(float(r2_score(yr_te, pred_r_rf)), 4),
            "RF_RMSE": round(float(math.sqrt(mean_squared_error(yr_te, pred_r_rf))), 4),
            "RF_Spearman": round(float(spearmanr(yr_te, pred_r_rf).statistic), 4),
            "RF_ROCAUC": round(float(roc_auc_score(yc_te, prob_rf)), 4),
        }
        metrics_rows.append(row)
        print(
            f"  {tkey}: N={row['n_total']} (test={row['n_test_unseen_scaffold']}) | "
            f"LGBM R2={row['LGBM_R2']:.3f}, Spearman={row['LGBM_Spearman']:.3f}, ROC-AUC={row['LGBM_ROCAUC']:.3f} | "
            f"RF R2={row['RF_R2']:.3f}, ROC-AUC={row['RF_ROCAUC']:.3f}"
        )

    df_m = pd.DataFrame(metrics_rows)
    df_m.to_csv(OUT_DIR / "01_4개타겟_QSAR_성능요약.csv", index=False)
    df_m.to_excel(OUT_DIR / "01_4개타겟_QSAR_성능요약.xlsx", index=False)
    with open(RESULTS_DIR / "stage4_1_qsar_summary.json", "w", encoding="utf-8") as f:
        json.dump(metrics_rows, f, indent=2, ensure_ascii=False)
    return bio_dfs, trained_models, metrics_rows


def predict_qsar_df(smiles_list, trained_models):
    X, valid_idx = featurize_smiles_list(smiles_list)
    res = pd.DataFrame(index=range(len(smiles_list)))
    for tkey, mdict in trained_models.items():
        preds_p = np.full(len(smiles_list), np.nan)
        preds_prob = np.full(len(smiles_list), np.nan)
        preds_p[valid_idx] = mdict["reg"].predict(X)
        preds_prob[valid_idx] = mdict["cls"].predict_proba(X)[:, 1]
        res[f"QSAR_pIC50_{tkey}"] = np.round(preds_p, 3)
        res[f"QSAR_ProbActive_{tkey}"] = np.round(preds_prob, 4)
    return res


# ---------------------------------------------------------------------------
# Step 3: Build Property-Matched Active (30) vs Decoy (90) Docking Benchmark
# ---------------------------------------------------------------------------
def build_active_decoy_benchmark(bio_dfs):
    print("\n[3/7] Building Property-Matched Active (30) vs Decoy (90) Benchmark Sets (480 total)...")
    csv_path = OUT_DIR / "02_도킹분별력_활성비활성_벤치마크_480개.csv"
    sdf_path = OUT_DIR / "benchmark_active_decoy_3d.sdf"
    if csv_path.exists() and sdf_path.exists() and sdf_path.stat().st_size > 10000:
        df_bench = pd.read_csv(csv_path)
        balance_summary = []
        for tkey, grp in df_bench.groupby("target"):
            a = grp[grp["label"] == 1]
            d = grp[grp["label"] == 0]
            balance_summary.append({
                "target": tkey, "n_actives": int(len(a)), "n_decoys": int(len(d)),
                "mean_MW_active": round(float(a["MW"].mean()), 1),
                "mean_MW_decoy": round(float(d["MW"].mean()), 1),
                "mean_LogP_active": round(float(a["LogP"].mean()), 2),
                "mean_LogP_decoy": round(float(d["LogP"].mean()), 2),
            })
        print(f"  [Cache] Loaded {len(df_bench)} benchmark compounds & {sdf_path.name}")
        return df_bench, balance_summary, sdf_path

    bg_path = ROOT / "data" / "processed" / "stage1_cns_mpo_ge4.parquet"
    df_bg = pd.read_parquet(bg_path, columns=["chembl_id", "smiles", "MW", "LogP", "HBD", "HBA", "TPSA"])
    df_bg = df_bg.sample(n=25000, random_state=42).reset_index(drop=True)
    bg_mols, bg_fps, bg_rotb, bg_keep = [], [], [], []
    for idx, row in df_bg.iterrows():
        m = Chem.MolFromSmiles(row["smiles"])
        if m is None:
            continue
        bg_mols.append(m)
        bg_fps.append(morgan_fp(m))
        bg_rotb.append(rdMolDescriptors.CalcNumRotatableBonds(m))
        bg_keep.append(idx)
    df_bg = df_bg.iloc[bg_keep].reset_index(drop=True)
    df_bg["RotB"] = bg_rotb

    bench_rows = []
    balance_summary = []

    for tkey, df in bio_dfs.items():
        # Filter potent drug-like actives (IC50 <= 100 nM, i.e., pChEMBL >= 7.0)
        cand_act = df[(df["pChEMBL"] >= 7.0) & (df["MW"] >= 180) & (df["MW"] <= 550) & (df["relation"] == "=")].copy()
        cand_act = cand_act.sort_values("pChEMBL", ascending=False).reset_index(drop=True)

        # Greedy diverse active selection (Tanimoto < 0.55)
        sel_actives = []
        sel_act_fps = []
        for rec in cand_act.to_dict("records"):
            m = Chem.MolFromSmiles(rec["smiles"])
            if m is None:
                continue
            fp = morgan_fp(m)
            if sel_act_fps and max(DataStructs.BulkTanimotoSimilarity(fp, sel_act_fps)) >= 0.55:
                continue
            sel_actives.append(rec)
            sel_act_fps.append(fp)
            if len(sel_actives) >= 30:
                break

        # All known actives FP list for this target (to avoid false-negative decoys)
        all_act_df = df[df["pChEMBL"] >= 6.0]
        all_act_fps = [morgan_fp(Chem.MolFromSmiles(s)) for s in all_act_df["smiles"].tolist()[:1000] if Chem.MolFromSmiles(s)]

        # Match 3 property-matched decoys per active
        used_decoy_smi = set(df["smiles"].tolist())
        sel_decoys = []
        for act_i, act in enumerate(sel_actives):
            # Find background candidates matching MW (+/-35), LogP (+/-0.6), HBD (+/-1), HBA (+/-1), RotB (+/-2)
            mask = (
                (df_bg["MW"].sub(act["MW"]).abs() <= 35)
                & (df_bg["LogP"].sub(act["LogP"]).abs() <= 0.6)
                & (df_bg["HBD"].sub(act["HBD"]).abs() <= 1)
                & (df_bg["HBA"].sub(act["HBA"]).abs() <= 1)
                & (df_bg["RotB"].sub(act["RotB"]).abs() <= 2)
            )
            sub_idxs = df_bg.index[mask].tolist()
            if len(sub_idxs) < 15:
                mask2 = (df_bg["MW"].sub(act["MW"]).abs() <= 55) & (df_bg["LogP"].sub(act["LogP"]).abs() <= 1.0)
                sub_idxs = df_bg.index[mask2].tolist()

            matched = 0
            for bi in sub_idxs:
                bsmi = df_bg.at[bi, "smiles"]
                if bsmi in used_decoy_smi:
                    continue
                bfp = bg_fps[bi]
                if all_act_fps and max(DataStructs.BulkTanimotoSimilarity(bfp, all_act_fps)) > 0.35:
                    continue
                used_decoy_smi.add(bsmi)
                sel_decoys.append({
                    "bench_id": f"{tkey}_DEC_{len(sel_decoys)+1:03d}",
                    "target": tkey,
                    "label": 0,
                    "label_name": "Decoy",
                    "chembl_id": df_bg.at[bi, "chembl_id"],
                    "smiles": bsmi,
                    "pChEMBL": np.nan,
                    "MW": round(float(df_bg.at[bi, "MW"]), 2),
                    "LogP": round(float(df_bg.at[bi, "LogP"]), 3),
                    "HBD": int(df_bg.at[bi, "HBD"]),
                    "HBA": int(df_bg.at[bi, "HBA"]),
                    "RotB": int(df_bg.at[bi, "RotB"]),
                })
                matched += 1
                if matched >= 3:
                    break

        for ai, act in enumerate(sel_actives):
            bench_rows.append({
                "bench_id": f"{tkey}_ACT_{ai+1:03d}",
                "target": tkey,
                "label": 1,
                "label_name": "Active",
                "chembl_id": act["molecule_chembl_id"],
                "smiles": act["smiles"],
                "pChEMBL": round(float(act["pChEMBL"]), 3),
                "MW": act["MW"],
                "LogP": act["LogP"],
                "HBD": act["HBD"],
                "HBA": act["HBA"],
                "RotB": act["RotB"],
            })
        bench_rows.extend(sel_decoys)

        act_mw = np.mean([x["MW"] for x in sel_actives])
        dec_mw = np.mean([x["MW"] for x in sel_decoys])
        act_lp = np.mean([x["LogP"] for x in sel_actives])
        dec_lp = np.mean([x["LogP"] for x in sel_decoys])
        balance_summary.append({
            "target": tkey,
            "n_actives": len(sel_actives),
            "n_decoys": len(sel_decoys),
            "mean_MW_active": round(float(act_mw), 1),
            "mean_MW_decoy": round(float(dec_mw), 1),
            "mean_LogP_active": round(float(act_lp), 2),
            "mean_LogP_decoy": round(float(dec_lp), 2),
        })
        print(
            f"  {tkey}: {len(sel_actives)} Actives (MW={act_mw:.1f}, LogP={act_lp:.2f}) vs "
            f"{len(sel_decoys)} Decoys (MW={dec_mw:.1f}, LogP={dec_lp:.2f})"
        )

    df_bench = pd.DataFrame(bench_rows)
    df_bench.to_csv(OUT_DIR / "02_도킹분별력_활성비활성_벤치마크_480개.csv", index=False)

    # Generate 3D SDF for all benchmark molecules (ETKDGv3 + MMFF94) via ASCII temp path
    tmp_sdf = TMP_ASCII / "benchmark_active_decoy_3d.sdf"
    sdf_path = OUT_DIR / "benchmark_active_decoy_3d.sdf"
    writer = Chem.SDWriter(str(tmp_sdf))
    n_ok = 0
    for rec in bench_rows:
        mol = Chem.MolFromSmiles(rec["smiles"])
        if mol is None:
            continue
        mol = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        rc = AllChem.EmbedMolecule(mol, params)
        if rc != 0:
            rc = AllChem.EmbedMolecule(mol, randomSeed=42, useRandomCoords=True)
        if rc != 0:
            continue
        try:
            AllChem.MMFFOptimizeMolecule(mol, maxIters=200)
        except Exception:
            try:
                AllChem.UFFOptimizeMolecule(mol, maxIters=200)
            except Exception:
                pass
        mol.SetProp("_Name", rec["bench_id"])
        mol.SetProp("target", rec["target"])
        mol.SetProp("label", str(rec["label"]))
        mol.SetProp("chembl_id", str(rec["chembl_id"]))
        writer.write(mol)
        n_ok += 1
    writer.close()
    shutil.copy2(tmp_sdf, sdf_path)
    print(f"  Generated 3D benchmark SDF: {n_ok}/{len(bench_rows)} molecules -> {sdf_path.name}")
    return df_bench, balance_summary, sdf_path


# ---------------------------------------------------------------------------
# Step 4: Prepare 7th Target — CA2 Off-target (PDB: 3HS4, keeping ZN) & Redock
# ---------------------------------------------------------------------------
def compute_hungarian_heavy_rmsd(mol1, mol2):
    """Optimal element-matched heavy-atom RMSD (invariant to atom reordering)."""
    c1 = mol1.GetConformer()
    c2 = mol2.GetConformer()
    atoms1 = [(a.GetAtomicNum(), c1.GetAtomPosition(a.GetIdx())) for a in mol1.GetAtoms() if a.GetAtomicNum() > 1]
    atoms2 = [(a.GetAtomicNum(), c2.GetAtomPosition(a.GetIdx())) for a in mol2.GetAtoms() if a.GetAtomicNum() > 1]
    if len(atoms1) != len(atoms2):
        return np.nan
    by_el1, by_el2 = {}, {}
    for el, p in atoms1:
        by_el1.setdefault(el, []).append(np.array([p.x, p.y, p.z]))
    for el, p in atoms2:
        by_el2.setdefault(el, []).append(np.array([p.x, p.y, p.z]))
    sq_sum = 0.0
    n_tot = 0
    for el, pts1 in by_el1.items():
        pts2 = by_el2.get(el, [])
        if len(pts1) != len(pts2):
            return np.nan
        P1, P2 = np.array(pts1), np.array(pts2)
        dist2 = np.sum((P1[:, None, :] - P2[None, :, :]) ** 2, axis=-1)
        r_ind, c_ind = linear_sum_assignment(dist2)
        sq_sum += float(dist2[r_ind, c_ind].sum())
        n_tot += len(pts1)
    return math.sqrt(sq_sum / max(n_tot, 1))


def prepare_ca2_offtarget():
    print("\n[4/7] Preparing 7th Target: Human Carbonic Anhydrase II (CA2, PDB: 3HS4, keeping ZN)...")
    pdb_raw = CA2_DIR / "3HS4.pdb"
    if not pdb_raw.exists():
        r = requests.get("https://files.rcsb.org/download/3HS4.pdb", timeout=45)
        r.raise_for_status()
        pdb_raw.write_text(r.text, encoding="utf-8")

    # Work in ASCII temp dir for obabel / vina / RDKit C++ file I/O, then copy to CA2_DIR
    rec_pdb = TMP_ASCII / "CA2_3HS4_receptor.pdb"
    lig_pdb = TMP_ASCII / "CA2_3HS4_AZM_ref_ligand.pdb"
    rec_pdbqt = TMP_ASCII / "CA2_3HS4_receptor.pdbqt"
    lig_pdbqt = TMP_ASCII / "CA2_3HS4_AZM_ref_ligand.pdbqt"
    lig_sdf = TMP_ASCII / "CA2_3HS4_AZM_ref_ligand.sdf"

    rec_lines = []
    azm_by_resseq = {}
    zn_coord = None
    has_zn = False

    for line in pdb_raw.read_text(encoding="utf-8").splitlines():
        rec_type = line[:6].strip()
        chain = line[21:22] if len(line) > 21 else ""
        resname = line[17:20].strip() if len(line) > 20 else ""
        resseq = line[22:26].strip() if len(line) > 26 else ""
        altloc = line[16:17] if len(line) > 16 else " "
        if altloc not in (" ", "A"):
            continue
        if rec_type == "ATOM" and chain == "A":
            rec_lines.append(line[:16] + " " + line[17:])
        elif rec_type == "HETATM" and chain == "A" and resname == "ZN":
            rec_lines.append(line[:16] + " " + line[17:])
            zn_coord = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            has_zn = True
        elif rec_type == "HETATM" and chain == "A" and resname == "AZM":
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            azm_by_resseq.setdefault(resseq, []).append((line[:16] + " " + line[17:], xyz))

    # Pick the single active-site AZM residue closest to catalytic ZN ion!
    best_resseq = min(
        azm_by_resseq.keys(),
        key=lambda rs: min(np.linalg.norm(xyz - zn_coord) for _, xyz in azm_by_resseq[rs])
    )
    lig_lines = [ln for ln, _ in azm_by_resseq[best_resseq]]
    lig_coords = [xyz for _, xyz in azm_by_resseq[best_resseq]]
    print(f"  Selected active-site AZM resseq={best_resseq} (closest to ZN, {len(lig_lines)} atoms)")

    rec_pdb.write_text("\n".join(rec_lines) + "\nEND\n", encoding="utf-8")
    lig_pdb.write_text("\n".join(lig_lines) + "\nEND\n", encoding="utf-8")

    coords = np.array(lig_coords)
    center = coords.mean(axis=0)
    span = coords.max(axis=0) - coords.min(axis=0)
    box_size = np.maximum(20.0, span + 10.0)
    ca2_box = {
        "center_x": round(float(center[0]), 3),
        "center_y": round(float(center[1]), 3),
        "center_z": round(float(center[2]), 3),
        "size_x": round(float(box_size[0]), 1),
        "size_y": round(float(box_size[1]), 1),
        "size_z": round(float(box_size[2]), 1),
    }

    # Convert receptor & ligand via OpenBabel
    subprocess.run(["obabel", str(rec_pdb), "-O", str(rec_pdbqt), "-xr", "-p", "7.4"], check=True, capture_output=True)
    # Fix ZN charge/type in PDBQT if OpenBabel wrote 0.000
    pdbqt_txt = rec_pdbqt.read_text(encoding="utf-8")
    fixed_lines = []
    for ln in pdbqt_txt.splitlines():
        if ln.startswith(("ATOM", "HETATM")) and "ZN" in ln[12:21]:
            ln = ln[:70] + " 2.000 Zn"
        fixed_lines.append(ln)
    rec_pdbqt.write_text("\n".join(fixed_lines) + "\n", encoding="utf-8")

    subprocess.run(["obabel", str(lig_pdb), "-O", str(lig_pdbqt), "-p", "7.4"], check=True, capture_output=True)
    subprocess.run(["obabel", str(lig_pdb), "-O", str(lig_sdf), "-p", "7.4"], check=True, capture_output=True)

    # Redock AZM with AutoDock Vina locally (ASCII paths)
    redock_out = TMP_ASCII / "CA2_3HS4_redock_out.pdbqt"
    redock_sdf = TMP_ASCII / "CA2_3HS4_redock_out.sdf"
    vina_cmd = [
        "vina",
        "--receptor", str(rec_pdbqt),
        "--ligand", str(lig_pdbqt),
        "--center_x", str(ca2_box["center_x"]),
        "--center_y", str(ca2_box["center_y"]),
        "--center_z", str(ca2_box["center_z"]),
        "--size_x", str(ca2_box["size_x"]),
        "--size_y", str(ca2_box["size_y"]),
        "--size_z", str(ca2_box["size_z"]),
        "--exhaustiveness", "16",
        "--num_modes", "5",
        "--seed", "42",
        "--out", str(redock_out),
    ]
    res = subprocess.run(vina_cmd, check=True, capture_output=True, text=True)
    best_dg = np.nan
    for ln in res.stdout.splitlines():
        parts = ln.split()
        if len(parts) >= 2 and parts[0] == "1":
            try:
                best_dg = float(parts[1])
                break
            except Exception:
                pass
    subprocess.run(["obabel", str(redock_out), "-O", str(redock_sdf)], check=True, capture_output=True)

    ref_mol = Chem.MolFromPDBBlock(lig_pdb.read_text(encoding="utf-8"), removeHs=True, sanitize=False)
    suppl = Chem.SDMolSupplier(str(redock_sdf), removeHs=True, sanitize=False)
    dock_mol = suppl[0] if len(suppl) > 0 else None
    rmsd = compute_hungarian_heavy_rmsd(ref_mol, dock_mol) if (ref_mol and dock_mol) else np.nan
    status = "PASS" if (not np.isnan(rmsd) and rmsd <= 2.0) else "CHECK"

    # Copy all final CA2 files to Korean CA2_DIR
    for p in [rec_pdb, lig_pdb, rec_pdbqt, lig_pdbqt, lig_sdf, redock_out, redock_sdf]:
        shutil.copy2(p, CA2_DIR / p.name)

    ca2_info = {
        "key": "CA2",
        "pdb_id": "3HS4",
        "uniprot": "P00918",
        "resolution_A": 1.10,
        "ref_ligand": "AZM",
        "zinc_retained": has_zn,
        "docking_box": ca2_box,
        "redock_vina_dG": round(float(best_dg), 3) if not np.isnan(best_dg) else None,
        "redock_rmsd_A": round(float(rmsd), 3) if not np.isnan(rmsd) else None,
        "redock_status": status,
    }
    with open(CA2_DIR / "ca2_redocking_summary.json", "w", encoding="utf-8") as f:
        json.dump(ca2_info, f, indent=2)
    print(f"  CA2 (3HS4, ZN={has_zn}): Redock dG={best_dg:.3f} kcal/mol, RMSD={rmsd:.3f} A ({status})")
    return ca2_info


# ---------------------------------------------------------------------------
# Step 5: 3D Protein-Ligand Residue Interaction Analysis (Top 4 vs Crystal Ref)
# ---------------------------------------------------------------------------
HYDROPHOBIC_RES = {"ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO", "TYR"}
AROMATIC_RES = {"PHE", "TYR", "TRP", "HIS"}
CHARGED_RES = {"ASP", "GLU", "LYS", "ARG", "HIS"}


def parse_receptor_atoms(pdb_path: Path):
    atoms = []
    for ln in pdb_path.read_text(encoding="utf-8").splitlines():
        if not ln.startswith(("ATOM", "HETATM")):
            continue
        atom_name = ln[12:16].strip()
        resname = ln[17:20].strip()
        chain = ln[21:22].strip()
        resseq = ln[22:26].strip()
        elem = ln[76:78].strip().upper() if len(ln) >= 78 else atom_name[0].upper()
        if elem == "H":
            continue
        x = float(ln[30:38])
        y = float(ln[38:46])
        z = float(ln[46:54])
        atoms.append({
            "res_id": f"{resname}{resseq}({chain})",
            "resname": resname,
            "atom_name": atom_name,
            "elem": elem,
            "xyz": np.array([x, y, z]),
        })
    return atoms


def profile_3d_interactions(rec_atoms, lig_mol):
    if lig_mol is None or lig_mol.GetNumConformers() == 0:
        return {"hbonds": [], "hydrophobic": [], "aromatic": [], "all_contact_residues": []}
    conf = lig_mol.GetConformer()
    rec_xyz = np.array([a["xyz"] for a in rec_atoms])

    hbonds = set()
    hydrophobic = set()
    aromatic = set()
    all_contacts = set()

    for atom in lig_mol.GetAtoms():
        z_num = atom.GetAtomicNum()
        if z_num <= 1:
            continue
        pos = conf.GetAtomPosition(atom.GetIdx())
        lxyz = np.array([pos.x, pos.y, pos.z])
        dists = np.linalg.norm(rec_xyz - lxyz, axis=1)
        close_idxs = np.where(dists <= 4.5)[0]
        is_polar_lig = z_num in (7, 8, 9, 16)  # N, O, F, S
        is_arom_lig = atom.GetIsAromatic()

        for ci in close_idxs:
            d = dists[ci]
            ra = rec_atoms[ci]
            rid = ra["res_id"]
            if d <= 4.0:
                all_contacts.add(rid)
            # H-bond proxy: polar heavy atom to polar heavy atom <= 3.5 A
            if d <= 3.5 and is_polar_lig and ra["elem"] in ("N", "O", "S"):
                hbonds.add(rid)
            # Hydrophobic contact: C to C in hydrophobic residue <= 4.0 A
            if d <= 4.0 and z_num == 6 and ra["elem"] == "C" and ra["resname"] in HYDROPHOBIC_RES:
                hydrophobic.add(rid)
            # Aromatic / pi-stacking proxy: aromatic ligand atom to aromatic sidechain <= 4.3 A
            if d <= 4.3 and is_arom_lig and ra["resname"] in AROMATIC_RES and ra["atom_name"] not in ("N", "CA", "C", "O"):
                aromatic.add(rid)

    return {
        "hbonds": sorted(hbonds),
        "hydrophobic": sorted(hydrophobic),
        "aromatic": sorted(aromatic),
        "all_contact_residues": sorted(all_contacts),
    }


def load_best_gnina_pose(sdf_gz_path: Path, target_chembl_id: str):
    best_mol = None
    best_aff = -999.0
    with gzip.open(sdf_gz_path, "rb") as gz:
        suppl = Chem.ForwardSDMolSupplier(gz, removeHs=True, sanitize=False)
        for m in suppl:
            if m is None:
                continue
            name = m.GetProp("_Name") if m.HasProp("_Name") else ""
            if name == target_chembl_id:
                try:
                    aff = float(m.GetProp("CNNaffinity"))
                except Exception:
                    aff = 0.0
                if aff > best_aff:
                    best_aff = aff
                    best_mol = m
    return best_mol, best_aff


def analyze_top4_3d_interactions():
    print("\n[5/7] Performing 3D Residue-Level Interaction Profiling (Stage 3 Top 4 vs Crystal Ligands)...")
    rec_dir = ROOT / "data" / "stage3_0_단백질전처리_재도킹검증"
    pose_dir = ROOT / "data" / "stage3_Colab_GPU패키지" / "extracted_results" / "gnina_poses"

    pairs = [
        ("NLRP3", "7ALV", "RM5", "CHEMBL3476787", "Strategy3_NLRP3"),
        ("OGA",   "5M7S", "NHT", "CHEMBL4908026", "Strategy1A_OGA"),
        ("CSF1R", "6T2W", "M9T", "CHEMBL4898135", "Strategy1B_CSF1R"),
        ("RIPK1", "4ITJ", "1HX", "CHEMBL3453195", "Strategy2_Dual_RIPK1"),
        ("CSF1R", "6T2W", "M9T", "CHEMBL3453195", "Strategy2_Dual_CSF1R"),
    ]

    rows = []
    for tkey, pdb_id, ref_code, cid, strat in pairs:
        rec_pdb = rec_dir / f"{tkey}_{pdb_id}_receptor.pdb"
        ref_pdb = rec_dir / f"{tkey}_{pdb_id}_{ref_code}_ref_ligand.pdb"
        pose_gz = pose_dir / f"gnina_{tkey}_out.sdf.gz"

        rec_atoms = parse_receptor_atoms(rec_pdb)
        ref_mol = Chem.MolFromPDBBlock(ref_pdb.read_text(encoding="utf-8"), removeHs=True, sanitize=False)
        if ref_mol:
            try:
                Chem.SanitizeMol(ref_mol)
            except Exception:
                pass
        cand_mol, cand_aff = load_best_gnina_pose(pose_gz, cid)
        if cand_mol:
            try:
                Chem.SanitizeMol(cand_mol)
            except Exception:
                pass

        ref_int = profile_3d_interactions(rec_atoms, ref_mol)
        cand_int = profile_3d_interactions(rec_atoms, cand_mol)

        ref_set = set(ref_int["all_contact_residues"])
        cand_set = set(cand_int["all_contact_residues"])
        shared = sorted(ref_set & cand_set)
        overlap_pct = round(100.0 * len(shared) / max(len(ref_set), 1), 1)

        rec_row = {
            "strategy": strat,
            "target": tkey,
            "pdb_id": pdb_id,
            "ref_ligand": ref_code,
            "candidate_id": cid,
            "candidate_CNNaff": round(cand_aff, 3),
            "ref_contact_count": len(ref_set),
            "cand_contact_count": len(cand_set),
            "shared_pocket_residues_count": len(shared),
            "pocket_overlap_pct": overlap_pct,
            "cand_hbonds": ", ".join(cand_int["hbonds"][:10]),
            "ref_hbonds": ", ".join(ref_int["hbonds"][:10]),
            "cand_aromatic": ", ".join(cand_int["aromatic"][:8]),
            "shared_key_residues": ", ".join(shared[:15]),
        }
        rows.append(rec_row)
        print(
            f"  {strat} ({cid} in {tkey}): {len(shared)}/{len(ref_set)} key pocket residues shared ({overlap_pct}%) | "
            f"H-bonds={len(cand_int['hbonds'])}, Arom={len(cand_int['aromatic'])}"
        )

    df_int = pd.DataFrame(rows)
    df_int.to_csv(OUT_DIR / "03_Top4_3D결합잔기_상호작용분석.csv", index=False)
    df_int.to_excel(OUT_DIR / "03_Top4_3D결합잔기_상호작용분석.xlsx", index=False)
    with open(RESULTS_DIR / "stage4_1_3d_interactions.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    return df_int


# ---------------------------------------------------------------------------
# Step 6: Select ~20 Diverse Multi-Series Seeds + Full 41-Endpoint ADMET-AI Baseline
# ---------------------------------------------------------------------------
def select_diverse_seeds(mcc950_info, trained_models):
    print("\n[6/7] Selecting ~20 Structurally Diverse Multi-Series Seeds (Tanimoto < 0.40)...")
    t1 = pd.read_parquet(ROOT / "data" / "stage3_Tier1_3of3" / "01_Tier1_전체3D도킹_1489개.parquet")
    t2 = pd.read_parquet(ROOT / "data" / "stage3_Tier2_2of3" / "01_Tier2_전체3D도킹_3386개.parquet")
    adc = pd.read_csv(ROOT / "data" / "stage3_ADCNet_저BBB풀" / "02_ADCNet_투입용_상위15개.csv")
    df_oral = pd.concat([t1, t2], ignore_index=True)

    selected = []
    used_ids = set()

    def pick_diverse_from(df_sorted, n_pick, group_label, primary_target, opt_goal, must_include_id=None):
        picked = []
        picked_fps = []
        # First force-pick must_include_id (the #1 winner)
        if must_include_id and must_include_id not in used_ids:
            sub = df_sorted[df_sorted["chembl_id"] == must_include_id]
            if not sub.empty:
                rec = sub.iloc[0].to_dict()
                m = Chem.MolFromSmiles(rec["smiles"])
                if m:
                    picked.append((rec, 1))
                    picked_fps.append(morgan_fp(m))
                    used_ids.add(must_include_id)

        rank_counter = 2 if picked else 1
        for rec in df_sorted.to_dict("records"):
            if len(picked) >= n_pick:
                break
            cid = rec["chembl_id"]
            if cid in used_ids:
                continue
            m = Chem.MolFromSmiles(rec["smiles"])
            if m is None:
                continue
            fp = morgan_fp(m)
            if picked_fps and max(DataStructs.BulkTanimotoSimilarity(fp, picked_fps)) >= 0.40:
                continue
            picked.append((rec, rank_counter))
            picked_fps.append(fp)
            used_ids.add(cid)
            rank_counter += 1

        for rec, rnk in picked:
            selected.append({
                "seed_id": f"{group_label}_S{rnk}",
                "chembl_id": rec["chembl_id"],
                "smiles": canon_smiles(rec["smiles"]),
                "seed_group": group_label,
                "series_rank": rnk,
                "source_pool": rec.get("source_group", ""),
                "primary_target": primary_target,
                "optimization_goal": opt_goal,
                "parent_vina_NLRP3": rec.get("vina_NLRP3", np.nan),
                "parent_vina_OGA": rec.get("vina_OGA", np.nan),
                "parent_vina_RIPK1": rec.get("vina_RIPK1", np.nan),
                "parent_vina_CSF1R": rec.get("vina_CSF1R", np.nan),
                "parent_CNNaff_NLRP3": rec.get("CNNaff_NLRP3", np.nan),
                "parent_CNNaff_OGA": rec.get("CNNaff_OGA", np.nan),
                "parent_CNNaff_RIPK1": rec.get("CNNaff_RIPK1", np.nan),
                "parent_CNNaff_CSF1R": rec.get("CNNaff_CSF1R", np.nan),
                "parent_CNNaff_HexB": rec.get("CNNaff_HexB", np.nan),
                "parent_CNNaff_cKIT": rec.get("CNNaff_cKIT", np.nan),
            })

    # Group A1: NLRP3 Top 4 diverse GNINA-scored oral scaffolds
    df_nlrp3 = df_oral.dropna(subset=["CNNaff_NLRP3"]).sort_values(
        ["CNNaff_NLRP3", "cns_admet_score"], ascending=[False, False]
    )
    pick_diverse_from(
        df_nlrp3, 4, "GrpA_NLRP3", "NLRP3",
        "Boost NLRP3 CNNaff >7.5, lower DILI/hERG <0.30, improve SA <2.8, avoid CA2",
        must_include_id="CHEMBL3476787"
    )

    # Group A2: OGA Selective vs HexB Top 4 diverse scaffolds
    df_oga = df_oral.dropna(subset=["CNNaff_OGA", "dCNN_OGA_vs_HexB"]).copy()
    df_oga["oga_sel_rank"] = df_oga["CNNaff_OGA"] + 0.8 * df_oga["dCNN_OGA_vs_HexB"]
    df_oga = df_oga.sort_values("oga_sel_rank", ascending=False)
    pick_diverse_from(
        df_oga, 4, "GrpA_OGA", "OGA",
        "Maintain OGA potency & HexB avoidance while eliminating c-KIT off-target & lowering DILI/hERG <0.30",
        must_include_id="CHEMBL4908026"
    )

    # Group A3: CSF1R Selective vs c-KIT Top 4 diverse scaffolds
    df_csf = df_oral.dropna(subset=["CNNaff_CSF1R", "dCNN_CSF1R_vs_cKIT"]).copy()
    df_csf["csf_sel_rank"] = df_csf["CNNaff_CSF1R"] + 0.8 * df_csf["dCNN_CSF1R_vs_cKIT"]
    df_csf = df_csf.sort_values("csf_sel_rank", ascending=False)
    pick_diverse_from(
        df_csf, 4, "GrpA_CSF1R", "CSF1R",
        "Maximize CSF1R 3D CNNscore (>0.80) & c-KIT selectivity (>+1.8) while keeping ultra-clean ADMET",
        must_include_id="CHEMBL4898135"
    )

    # Group A4: Dual RIPK1+CSF1R Top 4 diverse scaffolds
    df_dual = df_oral.dropna(subset=["gnina_dual_RIPK1_CSF1R"]).sort_values(
        ["gnina_dual_RIPK1_CSF1R", "cns_admet_score"], ascending=[False, False]
    )
    pick_diverse_from(
        df_dual, 4, "GrpA_Dual_RIPK1_CSF1R", "RIPK1+CSF1R",
        "Retain dual RIPK1+CSF1R binding while pushing DILI/hERG/AMES <0.30 & widening c-KIT selectivity",
        must_include_id="CHEMBL3453195"
    )

    # Group B: Top 3 diverse High-Affinity Low-BBB / ADCNet Rescue Pool
    adc_sorted = adc.sort_values("best_main_vina", ascending=True)
    pick_diverse_from(
        adc_sorted, 3, "GrpB_ADC_NearMiss", "RIPK1+NLRP3",
        "Bioisostere replacement of -COOH/-NH2 to unlock oral BBB >0.85 while retaining <-9.5 binding (vs ADCNet native)",
        must_include_id="CHEMBL3450036"
    )

    # Group C: Real clinical-failure benchmark MCC950 (CHEMBL3545110)
    selected.append({
        "seed_id": "GrpC_Clinical_MCC950",
        "chembl_id": mcc950_info["chembl_id"],
        "smiles": mcc950_info["smiles"],
        "seed_group": "GrpC_Clinical_Rescue",
        "series_rank": 1,
        "source_pool": "Clinical_Phase2_Fail",
        "primary_target": "NLRP3",
        "optimization_goal": "Replace toxic furan ring, reduce DILI <0.40, boost BBB >0.85, avoid CA2 off-target",
        "parent_vina_NLRP3": np.nan, "parent_vina_OGA": np.nan,
        "parent_vina_RIPK1": np.nan, "parent_vina_CSF1R": np.nan,
        "parent_CNNaff_NLRP3": np.nan, "parent_CNNaff_OGA": np.nan,
        "parent_CNNaff_RIPK1": np.nan, "parent_CNNaff_CSF1R": np.nan,
        "parent_CNNaff_HexB": np.nan, "parent_CNNaff_cKIT": np.nan,
    })

    df_seeds = pd.DataFrame(selected)
    print(f"  Selected {len(df_seeds)} diverse multi-series seeds across {df_seeds['seed_group'].nunique()} groups!")

    # Compute RDKit alerts + QSAR predictions + FULL 41-endpoint ADMET-AI baseline on all 20 seeds
    alert_df = pd.DataFrame([compute_structural_alerts(s) for s in df_seeds["smiles"]])
    qsar_df = predict_qsar_df(df_seeds["smiles"].tolist(), trained_models)

    print("  Running FULL 41-endpoint ADMET-AI safety scan on all 20 seeds...")
    from admet_ai import ADMETModel
    admet_model = ADMETModel()
    admet_preds = admet_model.predict(smiles=df_seeds["smiles"].tolist()).reset_index(drop=True)

    # Compute pairwise internal diversity of the 20 seeds
    fps = [morgan_fp(Chem.MolFromSmiles(s)) for s in df_seeds["smiles"]]
    sims = []
    for i in range(len(fps)):
        for j in range(i + 1, len(fps)):
            sims.append(DataStructs.TanimotoSimilarity(fps[i], fps[j]))
    int_div = 1.0 - float(np.mean(sims))
    print(f"  20-Seed Internal Diversity (1 - mean Tanimoto): {int_div:.4f}")

    # Combine carefully avoiding duplicate columns
    for col in alert_df.columns:
        df_seeds[col] = alert_df[col].values
    for col in qsar_df.columns:
        df_seeds[col] = qsar_df[col].values
    for col in admet_preds.columns:
        if col not in df_seeds.columns:
            df_seeds[col] = admet_preds[col].values

    # Summarize Tox21 12-pathway risk count (>0.50) & CYP inhibition count (>0.50)
    tox21_cols = [c for c in admet_preds.columns if c.startswith(("NR-", "SR-"))]
    cyp_cols = [c for c in ["CYP1A2_Veith", "CYP2C19_Veith", "CYP2C9_Veith", "CYP2D6_Veith", "CYP3A4_Veith"] if c in admet_preds.columns]
    df_seeds["Tox21_flags_gt05"] = (df_seeds[tox21_cols] > 0.50).sum(axis=1)
    df_seeds["CYP_inhib_flags_gt05"] = (df_seeds[cyp_cols] > 0.50).sum(axis=1)

    df_seeds.to_csv(OUT_DIR / "04_REINVENT4_다중시드_20개_Before기준표.csv", index=False)
    df_seeds.to_excel(OUT_DIR / "04_REINVENT4_다중시드_20개_Before기준표.xlsx", index=False)

    # Print MCC950 real baseline ADMET!
    m_row = df_seeds[df_seeds["seed_id"] == "GrpC_Clinical_MCC950"].iloc[0]
    print(
        f"  Real MCC950 (CHEMBL3545110) Baseline: BBB={m_row['BBB_Martins']:.3f}, "
        f"DILI={m_row['DILI']:.3f}, hERG={m_row['hERG']:.3f}, AMES={m_row['AMES']:.3f}, "
        f"ClinTox={m_row['ClinTox']:.3f}, Tox21_flags={m_row['Tox21_flags_gt05']}, "
        f"has_furan={m_row['has_furan_ring']}, QSAR_pIC50_NLRP3={m_row['QSAR_pIC50_NLRP3']:.2f}"
    )

    return df_seeds, int_div, tox21_cols, cyp_cols


# ---------------------------------------------------------------------------
# Step 7: Package `stage4_colab_bundle.zip` for Colab T4 GPU
# ---------------------------------------------------------------------------
def package_colab_bundle(df_seeds, df_bench, bench_sdf, ca2_info):
    print("\n[7/7] Packaging stage4_colab_bundle.zip for Colab T4 GPU...")
    rec_dir = ROOT / "data" / "stage3_0_단백질전처리_재도킹검증"
    with open(RESULTS_DIR / "pdb_targets_summary.json", "r", encoding="utf-8") as f:
        pdb_sum = json.load(f)

    boxes_7 = {}
    for t in pdb_sum["targets"]:
        boxes_7[t["key"]] = {
            "pdb_id": t["pdb_id"],
            "category": t["category"],
            "receptor_pdb": f"{t['key']}_{t['pdb_id']}_receptor.pdb",
            "receptor_pdbqt": f"{t['key']}_{t['pdb_id']}_receptor.pdbqt",
            **t["docking_box"],
        }
    boxes_7["CA2"] = {
        "pdb_id": "3HS4",
        "category": "Off-target",
        "receptor_pdb": "CA2_3HS4_receptor.pdb",
        "receptor_pdbqt": "CA2_3HS4_receptor.pdbqt",
        **ca2_info["docking_box"],
    }

    boxes_json_path = OUT_DIR / "docking_boxes_7targets.json"
    with open(boxes_json_path, "w", encoding="utf-8") as f:
        json.dump(boxes_7, f, indent=2)

    # Also build 3D SDF for the 20 parent seeds (via ASCII temp path)
    tmp_seeds_sdf = TMP_ASCII / "seeds_20_parents_3d.sdf"
    seeds_sdf = OUT_DIR / "seeds_20_parents_3d.sdf"
    w = Chem.SDWriter(str(tmp_seeds_sdf))
    for rec in df_seeds.to_dict("records"):
        m = Chem.MolFromSmiles(rec["smiles"])
        if m is None:
            continue
        m = Chem.AddHs(m)
        p = AllChem.ETKDGv3()
        p.randomSeed = 42
        if AllChem.EmbedMolecule(m, p) != 0:
            AllChem.EmbedMolecule(m, randomSeed=42, useRandomCoords=True)
        try:
            AllChem.MMFFOptimizeMolecule(m, maxIters=200)
        except Exception:
            pass
        m.SetProp("_Name", rec["chembl_id"])
        m.SetProp("seed_id", rec["seed_id"])
        m.SetProp("primary_target", rec["primary_target"])
        w.write(m)
    w.close()
    shutil.copy2(tmp_seeds_sdf, seeds_sdf)

    bundle_path = OUT_DIR / "stage4_colab_bundle.zip"
    with zipfile.ZipFile(bundle_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(boxes_json_path, "docking_boxes_7targets.json")
        zf.write(OUT_DIR / "04_REINVENT4_다중시드_20개_Before기준표.csv", "seeds_20_multi_series.csv")
        zf.write(seeds_sdf, "seeds_20_parents_3d.sdf")
        zf.write(OUT_DIR / "02_도킹분별력_활성비활성_벤치마크_480개.csv", "benchmark_active_decoy_meta.csv")
        zf.write(bench_sdf, "benchmark_active_decoy_3d.sdf")

        # Add 6 existing receptors (PDB + PDBQT)
        for key, info in boxes_7.items():
            if key == "CA2":
                zf.write(CA2_DIR / info["receptor_pdb"], f"receptors/{info['receptor_pdb']}")
                zf.write(CA2_DIR / info["receptor_pdbqt"], f"receptors/{info['receptor_pdbqt']}")
                zf.write(CA2_DIR / "CA2_3HS4_AZM_ref_ligand.sdf", "ref_ligands/CA2_3HS4_AZM_ref_ligand.sdf")
            else:
                zf.write(rec_dir / info["receptor_pdb"], f"receptors/{info['receptor_pdb']}")
                zf.write(rec_dir / info["receptor_pdbqt"], f"receptors/{info['receptor_pdbqt']}")

    size_mb = bundle_path.stat().st_size / (1024 * 1024)
    print(f"  Created {bundle_path.name} ({size_mb:.2f} MB) with 7 receptors + 480 benchmark + 20 multi-series seeds!")
    return bundle_path


def main():
    t0 = time.time()
    mcc950_info = fetch_real_mcc950()
    bio_dfs, trained_models, qsar_metrics = train_qsar_models()
    df_bench, bench_balance, bench_sdf = build_active_decoy_benchmark(bio_dfs)
    ca2_info = prepare_ca2_offtarget()
    df_int = analyze_top4_3d_interactions()
    df_seeds, seed_div, tox21_cols, cyp_cols = select_diverse_seeds(mcc950_info, trained_models)
    bundle_path = package_colab_bundle(df_seeds, df_bench, bench_sdf, ca2_info)

    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "mcc950_verified": mcc950_info,
        "qsar_metrics": qsar_metrics,
        "benchmark_balance": bench_balance,
        "ca2_offtarget": ca2_info,
        "n_seeds_selected": int(len(df_seeds)),
        "seeds_internal_diversity": round(seed_div, 4),
        "tox21_endpoints_count": len(tox21_cols),
        "cyp_endpoints_count": len(cyp_cols),
        "colab_bundle_path": str(bundle_path),
    }
    with open(RESULTS_DIR / "stage4_1_prep_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n=== Stage 4-1 Complete in {summary['elapsed_sec']}s ===")


if __name__ == "__main__":
    main()
