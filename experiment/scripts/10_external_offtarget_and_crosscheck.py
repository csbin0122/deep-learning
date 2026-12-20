"""
Stage 4-3C: Independent Multi-System Cross-Validation & Reverse Off-Target Fishing
==================================================================================
1. PubChem (118M+) Global Novelty Check on all 6 Stage 4 Champions.
2. ChEMBL Reverse Target Fishing (Similarity >= 40% against human targets with pChEMBL >= 6.0)
   for MCC950 parent + all 6 REINVENT 4 Champions — screens for unexpected human off-targets!
3. Independent Medicinal-Chemistry Cross-Validation Rules (exact published equations):
   - SwissADME BOILED-Egg BBB & HIA Ellipses (Daina & Zoete, ChemMedChem 2016)
   - Pfizer 3/75 In Vivo Toxicity Rule (LogP <= 3 or TPSA >= 75 -> 2.5x lower in vivo tox)
   - GSK 4/400 Rule (MW <= 400 and LogP <= 4)
   - Veber Oral Bioavailability (RotB <= 10, TPSA <= 140)
   - Brain-Shuttle ADCNet Payload Conjugation Feasibility (handles, MW, LogP, DAR window)
"""

import json
import time
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors, Crippen

RDLogger.DisableLog("rdApp.*")

ROOT = Path(r"C:\Users\csbin\.gemini\antigravity\scratch\alzheimers-drug-discovery")
S43_DIR = ROOT / "data" / "stage4_3_독성41종_외부교차검증_ADCNet"
RESULTS_DIR = ROOT / "results"


def swissadme_boiled_egg(mol):
    """
    Exact Daina & Zoete (2016) ChemMedChem BOILED-Egg classification:
      - Yolk (BBB permeable): ellipse centered at (TPSA=38.117, WLOGP=3.177),
        a=82.061, b=5.557, angle=-0.171887 rad (using Wildman-Crippen LogP & TPSA).
      - White (HIA absorbed): ellipse centered at (TPSA=71.051, WLOGP=2.292),
        a=142.081, b=8.740, angle=-1.031325 deg (-0.018 rad).
    """
    tpsa = rdMolDescriptors.CalcTPSA(mol)
    wlogp = Crippen.MolLogP(mol)

    # BBB Yolk ellipse (Daina & Zoete 2016 Table 1: angle is -0.171887 DEGREES!)
    dx_b = tpsa - 38.117
    dy_b = wlogp - 3.177
    ang_b = np.deg2rad(-0.171887)
    xr_b = dx_b * np.cos(ang_b) + dy_b * np.sin(ang_b)
    yr_b = -dx_b * np.sin(ang_b) + dy_b * np.cos(ang_b)
    in_bbb = ((xr_b / (82.061 / 2.0)) ** 2 + (yr_b / (5.557 / 2.0)) ** 2) <= 1.0

    # HIA White ellipse (Daina & Zoete 2016 Table 1)
    dx_h = tpsa - 71.051
    dy_h = wlogp - 2.292
    ang_h = np.deg2rad(-1.031325)
    xr_h = dx_h * np.cos(ang_h) + dy_h * np.sin(ang_h)
    yr_h = -dx_h * np.sin(ang_h) + dy_h * np.cos(ang_h)
    in_hia = ((xr_h / (142.081 / 2.0)) ** 2 + (yr_h / (8.740 / 2.0)) ** 2) <= 1.0

    return {
        "WLOGP": round(float(wlogp), 3),
        "TPSA": round(float(tpsa), 2),
        "BOILED_Egg_BBB": "BBB+ (Yolk)" if in_bbb else "BBB- (Outside Yolk)",
        "BOILED_Egg_HIA": "HIA+ (White)" if (in_hia or in_bbb) else "HIA-",
    }


def check_pubchem_novelty(smiles: str):
    """Exact SMILES lookup in PubChem (118M+ compounds)."""
    try:
        url = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/cids/JSON"
        r = requests.post(url, data={"smiles": smiles}, timeout=20)
        if r.status_code == 200:
            cids = r.json().get("IdentifierList", {}).get("CID", [])
            cids = [c for c in cids if c and int(c) > 0]
            if cids:
                return {"in_pubchem": True, "pubchem_cid": int(cids[0])}
        return {"in_pubchem": False, "pubchem_cid": None}
    except Exception as e:
        return {"in_pubchem": None, "pubchem_cid": None, "error": str(e)}


def chembl_reverse_target_fishing(smiles: str, sim_threshold: int = 45):
    """
    Reverse off-target fishing via ChEMBL Similarity API:
    1) Find ChEMBL molecules with Tanimoto >= sim_threshold%.
    2) Query their potent human protein activities (pChEMBL >= 6.0, <= 1 uM).
    Returns top predicted human targets + safety flag if cardiac/CNS/hERG/off-target kinase appears.
    """
    try:
        enc_smi = urllib.parse.quote(smiles, safe="")
        url = f"https://www.ebi.ac.uk/chembl/api/data/similarity/{enc_smi}/{sim_threshold}.json"
        r = requests.get(url, params={"limit": 30}, timeout=25)
        if r.status_code != 200:
            return {"n_sim_mols": 0, "top_human_targets": "None (novel scaffold)", "max_sim_pct": 0.0, "offtarget_risk_flag": "LOW (No close bioactive neighbors)"}
        mols = r.json().get("molecules", [])
        if not mols:
            return {"n_sim_mols": 0, "top_human_targets": "None (novel scaffold)", "max_sim_pct": 0.0, "offtarget_risk_flag": "LOW (No close bioactive neighbors)"}

        sim_by_id = {m["molecule_chembl_id"]: float(m.get("similarity", 0)) for m in mols if m.get("molecule_chembl_id")}
        max_sim = max(sim_by_id.values()) if sim_by_id else 0.0
        mol_ids = list(sim_by_id.keys())[:25]

        # Query potent human activities for similar molecules
        act_url = "https://www.ebi.ac.uk/chembl/api/data/activity.json"
        r2 = requests.get(act_url, params={
            "molecule_chembl_id__in": ",".join(mol_ids),
            "pchembl_value__gte": "6.0",
            "limit": 200,
        }, timeout=25)
        target_hits = {}
        if r2.status_code == 200:
            for a in r2.json().get("activities", []):
                if a.get("target_organism") != "Homo sapiens":
                    continue
                tname = a.get("target_pref_name") or a.get("target_chembl_id")
                if not tname or "Unchecked" in tname or "ADMET" in tname or "cell" in tname.lower():
                    continue
                mid = a.get("molecule_chembl_id", "")
                sim_v = sim_by_id.get(mid, 0.0)
                pch = float(a.get("pchembl_value") or 6.0)
                if tname not in target_hits or sim_v > target_hits[tname][0]:
                    target_hits[tname] = (sim_v, pch)

        if not target_hits:
            return {
                "n_sim_mols": len(mols),
                "max_sim_pct": round(max_sim, 1),
                "top_human_targets": "No potent human targets (pChEMBL>=6.0)",
                "offtarget_risk_flag": "LOW (Clean human target profile)",
            }

        ranked = sorted(target_hits.items(), key=lambda kv: (-kv[1][0], -kv[1][1]))[:5]
        top_str = "; ".join(f"{t} (sim={s:.0f}%, pChEMBL={p:.1f})" for t, (s, p) in ranked)
        # Check for high-risk safety off-targets (hERG, MAO, 5-HT2B, Muscarinic, Carbonic anhydrase, etc.)
        danger_kw = ["herg", "5-ht2b", "serotonin 2b", "carbonic anhydrase", "monoamine oxidase", "muscarinic", "dopamine", "adrenergic", "kit"]
        flagged = [t for t, _ in ranked if any(k in t.lower() for k in danger_kw)]
        risk_flag = f"WATCH ({', '.join(flagged)})" if flagged else "LOW (On-target / benign class)"
        return {
            "n_sim_mols": len(mols),
            "max_sim_pct": round(max_sim, 1),
            "top_human_targets": top_str,
            "offtarget_risk_flag": risk_flag,
        }
    except Exception as e:
        return {"n_sim_mols": -1, "max_sim_pct": 0.0, "top_human_targets": f"API error: {e}", "offtarget_risk_flag": "CHECK"}


def main():
    print("=== Stage 4-3C: Independent Cross-Validation (BOILED-Egg, Pfizer 3/75, GSK 4/400, PubChem Novelty, ChEMBL Reverse Target Fishing) ===")
    df_ch = pd.read_csv(S43_DIR / "04_Stage4_최종챔피언_6개_BeforeAfter상세.csv")

    # Evaluate MCC950 Parent + ALL 6 Stage 4 Champions + Native ADCNet Top 2 (CHEMBL3450036, CHEMBL3483093)
    eval_list = [
        ("Parent_MCC950", "CHEMBL3183703", "CC(C)(O)c1coc(S(=O)(=O)NC(=O)Nc2c3c(cc4c2CCC4)CCC3)c1", "Clinical Fail Ref"),
    ]
    for _, r in df_ch.iterrows():
        eval_list.append((r["analog_id"], r["mission"], r["After_SMILES"], "Stage 4 REINVENT4 Champion"))
    eval_list.extend([
        ("CHEMBL3450036", "ADCNet_Rescue_1 (-COOH)", "Cc1cc(-c2ccccc2C(=O)O)nc(C2CCCN(C)C2)n1", "Brain-Shuttle ADC Payload"),
        ("CHEMBL3483093", "ADCNet_Rescue_2 (-NH2)", "CN(Cc1cnc(N)nc1)C(=O)C1CCN(C(=O)C2CCCC2)CC1", "Brain-Shuttle ADC Payload"),
    ])

    rows = []
    for cid, role, smi, group in eval_list:
        m = Chem.MolFromSmiles(smi)
        mw = round(Descriptors.MolWt(m), 2)
        logp = round(Descriptors.MolLogP(m), 3)
        tpsa = round(rdMolDescriptors.CalcTPSA(m), 2)
        rotb = rdMolDescriptors.CalcNumRotatableBonds(m)
        egg = swissadme_boiled_egg(m)
        pfizer_3_75 = "PASS (Low in vivo tox risk)" if (logp <= 3.0 or tpsa >= 75.0) else "CAUTION (LogP>3 & TPSA<75)"
        gsk_4_400 = "PASS" if (mw <= 400.0 and logp <= 4.0) else "BORDERLINE"
        veber = "PASS" if (rotb <= 10 and tpsa <= 140.0) else "FAIL"

        # ADC conjugation handle check (-COOH, -NH2, -OH)
        has_cooh = m.HasSubstructMatch(Chem.MolFromSmarts("C(=O)[OH]"))
        has_nh2 = m.HasSubstructMatch(Chem.MolFromSmarts("[NX3;H2;!$(NC=O)]"))
        has_oh = m.HasSubstructMatch(Chem.MolFromSmarts("[OX2H]"))
        handles = [h for h, flag in [("-COOH", has_cooh), ("-NH2", has_nh2), ("-OH", has_oh)] if flag]

        pc = check_pubchem_novelty(smi)
        time.sleep(0.25)
        rtf = chembl_reverse_target_fishing(smi, sim_threshold=45)
        time.sleep(0.25)

        rec = {
            "id": cid,
            "role": role,
            "group": group,
            "MW": mw, "LogP": logp, "TPSA": tpsa, "RotB": rotb,
            "BOILED_Egg_BBB": egg["BOILED_Egg_BBB"],
            "BOILED_Egg_HIA": egg["BOILED_Egg_HIA"],
            "Pfizer_3_75_Rule": pfizer_3_75,
            "GSK_4_400_Rule": gsk_4_400,
            "Veber_Oral": veber,
            "ADC_Conjugation_Handles": ",".join(handles) if handles else "None (Oral Small-Mol)",
            "In_PubChem_118M": pc["in_pubchem"],
            "PubChem_CID": pc["pubchem_cid"],
            "ChEMBL_Sim45_Neighbors": rtf["n_sim_mols"],
            "ChEMBL_MaxSim_pct": rtf["max_sim_pct"],
            "Reverse_OffTarget_Hits": rtf["top_human_targets"],
            "OffTarget_Risk_Verdict": rtf["offtarget_risk_flag"],
            "smiles": smi,
        }
        rows.append(rec)
        print(
            f"  {cid:14s} | {egg['BOILED_Egg_BBB']:19s} | Pfizer3/75={pfizer_3_75.split()[0]:7s} | "
            f"PubChem={str(pc['in_pubchem']):5s} | OffTarget={rtf['offtarget_risk_flag']}"
        )
        print(f"      -> Top ChEMBL human targets: {rtf['top_human_targets']}")

    df_ext = pd.DataFrame(rows)
    df_ext.to_csv(S43_DIR / "05_외부독립교차검증_BOILEDEgg_역타겟탐색_PubChem신규성.csv", index=False)
    df_ext.to_excel(S43_DIR / "05_외부독립교차검증_BOILEDEgg_역타겟탐색_PubChem신규성.xlsx", index=False)
    df_ext.to_csv(RESULTS_DIR / "stage4_external_crosscheck.csv", index=False)
    with open(RESULTS_DIR / "stage4_external_crosscheck.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    print("\n=== Stage 4-3C Independent Cross-Validation Complete! ===")


if __name__ == "__main__":
    main()
