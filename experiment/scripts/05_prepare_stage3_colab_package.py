"""
Stage 3-2: High-Quality 3D Ligand Preparation (5,018 compounds: Tier 1 + Tier 2 + ADCNet Pool)
and Self-Contained Google Colab T4 GPU Package Builder (Uni-Dock + GNINA).

Quality-first 3D prep:
  1. RDKit ETKDGv3 3D conformer generation (seed=42) + MMFF94 force-field minimization (4 CPU workers)
  2. OpenBabel pH 7.4 protonation + Gasteiger partial charges -> SDF + individual PDBQT files
  3. Bundles 6 validated receptors + manifest + metadata + 5,018 ligands into:
       data/stage3_Colab_GPU패키지/stage3_docking_bundle.zip
"""

import json
import shutil
import subprocess
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")


def _init_worker():
    RDLogger.DisableLog("rdApp.*")


def _embed_chunk(rows):
    """rows: list of (chembl_id, smiles). Returns list of (chembl_id, heavy_atoms, molblock_str_or_None)."""
    out = []
    for cid, smi in rows:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            out.append((cid, 0, None))
            continue
        n_ha = mol.GetNumHeavyAtoms()
        mol_h = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        rc = AllChem.EmbedMolecule(mol_h, params)
        if rc != 0:
            rc = AllChem.EmbedMolecule(mol_h, randomSeed=42)
        if rc != 0:
            out.append((cid, n_ha, None))
            continue
        try:
            if AllChem.MMFFHasAllMoleculeParams(mol_h):
                AllChem.MMFFOptimizeMolecule(mol_h, maxIters=300)
            else:
                AllChem.UFFOptimizeMolecule(mol_h, maxIters=300)
        except Exception:
            try:
                AllChem.UFFOptimizeMolecule(mol_h, maxIters=300)
            except Exception:
                pass
        mol_h.SetProp("_Name", cid)
        mol_h.SetProp("chembl_id", cid)
        out.append((cid, n_ha, Chem.MolToMolBlock(mol_h)))
    return out


def run_cmd(cmd, timeout=600):
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return res.returncode, res.stdout, res.stderr


def main():
    t0 = time.time()
    pkg_dir = Path("data/stage3_Colab_GPU패키지")
    work_dir = pkg_dir / "_staging"
    pdbqt_dir = work_dir / "ligands_pdbqt"
    rec_dst = work_dir / "receptors"

    if work_dir.exists():
        shutil.rmtree(work_dir)
    pdbqt_dir.mkdir(parents=True, exist_ok=True)
    rec_dst.mkdir(parents=True, exist_ok=True)

    # 1. Load all Stage 2 passed compounds (Tier 1 + Tier 2 + ADCNet rescue pools)
    t1_oral = pd.read_parquet("data/stage2_Tier1_3of3/02_Tier1_CNS_ADMET통과_도킹후보_1489개.parquet")
    t1_oral["source_group"] = "Tier1_Oral"
    t2_oral = pd.read_parquet("data/stage2_Tier2_2of3/02_Tier2_CNS_ADMET통과_도킹후보_3386개.parquet")
    t2_oral["source_group"] = "Tier2_Oral"
    t1_adc = pd.read_parquet("data/stage2_Tier1_3of3/03_Tier1_ADCNet용_저BBB_안전풀_8개.parquet")
    t1_adc["source_group"] = "Tier1_ADC"
    t2_adc = pd.read_parquet("data/stage2_Tier2_2of3/03_Tier2_ADCNet용_저BBB_안전풀_135개.parquet")
    t2_adc["source_group"] = "Tier2_ADC"

    all_df = pd.concat([t1_oral, t2_oral, t1_adc, t2_adc], ignore_index=True)
    before_dedup = len(all_df)
    all_df = all_df.drop_duplicates(subset=["chembl_id"]).reset_index(drop=True)
    print(f"Loaded total unique candidates: {len(all_df):,} (before dedup: {before_dedup:,})", flush=True)
    print(all_df["source_group"].value_counts().to_string(), flush=True)

    # 2. Parallel 3D ETKDGv3 + MMFF94 conformer generation
    rows = list(zip(all_df["chembl_id"].astype(str).tolist(), all_df["smiles"].astype(str).tolist()))
    chunk_size = 250
    chunks = [rows[i : i + chunk_size] for i in range(0, len(rows), chunk_size)]

    print(f"\nGenerating 3D ETKDGv3 + MMFF94 conformers for {len(rows):,} molecules (4 CPU workers)...", flush=True)
    raw_sdf_path = work_dir / "ligands_raw_3d.sdf"
    ha_map = {}
    ok_ids = []
    fail_ids = []

    with ProcessPoolExecutor(max_workers=4, initializer=_init_worker) as pool, open(raw_sdf_path, "w", encoding="utf-8") as fout:
        done = 0
        for batch_res in pool.map(_embed_chunk, chunks):
            for cid, n_ha, mb in batch_res:
                ha_map[cid] = n_ha
                if mb is not None:
                    fout.write(mb)
                    fout.write(f">  <chembl_id>\n{cid}\n\n$$$$\n")
                    ok_ids.append(cid)
                else:
                    fail_ids.append(cid)
            done += len(batch_res)
            if done % 1000 == 0 or done == len(rows):
                print(f"  3D Conformers: {done:,}/{len(rows):,} | OK={len(ok_ids):,} | Fail={len(fail_ids)} | {time.time()-t0:.1f}s", flush=True)

    all_df["heavy_atoms"] = all_df["chembl_id"].map(ha_map).fillna(0).astype(int)
    all_df["prep_3d_ok"] = all_df["chembl_id"].isin(set(ok_ids))
    all_df.to_parquet(work_dir / "candidates_metadata.parquet", index=False)
    all_df.to_csv(work_dir / "candidates_metadata.csv", index=False, encoding="utf-8-sig")

    # 3. Single-process OpenBabel pH 7.4 protonation -> ligands_ph74.sdf
    print("\nProtonating at pH 7.4 via OpenBabel...", flush=True)
    ph74_sdf = work_dir / "ligands_ph74.sdf"
    rc1, _, err1 = run_cmd(["obabel", "-isdf", str(raw_sdf_path), "-osdf", "-O", str(ph74_sdf), "-p", "7.4"])
    if rc1 != 0 or not ph74_sdf.exists():
        raise RuntimeError(f"OpenBabel pH 7.4 SDF failed: {err1[:400]}")
    raw_sdf_path.unlink()
    print(f"  Created {ph74_sdf.name} ({ph74_sdf.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)

    # 4. Convert ligands_ph74.sdf -> individual Gasteiger-charged PDBQT files named by chembl_id
    print("Converting to individual PDBQT files for Uni-Dock / AutoDock Vina...", flush=True)
    # Use obabel -m to split into temp numbered files, then rename cleanly by molecule title (<chembl_id>.pdbqt)
    tmp_split_dir = work_dir / "_tmp_pdbqt"
    tmp_split_dir.mkdir(exist_ok=True)
    rc2, _, err2 = run_cmd([
        "obabel", "-isdf", str(ph74_sdf), "-opdbqt",
        "-O", str(tmp_split_dir / "lig_.pdbqt"), "-m", "--partialcharge", "gasteiger"
    ], timeout=600)
    if rc2 != 0:
        print(f"  [WARN] obabel pdbqt returned {rc2}: {err2[:300]}", flush=True)

    pdbqt_count = 0
    for f in sorted(tmp_split_dir.glob("lig_*.pdbqt")):
        txt = f.read_text(encoding="utf-8", errors="ignore")
        name = None
        for line in txt.splitlines()[:10]:
            if line.startswith("REMARK  Name ="):
                name = line.split("=", 1)[1].strip()
                break
        if name and name.startswith("CHEMBL"):
            shutil.move(str(f), str(pdbqt_dir / f"{name}.pdbqt"))
            pdbqt_count += 1
        else:
            f.unlink()
    shutil.rmtree(tmp_split_dir, ignore_errors=True)
    print(f"  Created {pdbqt_count:,} individual <CHEMBL_ID>.pdbqt files in {time.time()-t0:.1f}s", flush=True)

    # 5. Copy 6 validated receptors + manifest from Stage 3-1
    s30_dir = Path("data/stage3_0_단백질전처리_재도킹검증")
    for f in s30_dir.glob("*"):
        if f.is_file():
            shutil.copy2(f, rec_dst / f.name)
    shutil.copy2("results/stage3_1_redocking_validation.json", work_dir / "targets_manifest.json")

    # 6. Create single self-contained ZIP bundle for Google Colab T4 GPU
    zip_path = pkg_dir / "stage3_docking_bundle.zip"
    if zip_path.exists():
        zip_path.unlink()
    print(f"\nPackaging Colab GPU bundle -> {zip_path} ...", flush=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file_path in sorted(work_dir.rglob("*")):
            if file_path.is_file():
                rel = file_path.relative_to(work_dir)
                zf.write(file_path, arcname=str(rel))

    zip_mb = round(zip_path.stat().st_size / (1024 * 1024), 2)
    elapsed = round(time.time() - t0, 2)

    # Save summary JSON
    summary = {
        "total_input_candidates": len(all_df),
        "group_counts": all_df["source_group"].value_counts().to_dict(),
        "prep_3d_success": len(ok_ids),
        "prep_3d_failed": len(fail_ids),
        "pdbqt_files_created": pdbqt_count,
        "receptors_included": 6,
        "bundle_zip": str(zip_path),
        "bundle_size_mb": zip_mb,
        "elapsed_seconds": elapsed,
    }
    (pkg_dir / "00_패키지_생성_요약.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    Path("results/stage3_2_prep_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Clean staging directory to save disk space (keep the zip + summary!)
    shutil.rmtree(work_dir, ignore_errors=True)

    print("\n=== Stage 3-2 Package Build Completed ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
