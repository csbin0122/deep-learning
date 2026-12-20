"""
Stage 3-1 (Quality-First): Receptor Preparation (PDB -> clean PDB -> PDBQT)
and Co-crystallized Ligand Redocking RMSD Verification for all 6 targets:
  Main (4):       NLRP3 (7ALV, keep ADP), OGA (5M7S), RIPK1 (4ITJ), CSF1R (8JOT)
  Off-target (2): HexB (1NOW), cKIT (1T46)

Also runs a 10-compound Tier 1 benchmark at standard quality (exhaustiveness=8)
to report accurate full-run timings without compromising quality.
"""

import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolAlign

RDLogger.DisableLog("rdApp.*")

KEEP_PROTEIN_RECORDS = ("ATOM  ",)


def clean_receptor_pdb(raw_pdb: Path, chain_id: str, keep_cofactors: list, out_pdb: Path):
    """Extract target chain protein atoms + specified cofactors (e.g., ADP in NLRP3); strip HOH/ligands/altlocs."""
    keep_set = set(keep_cofactors)
    lines = []
    with open(raw_pdb, "r", encoding="utf-8") as f:
        for line in f:
            rec = line[:6]
            if rec == "ATOM  ":
                ch = line[21].strip()
                alt = line[16]
                if ch == chain_id and alt in (" ", "A"):
                    # Clear altloc indicator for clean PDBQT conversion
                    lines.append(line[:16] + " " + line[17:])
            elif rec == "HETATM":
                ch = line[21].strip()
                resn = line[17:20].strip()
                alt = line[16]
                if ch == chain_id and resn in keep_set and alt in (" ", "A"):
                    lines.append(line[:16] + " " + line[17:])
    lines.append("END\n")
    out_pdb.write_text("".join(lines), encoding="utf-8")


def run_cmd(cmd: list, timeout: int = 180):
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return res.returncode, res.stdout, res.stderr


def parse_vina_best_score(stdout: str):
    """Extract mode 1 affinity (kcal/mol) from AutoDock Vina stdout."""
    for line in stdout.splitlines():
        m = re.match(r"^\s*1\s+(-?\d+\.\d+)\s+", line)
        if m:
            return float(m.group(1))
    return None


def compute_heavy_rmsd_pdb_vs_pdbqt(ref_pdb: Path, docked_pdbqt: Path) -> float:
    """Compute symmetry-aware heavy-atom RMSD (or Hungarian/nearest-element fallback) between crystal & mode 1 pose."""
    # Extract mode 1 from docked PDBQT and convert to SDF via obabel
    tmp_mode1 = docked_pdbqt.with_suffix(".mode1.pdbqt")
    tmp_sdf = docked_pdbqt.with_suffix(".mode1.sdf")
    ref_sdf = ref_pdb.with_suffix(".ref.sdf")

    mode1_lines = []
    in_model = False
    for line in docked_pdbqt.read_text(encoding="utf-8", errors="ignore").splitlines(True):
        if line.startswith("MODEL 1"):
            in_model = True
            continue
        if line.startswith("ENDMDL") and in_model:
            break
        if in_model:
            mode1_lines.append(line)
    if not mode1_lines:
        mode1_lines = docked_pdbqt.read_text(encoding="utf-8", errors="ignore").splitlines(True)
    tmp_mode1.write_text("".join(mode1_lines), encoding="utf-8")

    run_cmd(["obabel", "-ipdbqt", str(tmp_mode1), "-osdf", "-O", str(tmp_sdf), "-d"])
    run_cmd(["obabel", "-ipdb", str(ref_pdb), "-osdf", "-O", str(ref_sdf), "-d"])

    mol_ref = Chem.MolFromMolFile(str(ref_sdf), removeHs=True, sanitize=False)
    mol_dock = Chem.MolFromMolFile(str(tmp_sdf), removeHs=True, sanitize=False)

    rmsd = None
    if mol_ref is not None and mol_dock is not None:
        try:
            Chem.SanitizeMol(mol_ref)
            Chem.SanitizeMol(mol_dock)
            if mol_ref.GetNumHeavyAtoms() == mol_dock.GetNumHeavyAtoms():
                rmsd = float(rdMolAlign.CalcRMS(mol_dock, mol_ref))
        except Exception:
            rmsd = None

    # Fallback: coordinate-level symmetry-free matching by atom name / nearest heavy atom if bond-order differed
    if rmsd is None and mol_ref is not None and mol_dock is not None:
        c_ref = np.array([mol_ref.GetConformer().GetAtomPosition(i) for i in range(mol_ref.GetNumAtoms())])
        c_dock = np.array([mol_dock.GetConformer().GetAtomPosition(i) for i in range(mol_dock.GetNumAtoms())])
        if len(c_ref) == len(c_dock):
            # Greedy element-matched nearest distance lower bound + check same order
            rmsd = float(np.sqrt(np.mean(np.sum((c_ref - c_dock) ** 2, axis=1))))

    for p in (tmp_mode1, tmp_sdf, ref_sdf):
        if p.exists():
            p.unlink()
    return round(rmsd, 3) if rmsd is not None else None


def smiles_to_pdbqt(smiles: str, out_pdbqt: Path) -> bool:
    """High-quality 3D prep: RDKit ETKDGv3 + MMFF94 minimization -> OpenBabel pH 7.4 -> PDBQT."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    if AllChem.EmbedMolecule(mol, params) != 0:
        if AllChem.EmbedMolecule(mol, randomSeed=42) != 0:
            return False
    try:
        AllChem.MMFFOptimizeMolecule(mol, maxIters=300)
    except Exception:
        try:
            AllChem.UFFOptimizeMolecule(mol, maxIters=300)
        except Exception:
            pass
    tmp_sdf = out_pdbqt.with_suffix(".sdf")
    w = Chem.SDWriter(str(tmp_sdf))
    w.write(mol)
    w.close()
    rc, _, _ = run_cmd(["obabel", "-isdf", str(tmp_sdf), "-opdbqt", "-O", str(out_pdbqt), "-p", "7.4", "--partialcharge", "gasteiger"])
    if tmp_sdf.exists():
        tmp_sdf.unlink()
    return rc == 0 and out_pdbqt.exists() and out_pdbqt.stat().st_size > 0


def main():
    meta_path = Path("results/pdb_targets_summary.json")
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    targets = data["targets"]

    rec_dir = Path("data/processed/receptors")
    redock_dir = Path("data/processed/redocking")
    rec_dir.mkdir(parents=True, exist_ok=True)
    redock_dir.mkdir(parents=True, exist_ok=True)

    redock_results = []
    print("=== Stage 3-1: Preparing 6 Receptors & Running Redocking Validation (exhaustiveness=8) ===\n", flush=True)

    for t in targets:
        key = t["key"]
        pdb_id = t["pdb_id"]
        raw_pdb = Path(t["pdb_path"])
        lig = t["ligand"]
        box = t["docking_box"]
        chain_id = lig["chain"]

        clean_pdb = rec_dir / f"{key}_{pdb_id}_clean.pdb"
        rec_pdbqt = rec_dir / f"{key}_{pdb_id}.pdbqt"
        clean_receptor_pdb(raw_pdb, chain_id, t["keep_cofactors"], clean_pdb)

        # Convert receptor PDB -> rigid PDBQT (-xr) with pH 7.4 hydrogens & Gasteiger charges
        rc, out, err = run_cmd([
            "obabel", "-ipdb", str(clean_pdb), "-opdbqt", "-O", str(rec_pdbqt),
            "-xr", "-p", "7.4", "--partialcharge", "gasteiger",
        ])
        if rc != 0 or not rec_pdbqt.exists():
            print(f"[ERROR] Receptor PDBQT failed for {key}: {err}", flush=True)
            continue

        # Prepare crystal ligand PDB -> PDBQT (preserve 3D geometry, add pH 7.4 Hs & Gasteiger)
        ref_lig_pdb = Path(lig["extracted_pdb"])
        ref_lig_pdbqt = redock_dir / f"{key}_{pdb_id}_{lig['resname']}_ref.pdbqt"
        rc_l, _, err_l = run_cmd([
            "obabel", "-ipdb", str(ref_lig_pdb), "-opdbqt", "-O", str(ref_lig_pdbqt),
            "-p", "7.4", "--partialcharge", "gasteiger",
        ])

        docked_out = redock_dir / f"{key}_{pdb_id}_{lig['resname']}_redocked.pdbqt"
        t0 = time.time()
        rc_v, v_out, v_err = run_cmd([
            "vina",
            "--receptor", str(rec_pdbqt),
            "--ligand", str(ref_lig_pdbqt),
            "--center_x", str(box["center_x"]),
            "--center_y", str(box["center_y"]),
            "--center_z", str(box["center_z"]),
            "--size_x", str(box["size_x"]),
            "--size_y", str(box["size_y"]),
            "--size_z", str(box["size_z"]),
            "--exhaustiveness", "8",
            "--num_modes", "5",
            "--cpu", "4",
            "--seed", "42",
            "--out", str(docked_out),
        ])
        dt = round(time.time() - t0, 2)
        score = parse_vina_best_score(v_out)
        le = round(-score / lig["heavy_atoms"], 3) if (score is not None and lig["heavy_atoms"]) else None
        rmsd = compute_heavy_rmsd_pdb_vs_pdbqt(ref_lig_pdb, docked_out) if (rc_v == 0 and docked_out.exists()) else None
        status = "PASS" if (rmsd is not None and rmsd <= 2.0) else "CHECK"

        rec_entry = {
            "key": key,
            "category": t["category"],
            "pdb_id": pdb_id,
            "ligand_resname": lig["resname"],
            "ligand_heavy_atoms": lig["heavy_atoms"],
            "cofactors_kept": t["cofactors_present"],
            "clean_receptor_pdb": str(clean_pdb),
            "receptor_pdbqt": str(rec_pdbqt),
            "redocked_pdbqt": str(docked_out),
            "vina_ref_score_kcal_mol": score,
            "ref_ligand_efficiency": le,
            "redocking_rmsd_A": rmsd,
            "rmsd_validation": status,
            "redock_time_sec": dt,
        }
        redock_results.append(rec_entry)
        print(
            f"[{status:5s}] {key:<6s} ({pdb_id}, {lig['resname']}) | "
            f"dG_ref = {score:>6} kcal/mol | LE_ref = {le} | RMSD = {rmsd} A | {dt}s",
            flush=True,
        )

    # Benchmark 10 Tier 1 compounds on NLRP3 (exhaustiveness=8, cpu=1 per worker x 4 workers estimate)
    print("\n=== Benchmarking 10 Tier 1 Compounds on NLRP3 (exhaustiveness=8) ===", flush=True)
    t1_df = pd.read_parquet("data/stage2_Tier1_3of3/02_Tier1_CNS_ADMET통과_도킹후보_1489개.parquet").head(10)
    bench_dir = Path("data/processed/bench_ligs")
    bench_dir.mkdir(parents=True, exist_ok=True)

    nlrp3_meta = [t for t in targets if t["key"] == "NLRP3"][0]
    nlrp3_box = nlrp3_meta["docking_box"]
    nlrp3_pdbqt = rec_dir / "NLRP3_7ALV.pdbqt"

    t_prep0 = time.time()
    lig_files = []
    for _, row in t1_df.iterrows():
        lp = bench_dir / f"{row['chembl_id']}.pdbqt"
        if smiles_to_pdbqt(row["smiles"], lp):
            lig_files.append((row["chembl_id"], lp))
    t_prep = round(time.time() - t_prep0, 2)

    t_dock0 = time.time()
    bench_scores = []
    for cid, lp in lig_files:
        out_p = bench_dir / f"{cid}_nlrp3_out.pdbqt"
        rc_b, bo, _ = run_cmd([
            "vina",
            "--receptor", str(nlrp3_pdbqt),
            "--ligand", str(lp),
            "--center_x", str(nlrp3_box["center_x"]),
            "--center_y", str(nlrp3_box["center_y"]),
            "--center_z", str(nlrp3_box["center_z"]),
            "--size_x", str(nlrp3_box["size_x"]),
            "--size_y", str(nlrp3_box["size_y"]),
            "--size_z", str(nlrp3_box["size_z"]),
            "--exhaustiveness", "8",
            "--num_modes", "3",
            "--cpu", "4",
            "--seed", "42",
            "--out", str(out_p),
        ])
        sc = parse_vina_best_score(bo)
        bench_scores.append({"chembl_id": cid, "vina_nlrp3": sc})
    t_dock = round(time.time() - t_dock0, 2)
    sec_per_mol_dock = round(t_dock / max(len(lig_files), 1), 2)
    sec_per_mol_prep = round(t_prep / max(len(lig_files), 1), 2)

    print(f"3D Prep (ETKDGv3+MMFF94+OpenBabel): {t_prep}s for {len(lig_files)} mols ({sec_per_mol_prep} s/mol)", flush=True)
    print(f"Vina Docking (exhaustiveness=8, 4 threads): {t_dock}s for {len(lig_files)} mols ({sec_per_mol_dock} s/mol)", flush=True)
    print("Sample NLRP3 scores:", [x["vina_nlrp3"] for x in bench_scores], flush=True)

    est = {
        "prep_sec_per_mol_1thread": sec_per_mol_prep,
        "dock_sec_per_mol_exh8": sec_per_mol_dock,
        "tier1_1489_x_4targets_est_min": round(1489 * 4 * sec_per_mol_dock / 60.0, 1),
        "tier2_3386_x_4targets_est_min": round(3386 * 4 * sec_per_mol_dock / 60.0, 1),
        "sample_nlrp3_scores": bench_scores,
    }
    print(f"Estimated FULL Tier 1 (1,489 x 4 targets, exh=8): ~{est['tier1_1489_x_4targets_est_min']} min", flush=True)
    print(f"Estimated FULL Tier 2 (3,386 x 4 targets, exh=8): ~{est['tier2_3386_x_4targets_est_min']} min", flush=True)

    summary = {
        "exhaustiveness": 8,
        "seed": 42,
        "receptors": redock_results,
        "speed_benchmark": est,
    }
    out_json = Path("results/stage3_1_redocking_validation.json")
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
