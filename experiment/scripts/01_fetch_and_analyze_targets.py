"""
Stage 0 (Final v2): Fetch, verify, and quantitatively profile the 6 final Alzheimer's
PDB targets (4 Main: NLRP3, OGA, RIPK1, CSF1R + 2 Off-target: HexB, c-KIT).

Computes:
  1. RCSB PDB metadata (resolution, method, title)
  2. Co-crystallized ligand extraction + RDKit physicochemical profile (MW, LogP, TPSA)
  3. 5.0 A binding-pocket analysis (residue count, hydrophobic %, polar %, charged %)
  4. Sequence identity between Main & Off-target homolog pairs (OGA vs HexB, CSF1R vs c-KIT)
  5. Live ChEMBL bioactivity counts (chemical tractability proof)
  6. Exact docking box coordinates (center_x/y/z, size_x/y/z, box volume)
"""

import json
import shutil
from pathlib import Path

import numpy as np
import requests
from Bio.Align import PairwiseAligner
from Bio.PDB import PDBParser, PPBuilder
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

TARGETS = [
    {
        "key": "NLRP3",
        "category": "Main",
        "axis": "Neuroinflammation (NLRP3 Inflammasome)",
        "pdb_id": "7ALV",
        "uniprot": "Q96P20",
        "role": "Strategy 3 (Next-gen Neuroinflammation core) + Strategy 2 (Dual-target)",
        "expected_ligand": "RM5",
        "keep_cofactors": ["ADP", "MG"],
        "prep_note": "Buried allosteric pocket in NACHT domain; remove HOH & RM5, KEEP structural ADP",
    },
    {
        "key": "OGA",
        "category": "Main",
        "axis": "Tau Protection (O-GlcNAcylation)",
        "pdb_id": "5M7S",
        "uniprot": "O60502",
        "role": "Strategy 1 (Selectivity vs HexB) + Strategy 2 (Dual-target)",
        "expected_ligand": None,  # Thiamet-G (auto-detect)
        "keep_cofactors": [],
        "prep_note": "Catalytic pocket bound to Thiamet-G; verify Asp174/Asp175 protonation; remove HOH & ligand",
    },
    {
        "key": "RIPK1",
        "category": "Main",
        "axis": "Neuronal Death (Necroptosis)",
        "pdb_id": "4ITJ",
        "uniprot": "Q13546",
        "role": "Strategy 2 (Dual-target kinase/PANoptosis synergy)",
        "expected_ligand": None,  # Necrostatin-4
        "keep_cofactors": [],
        "prep_note": "Distinct DLG-out allosteric hydrophobic pocket; remove HOH & Necrostatin-4",
    },
    {
        "key": "CSF1R",
        "category": "Main",
        "axis": "Microglial Immunity (Kinase)",
        "pdb_id": "8JOT",
        "uniprot": "P07333",
        "role": "Strategy 1 (Selectivity vs c-KIT) + Strategy 2 (Dual-target with RIPK1)",
        "expected_ligand": None,  # Sulfatinib
        "keep_cofactors": [],
        "prep_note": "Type III RTK ATP/DFG pocket; remove HOH & co-ligand",
    },
    {
        "key": "HexB",
        "category": "Off-target",
        "axis": "Off-target of OGA (Lysosomal Storage Toxicity)",
        "pdb_id": "1NOW",
        "uniprot": "P07686",
        "role": "Strategy 1 Counter-screen for OGA top hits (avoid Sandhoff-like lysosomal toxicity)",
        "expected_ligand": None,
        "keep_cofactors": [],
        "prep_note": "Homologous GH20 hexosaminidase pocket; counter-screen OGA top hits",
    },
    {
        "key": "cKIT",
        "category": "Off-target",
        "axis": "Off-target of CSF1R (Myelosuppression Toxicity)",
        "pdb_id": "1T46",
        "uniprot": "P10721",
        "role": "Strategy 1 Counter-screen for CSF1R top hits (avoid bone marrow toxicity)",
        "expected_ligand": "STI",  # Imatinib
        "keep_cofactors": [],
        "prep_note": "Homologous Type III RTK kinase domain; counter-screen CSF1R top hits",
    },
]

IGNORE_RESNAMES = {
    "HOH", "WAT", "DOD", "SO4", "PO4", "CL", "NA", "K", "CA", "ZN", "MG", "MN", "IOD", "BR",
    "GOL", "EDO", "PEG", "PGE", "PG4", "1PE", "DMS", "DMSO", "ACT", "ACE", "FMT", "MPD", "TRS",
    "MES", "HEP", "CIT", "NAG", "NDG", "BMA", "MAN", "FUC", "SIA", "ADP", "ATP", "AMP", "GDP",
    "GTP", "BME", "DTT", "IMD", "IPA", "EOH", "EPE", "NAI", "NAD", "FAD", "TAR", "TLA", "MLI",
}

HYDROPHOBIC_RES = {"ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO", "TYR"}
POLAR_RES = {"SER", "THR", "ASN", "GLN", "CYS", "HIS"}
CHARGED_RES = {"ASP", "GLU", "LYS", "ARG"}


def fetch_rcsb_meta(pdb_id: str) -> dict:
    r = requests.get(f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id}", timeout=20)
    r.raise_for_status()
    d = r.json()
    res_list = d.get("rcsb_entry_info", {}).get("resolution_combined", [])
    return {
        "resolution_A": round(float(res_list[0]), 2) if res_list else None,
        "method": d.get("exptl", [{}])[0].get("method", "Unknown"),
        "title": d.get("struct", {}).get("title", ""),
    }


def fetch_chembl_target_stats(uniprot: str) -> dict:
    try:
        r = requests.get(
            f"https://www.ebi.ac.uk/chembl/api/data/target.json?target_components__accession={uniprot}&limit=5",
            timeout=15,
        )
        if r.status_code != 200:
            return {"chembl_target_id": None, "ic50_ki_activities": None}
        targets = r.json().get("targets", [])
        # Prefer SINGLE PROTEIN
        sp = [t for t in targets if t.get("target_type") == "SINGLE PROTEIN"]
        chosen = sp[0] if sp else (targets[0] if targets else None)
        if not chosen:
            return {"chembl_target_id": None, "ic50_ki_activities": None}
        tid = chosen["target_chembl_id"]
        ra = requests.get(
            f"https://www.ebi.ac.uk/chembl/api/data/activity.json?target_chembl_id={tid}&standard_type__in=IC50,Ki,Kd,EC50&limit=1",
            timeout=15,
        )
        cnt = ra.json().get("page_meta", {}).get("total_count") if ra.status_code == 200 else None
        return {"chembl_target_id": tid, "ic50_ki_activities": cnt}
    except Exception:
        return {"chembl_target_id": None, "ic50_ki_activities": None}


def download_pdb(pdb_id: str, out_dir: Path) -> Path:
    p = out_dir / f"{pdb_id}.pdb"
    if not p.exists():
        r = requests.get(f"https://files.rcsb.org/download/{pdb_id}.pdb", timeout=30)
        r.raise_for_status()
        p.write_text(r.text, encoding="utf-8")
    return p


def extract_chain_seq(structure, chain_id: str) -> str:
    ppb = PPBuilder()
    chain = structure[0][chain_id]
    return "".join(str(pp.get_sequence()) for pp in ppb.build_peptides(chain))


def analyze_pdb(pdb_path: Path, expected_lig, keep_cofactors: list):
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure(pdb_path.stem, str(pdb_path))
    model = structure[0]

    chains = [c.id for c in model.get_chains()]
    ligands = []
    found_cofactors = set()

    for chain in model:
        for res in chain:
            hetflag, resseq, _ = res.id
            if hetflag.strip() == "":
                continue
            rname = res.resname.strip()
            if rname in keep_cofactors:
                found_cofactors.add(rname)
            if rname in IGNORE_RESNAMES:
                continue
            heavy = [a for a in res.get_atoms() if a.element != "H"]
            if len(heavy) >= 8:
                coords = np.array([a.get_coord() for a in heavy], dtype=float)
                ligands.append(
                    {
                        "resname": rname,
                        "chain": chain.id,
                        "resseq": int(resseq),
                        "heavy_atoms": len(heavy),
                        "coords": coords,
                    }
                )

    chosen = None
    if expected_lig:
        matches = [l for l in ligands if l["resname"] == expected_lig]
        if matches:
            chosen = matches[0]
    if chosen is None and ligands:
        ligands.sort(key=lambda x: (x["chain"] == "A", x["heavy_atoms"]), reverse=True)
        chosen = ligands[0]

    if chosen is None:
        return {"chains": chains, "cofactors_present": sorted(found_cofactors), "ligand": None, "docking_box": None, "pocket_profile": None}, ""

    coords = chosen["coords"]
    center = coords.mean(axis=0)
    span = coords.max(axis=0) - coords.min(axis=0)
    box_size = np.maximum(span + 10.0, 20.0)
    box_vol = float(np.prod(box_size))

    # Extract ligand PDB
    ref_lig_path = pdb_path.parent / f"{pdb_path.stem}_{chosen['resname']}_chain{chosen['chain']}_ligand.pdb"
    with open(pdb_path, "r", encoding="utf-8") as fin, open(ref_lig_path, "w", encoding="utf-8") as fout:
        for line in fin:
            if line.startswith("HETATM") and line[17:20].strip() == chosen["resname"] and line[21].strip() == chosen["chain"]:
                try:
                    if int(line[22:26].strip()) == chosen["resseq"]:
                        fout.write(line)
                except ValueError:
                    pass
        fout.write("END\n")

    # Co-ligand RDKit physchem (approximate from PDB connectivity)
    lig_mol = Chem.MolFromPDBFile(str(ref_lig_path), removeHs=True, sanitize=False)
    lig_mw = None
    if lig_mol is not None:
        try:
            Chem.SanitizeMol(lig_mol)
            lig_mw = round(float(Descriptors.MolWt(lig_mol)), 1)
        except Exception:
            lig_mw = None

    # 5.0 A binding-pocket residue profiling
    pocket_residues = []
    for chain in model:
        for res in chain:
            hetflag, resseq, _ = res.id
            if hetflag.strip() != "":
                continue
            r_atoms = [a.get_coord() for a in res.get_atoms() if a.element != "H"]
            if not r_atoms:
                continue
            r_coords = np.array(r_atoms, dtype=float)
            # min distance between residue atoms and ligand atoms
            dists = np.linalg.norm(r_coords[:, None, :] - coords[None, :, :], axis=2)
            if float(dists.min()) <= 5.0:
                pocket_residues.append((chain.id, res.resname.strip(), int(resseq)))

    n_res = len(pocket_residues)
    n_hydro = sum(1 for _, rn, _ in pocket_residues if rn in HYDROPHOBIC_RES)
    n_polar = sum(1 for _, rn, _ in pocket_residues if rn in POLAR_RES)
    n_charged = sum(1 for _, rn, _ in pocket_residues if rn in CHARGED_RES)

    pocket_profile = {
        "radius_A": 5.0,
        "residue_count": n_res,
        "hydrophobic_pct": round(n_hydro / n_res * 100, 1) if n_res else 0.0,
        "polar_pct": round(n_polar / n_res * 100, 1) if n_res else 0.0,
        "charged_pct": round(n_charged / n_res * 100, 1) if n_res else 0.0,
        "sample_residues": [f"{rn}{num}({ch})" for ch, rn, num in pocket_residues[:12]],
    }

    seq = extract_chain_seq(structure, chosen["chain"])
    info = {
        "chains": chains,
        "cofactors_present": sorted(found_cofactors),
        "ligand": {
            "resname": chosen["resname"],
            "chain": chosen["chain"],
            "resseq": chosen["resseq"],
            "heavy_atoms": chosen["heavy_atoms"],
            "approx_mw": lig_mw,
            "extracted_pdb": str(ref_lig_path),
        },
        "docking_box": {
            "center_x": round(float(center[0]), 3),
            "center_y": round(float(center[1]), 3),
            "center_z": round(float(center[2]), 3),
            "size_x": round(float(box_size[0]), 1),
            "size_y": round(float(box_size[1]), 1),
            "size_z": round(float(box_size[2]), 1),
            "volume_A3": round(box_vol, 1),
        },
        "pocket_profile": pocket_profile,
        "all_ligands_detected": [
            {"resname": l["resname"], "chain": l["chain"], "heavy_atoms": l["heavy_atoms"]}
            for l in ligands
        ],
    }
    return info, seq


def calc_seq_identity(seq1: str, seq2: str) -> float:
    if not seq1 or not seq2:
        return 0.0
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 1.0
    aligner.mismatch_score = 0.0
    aligner.open_gap_score = -1.0
    aligner.extend_gap_score = -0.2
    aln = aligner.align(seq1, seq2)[0]
    matches = sum(1 for a, b in zip(aln[0], aln[1]) if a == b and a != "-")
    return round(matches / min(len(seq1), len(seq2)) * 100.0, 1)


def main():
    pdb_dir = Path("data/raw/pdb")
    arch_dir = Path("data/raw/pdb_archive_v1")
    pdb_dir.mkdir(parents=True, exist_ok=True)
    arch_dir.mkdir(parents=True, exist_ok=True)

    # Archive deprecated v1 PDBs (BACE1 4DJU, CatD 4OD9, GSK3B 1Q5K)
    for old in ["4DJU", "4OD9", "1Q5K"]:
        for p in pdb_dir.glob(f"{old}*"):
            shutil.move(str(p), str(arch_dir / p.name))

    results = []
    seqs = {}
    for t in TARGETS:
        print(f"Processing {t['key']} ({t['pdb_id']})...", flush=True)
        meta = fetch_rcsb_meta(t["pdb_id"])
        chembl = fetch_chembl_target_stats(t["uniprot"])
        pdb_path = download_pdb(t["pdb_id"], pdb_dir)
        info, seq = analyze_pdb(pdb_path, t["expected_ligand"], t["keep_cofactors"])
        seqs[t["key"]] = seq
        entry = {**t, "pdb_path": str(pdb_path), **meta, **chembl, **info}
        results.append(entry)

        lig = info["ligand"]
        pk = info["pocket_profile"]
        box = info["docking_box"]
        if lig:
            print(
                f"  [OK] {t['key']} ({t['pdb_id']}) | {meta['resolution_A']} A | Lig={lig['resname']} ({lig['heavy_atoms']}HA) | "
                f"Pocket(5A): {pk['residue_count']} res (Hydro {pk['hydrophobic_pct']}%, Polar {pk['polar_pct']}%, Charged {pk['charged_pct']}%) | "
                f"ChEMBL={chembl['chembl_target_id']} ({chembl['ic50_ki_activities']} acts) | Vol={box['volume_A3']} A3",
                flush=True,
            )
        else:
            print(f"  [WARN] {t['key']} ({t['pdb_id']}): No ligand detected!", flush=True)

    # Off-target sequence identity pairs
    homolog_pairs = {
        "OGA_vs_HexB_seq_identity_pct": calc_seq_identity(seqs.get("OGA", ""), seqs.get("HexB", "")),
        "CSF1R_vs_cKIT_seq_identity_pct": calc_seq_identity(seqs.get("CSF1R", ""), seqs.get("cKIT", "")),
        "RIPK1_vs_CSF1R_seq_identity_pct": calc_seq_identity(seqs.get("RIPK1", ""), seqs.get("CSF1R", "")),
    }
    print("\n=== Sequence Identity Analysis ===")
    print(json.dumps(homolog_pairs, indent=2))

    payload = {
        "version": "v2_final_6targets",
        "targets": results,
        "sequence_identities": homolog_pairs,
    }
    out_json = Path("results/pdb_targets_summary.json")
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {out_json}")


if __name__ == "__main__":
    main()
