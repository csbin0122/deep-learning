"""
Stage 0: Fetch and verify 4 Alzheimer's target PDB structures from RCSB PDB.
Extracts resolution, co-crystallized ligand, cofactors (e.g., ADP in NLRP3),
and docking grid box coordinates (center_x/y/z, size_x/y/z).
"""

import json
from pathlib import Path

import numpy as np
import requests
from Bio.PDB import PDBParser

TARGETS = [
    {
        "key": "BACE1",
        "pdb_id": "4DJU",
        "role": "Primary Target (Amyloid-beta protease)",
        "expected_ligand": None,  # auto-detect largest drug-like HETATM
        "keep_cofactors": [],
        "prep_note": "Catalytic Asp32/Asp228 protonation state critical; remove HOH & ligand",
    },
    {
        "key": "CathepsinD",
        "pdb_id": "4OD9",
        "role": "Off-target Selectivity Counter-screen (Aspartyl protease homolog)",
        "expected_ligand": None,
        "keep_cofactors": [],
        "prep_note": "Counter-screen BACE1 top hits to avoid retinal/off-target toxicity",
    },
    {
        "key": "GSK3B",
        "pdb_id": "1Q5K",
        "role": "Dual-Target (Tau hyperphosphorylation kinase, MTDL with BACE1)",
        "expected_ligand": "TMU",  # AR-A014418
        "keep_cofactors": [],
        "prep_note": "ATP-binding hinge pocket (Val135); remove HOH & co-ligand",
    },
    {
        "key": "NLRP3",
        "pdb_id": "7ALV",
        "role": "Neuroinflammation Target (NACHT domain inflammasome)",
        "expected_ligand": "N04",  # NP3-146 / MCC950 analog (auto-detect if different)
        "keep_cofactors": ["ADP", "MG"],
        "prep_note": "Buried allosteric pocket; remove inhibitor & HOH, KEEP adjacent ADP/Mg2+",
    },
]

IGNORE_RESNAMES = {
    "HOH", "WAT", "DOD", "SO4", "PO4", "CL", "NA", "K", "CA", "ZN", "MG", "MN",
    "GOL", "EDO", "PEG", "PGE", "DMS", "DMSO", "ACT", "ACE", "FMT", "MPD", "TRS",
    "MES", "HEP", "CIT", "NAG", "BMA", "MAN", "FUC", "ADP", "ATP", "AMP", "GDP", "GTP",
    "BME", "DTT", "IMD", "IPA", "EOH", "MES", "EPE", "NAI", "NAD", "FAD",
}


def fetch_rcsb_meta(pdb_id: str) -> dict:
    url = f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id}"
    r = requests.get(url, timeout=20)
    r.raise_for_status()
    d = r.json()
    res_list = d.get("rcsb_entry_info", {}).get("resolution_combined", [])
    resolution = round(float(res_list[0]), 2) if res_list else None
    method = d.get("exptl", [{}])[0].get("method", "Unknown")
    title = d.get("struct", {}).get("title", "")
    return {"resolution_A": resolution, "method": method, "title": title}


def download_pdb(pdb_id: str, out_dir: Path) -> Path:
    out_path = out_dir / f"{pdb_id}.pdb"
    if not out_path.exists():
        url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        out_path.write_text(r.text, encoding="utf-8")
    return out_path


def analyze_pdb(pdb_path: Path, expected_lig: str, keep_cofactors: list):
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
            if rname == "HOH" or rname in IGNORE_RESNAMES:
                continue
            heavy_atoms = [a for a in res.get_atoms() if a.element != "H"]
            if len(heavy_atoms) >= 8:
                coords = np.array([a.get_coord() for a in heavy_atoms], dtype=float)
                ligands.append(
                    {
                        "resname": rname,
                        "chain": chain.id,
                        "resseq": int(resseq),
                        "heavy_atoms": len(heavy_atoms),
                        "coords": coords,
                    }
                )

    chosen = None
    if expected_lig:
        matches = [l for l in ligands if l["resname"] == expected_lig]
        if matches:
            chosen = matches[0]
    if chosen is None and ligands:
        # Prefer chain A largest small-molecule ligand
        ligands.sort(key=lambda x: (x["chain"] == "A", x["heavy_atoms"]), reverse=True)
        chosen = ligands[0]

    if chosen is None:
        return {
            "chains": chains,
            "cofactors_present": sorted(found_cofactors),
            "ligand": None,
            "docking_box": None,
            "all_ligands_detected": [],
        }

    coords = chosen["coords"]
    center = coords.mean(axis=0)
    span = coords.max(axis=0) - coords.min(axis=0)
    box_size = np.maximum(span + 10.0, 20.0)  # +10A padding, minimum 20A cube

    # Export extracted reference ligand PDB for redocking & GNINA --autobox_ligand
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

    return {
        "chains": chains,
        "cofactors_present": sorted(found_cofactors),
        "ligand": {
            "resname": chosen["resname"],
            "chain": chosen["chain"],
            "resseq": chosen["resseq"],
            "heavy_atoms": chosen["heavy_atoms"],
            "extracted_pdb": str(ref_lig_path),
        },
        "docking_box": {
            "center_x": round(float(center[0]), 3),
            "center_y": round(float(center[1]), 3),
            "center_z": round(float(center[2]), 3),
            "size_x": round(float(box_size[0]), 1),
            "size_y": round(float(box_size[1]), 1),
            "size_z": round(float(box_size[2]), 1),
        },
        "all_ligands_detected": [
            {"resname": l["resname"], "chain": l["chain"], "heavy_atoms": l["heavy_atoms"]}
            for l in ligands
        ],
    }


def main():
    pdb_dir = Path("data/raw/pdb")
    pdb_dir.mkdir(parents=True, exist_ok=True)
    Path("results").mkdir(parents=True, exist_ok=True)

    results = []
    for t in TARGETS:
        print(f"Fetching {t['key']} ({t['pdb_id']})...")
        meta = fetch_rcsb_meta(t["pdb_id"])
        pdb_path = download_pdb(t["pdb_id"], pdb_dir)
        struct_info = analyze_pdb(pdb_path, t["expected_ligand"], t["keep_cofactors"])
        entry = {
            **t,
            "pdb_path": str(pdb_path),
            **meta,
            **struct_info,
        }
        results.append(entry)
        lig = struct_info["ligand"]
        box = struct_info["docking_box"]
        if lig and box:
            print(
                f"  [OK] {t['key']} ({t['pdb_id']}) | Res: {meta['resolution_A']} A | "
                f"Ligand: {lig['resname']} (chain {lig['chain']}, {lig['heavy_atoms']} heavy atoms) | "
                f"Cofactors: {struct_info['cofactors_present']} | "
                f"Center: ({box['center_x']}, {box['center_y']}, {box['center_z']}) Size: ({box['size_x']}, {box['size_y']}, {box['size_z']})"
            )
        else:
            print(f"  [WARN] {t['key']} ({t['pdb_id']}): No ligand auto-detected!")

    out_json = Path("results/pdb_targets_summary.json")
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved PDB target summary to {out_json}")


if __name__ == "__main__":
    main()
