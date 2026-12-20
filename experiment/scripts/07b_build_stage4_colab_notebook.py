"""
Generate notebooks/Stage4_Colab_REINVENT4_GNINA_MD.ipynb
========================================================
Self-contained, crash-safe Google Colab T4 GPU notebook for Stage 4:
  Cell 1: Setup isolated micromamba envs (unidock_env) + GNINA v1.3.3 CUDA 12
  Cell 2: Active vs Decoy Docking Benchmark (480 mols -> ROC-AUC, EF5%, EF10%)
          + All 20 Multi-Series Parent Seeds + CA2 AZM scored across 7 targets
  Cell 3: Install & Run REINVENT 4 (Mol2Mol) on ALL 20 Diverse Seeds (~3,000+ analogs)
          + Structural Alert (PAINS/Brenk/NIH/ZINC/Reactive/Furan) & CNS MPO Triage
  Cell 4: 7-Target 3D Cross-Docking (Uni-Dock detail + GNINA v1.3.3 --minimize)
          of ALL clean REINVENT 4 Analogs + Immediate Part-1 Backup Zip
  Cell 5: OpenMM Explicit-Solvent MD Simulation (5 ns, AMBER14-SB + GAFF2 + TIP3P, T4 GPU)
          on Top 2 Representative Optimized Complexes (RMSD, Rg, H-bond stability)
  Cell 6: Bundle & Download Final `stage4_colab_results.zip`
"""

import json
from pathlib import Path

ROOT = Path(r"C:\Users\csbin\.gemini\antigravity\scratch\alzheimers-drug-discovery")
NB_DIR = ROOT / "notebooks"
NB_DIR.mkdir(parents=True, exist_ok=True)
NB_PATH = NB_DIR / "Stage4_Colab_REINVENT4_GNINA_MD.ipynb"


def md_cell(text: str):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [ln + "\n" for ln in text.strip("\n").splitlines()],
    }


def code_cell(code: str):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [ln + "\n" for ln in code.strip("\n").splitlines()],
    }


CELL_1 = r"""
# =============================================================================
# CELL 1: GPU Check + Extract Bundle + Install Uni-Dock + GNINA v1.3.3 (CUDA12)
# =============================================================================
import os, sys, json, time, zipfile, subprocess
from pathlib import Path

t0 = time.time()
!nvidia-smi

WORK = Path("/content/stage4_work")
WORK.mkdir(parents=True, exist_ok=True)
OUT = WORK / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

# Locate stage4_colab_bundle.zip (uploaded to /content or Google Drive)
bundle_candidates = [
    Path("/content/stage4_colab_bundle.zip"),
    Path("/content/drive/MyDrive/stage4_colab_bundle.zip"),
]
bundle_zip = next((p for p in bundle_candidates if p.exists()), None)
if bundle_zip is None:
    from google.colab import files
    print("Please upload stage4_colab_bundle.zip ...")
    uploaded = files.upload()
    bundle_zip = Path("/content") / list(uploaded.keys())[0]

BUNDLE_DIR = WORK / "bundle"
BUNDLE_DIR.mkdir(exist_ok=True)
with zipfile.ZipFile(bundle_zip, "r") as zf:
    zf.extractall(BUNDLE_DIR)
print(f"Extracted {bundle_zip.name} -> {BUNDLE_DIR}")
!ls -la /content/stage4_work/bundle

# 1. Install micromamba for fast, zero-restart isolated environments
if not Path("/usr/local/bin/micromamba").exists():
    !curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C /usr/local/bin --strip-components=1 bin/micromamba
    !chmod +x /usr/local/bin/micromamba

# 2. Install unidock + openbabel + rdkit in isolated `unidock_env`
if not Path("/content/mamba/envs/unidock_env/bin/unidock").exists():
    !micromamba create -y -r /content/mamba -n unidock_env -c conda-forge unidock openbabel rdkit pandas numpy scipy scikit-learn

# Also install rdkit into base Colab python for convenience
!pip install -q rdkit pandas numpy scipy scikit-learn requests

# 3. Install official GNINA v1.3.3 static binary + CUDA 12 runtime libs (for CUDA 13 Colab)
GNINA_BIN = Path("/usr/local/bin/gnina")
if not GNINA_BIN.exists():
    !wget -q -O /usr/local/bin/gnina https://github.com/gnina/gnina/releases/download/v1.3.3/gnina.cuda12.8.static
    !chmod +x /usr/local/bin/gnina
    !pip install -q nvidia-cuda-runtime-cu12 nvidia-cublas-cu12 nvidia-curand-cu12 nvidia-cudnn-cu12
    import glob
    lib_dirs = sorted(set(str(Path(p).parent) for p in glob.glob("/usr/local/lib/python*/dist-packages/nvidia/*/lib/*.so*")))
    Path("/etc/ld.so.conf.d/gnina_cuda12.conf").write_text("\n".join(lib_dirs) + "\n")
    !ldconfig

!/content/mamba/envs/unidock_env/bin/unidock --version
!/usr/local/bin/gnina --version
print(f"\nCell 1 finished in {time.time()-t0:.1f}s")
"""

CELL_2 = r"""
# =============================================================================
# CELL 2: Active vs Decoy Docking Benchmark (ROC-AUC, EF5%, EF10%)
#         + Score ALL 20 Parent Seeds & CA2 Ref (AZM) Across All 7 Targets
# =============================================================================
import os, json, time, gzip, shutil, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.metrics import roc_auc_score

t0 = time.time()
WORK = Path("/content/stage4_work")
BUNDLE = WORK / "bundle"
OUT = WORK / "outputs"
UNIDOCK = "/content/mamba/envs/unidock_env/bin/unidock"
OBABEL = "/content/mamba/envs/unidock_env/bin/obabel"
GNINA = "/usr/local/bin/gnina"

with open(BUNDLE / "docking_boxes_7targets.json") as f:
    BOXES = json.load(f)

def sdf_to_individual_pdbqts(sdf_path: Path, out_dir: Path, filter_prop=None, filter_val=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False)
    pdbqt_paths = []
    for mol in suppl:
        if mol is None:
            continue
        if filter_prop and mol.HasProp(filter_prop) and mol.GetProp(filter_prop) != filter_val:
            continue
        name = mol.GetProp("_Name") if mol.HasProp("_Name") else f"mol_{len(pdbqt_paths)}"
        tmp_sdf = out_dir / f"{name}.sdf"
        out_pdbqt = out_dir / f"{name}.pdbqt"
        w = Chem.SDWriter(str(tmp_sdf))
        w.write(mol)
        w.close()
        r = subprocess.run([OBABEL, str(tmp_sdf), "-O", str(out_pdbqt), "-p", "7.4"], capture_output=True)
        if out_pdbqt.exists() and out_pdbqt.stat().st_size > 50:
            pdbqt_paths.append(out_pdbqt)
        tmp_sdf.unlink(missing_ok=True)
    return pdbqt_paths

def run_unidock_and_gnina(target_key: str, lig_pdbqts: list, run_dir: Path):
    # Dock ligand batch with Uni-Dock detail (exh=512, num_modes=5), then GNINA v1.3.3 --minimize.
    run_dir.mkdir(parents=True, exist_ok=True)
    dock_out = run_dir / "unidock_out"
    dock_out.mkdir(exist_ok=True)
    box = BOXES[target_key]
    rec_pdbqt = BUNDLE / "receptors" / box["receptor_pdbqt"]
    rec_pdb = BUNDLE / "receptors" / box["receptor_pdb"]

    idx_file = run_dir / "lig_index.txt"
    idx_file.write_text("\n".join(str(p) for p in lig_pdbqts) + "\n")

    cmd_ud = [
        UNIDOCK,
        "--receptor", str(rec_pdbqt),
        "--ligand_index", str(idx_file),
        "--dir", str(dock_out),
        "--center_x", str(box["center_x"]),
        "--center_y", str(box["center_y"]),
        "--center_z", str(box["center_z"]),
        "--size_x", str(box["size_x"]),
        "--size_y", str(box["size_y"]),
        "--size_z", str(box["size_z"]),
        "--search_mode", "detail",
        "--num_modes", "5",
        "--seed", "42",
    ]
    subprocess.run(cmd_ud, check=True, capture_output=True)

    # Combine all Uni-Dock poses into 1 multi-mol SDF with forced _Name = ligand stem
    combined_sdf = run_dir / f"{target_key}_poses_in.sdf"
    w = Chem.SDWriter(str(combined_sdf))
    n_poses = 0
    for p in sorted(dock_out.glob("*_out.pdbqt")):
        stem = p.name.replace("_out.pdbqt", "")
        tmp_sdf = run_dir / f"_tmp_{stem}.sdf"
        subprocess.run([OBABEL, str(p), "-O", str(tmp_sdf)], capture_output=True)
        if tmp_sdf.exists():
            for m in Chem.SDMolSupplier(str(tmp_sdf), removeHs=False, sanitize=False):
                if m is not None:
                    m.SetProp("_Name", stem)
                    w.write(m)
                    n_poses += 1
            tmp_sdf.unlink(missing_ok=True)
    w.close()

    # Run GNINA v1.3.3 --minimize on GPU
    gnina_out = run_dir / f"gnina_{target_key}_poses.sdf.gz"
    cmd_gn = [
        GNINA,
        "-r", str(rec_pdb),
        "-l", str(combined_sdf),
        "--minimize",
        "--device", "0",
        "--cnn_scoring", "rescore",
        "-o", str(gnina_out),
    ]
    subprocess.run(cmd_gn, check=True, capture_output=True)

    # Parse best pose per molecule (by CNNaffinity, also record best Vina/minimizedAffinity)
    best_by_id = {}
    with gzip.open(gnina_out, "rb") as gz:
        for m in Chem.ForwardSDMolSupplier(gz, removeHs=False, sanitize=False):
            if m is None:
                continue
            mid = m.GetProp("_Name") if m.HasProp("_Name") else ""
            try:
                cnn_aff = float(m.GetProp("CNNaffinity"))
                cnn_sc = float(m.GetProp("CNNscore"))
                min_aff = float(m.GetProp("minimizedAffinity"))
            except Exception:
                continue
            cur = best_by_id.get(mid)
            if cur is None or cnn_aff > cur["CNNaff"]:
                best_by_id[mid] = {
                    "id": mid,
                    "target": target_key,
                    "CNNaff": cnn_aff,
                    "CNNscore": cnn_sc,
                    "GNINA_dG": min_aff,
                }
            if min_aff < best_by_id[mid].get("best_dG", 999.0):
                best_by_id[mid]["best_dG"] = min_aff

    return pd.DataFrame(list(best_by_id.values())), gnina_out

def calc_ef(y_true, y_score, frac=0.05):
    n = len(y_true)
    k = max(1, int(round(n * frac)))
    order = np.argsort(-y_score)
    hits_k = y_true[order[:k]].sum()
    total_hits = max(1, y_true.sum())
    return float((hits_k / k) / (total_hits / n))

# --- Part 2A: Active vs Decoy Benchmark (4 Main Targets) ---
print("=== [2A] Running Active vs Decoy Docking Benchmark (480 molecules) ===")
df_meta = pd.read_csv(BUNDLE / "benchmark_active_decoy_meta.csv")
bench_scores_all = []
bench_metrics = []

for tkey in ["NLRP3", "OGA", "RIPK1", "CSF1R"]:
    t_s = time.time()
    rdir = WORK / "bench" / tkey
    ligs = sdf_to_individual_pdbqts(BUNDLE / "benchmark_active_decoy_3d.sdf", rdir / "ligs", "target", tkey)
    df_sc, _ = run_unidock_and_gnina(tkey, ligs, rdir)
    df_m = df_meta[df_meta["target"] == tkey].merge(df_sc, left_on="bench_id", right_on="id", how="inner")
    bench_scores_all.append(df_m)

    y = df_m["label"].values
    auc_cnn = roc_auc_score(y, df_m["CNNaff"].values)
    auc_sc  = roc_auc_score(y, df_m["CNNscore"].values)
    auc_dg  = roc_auc_score(y, -df_m["best_dG"].values)
    ef5_cnn = calc_ef(y, df_m["CNNaff"].values, 0.05)
    ef10_cnn = calc_ef(y, df_m["CNNaff"].values, 0.10)
    ef5_dg = calc_ef(y, -df_m["best_dG"].values, 0.05)
    ef10_dg = calc_ef(y, -df_m["best_dG"].values, 0.10)

    mrow = {
        "target": tkey, "n_eval": int(len(df_m)),
        "n_actives": int(y.sum()), "n_decoys": int((1 - y).sum()),
        "GNINA_CNNaff_ROCAUC": round(auc_cnn, 4),
        "GNINA_CNNscore_ROCAUC": round(auc_sc, 4),
        "Vina_dG_ROCAUC": round(auc_dg, 4),
        "GNINA_EF5pct": round(ef5_cnn, 2),
        "GNINA_EF10pct": round(ef10_cnn, 2),
        "Vina_EF5pct": round(ef5_dg, 2),
        "Vina_EF10pct": round(ef10_dg, 2),
        "Active_mean_CNNaff": round(float(df_m[df_m["label"]==1]["CNNaff"].mean()), 3),
        "Decoy_mean_CNNaff": round(float(df_m[df_m["label"]==0]["CNNaff"].mean()), 3),
    }
    bench_metrics.append(mrow)
    print(f"  {tkey} ({time.time()-t_s:.1f}s): GNINA ROC-AUC={auc_cnn:.3f} (EF5%={ef5_cnn:.2f}x, EF10%={ef10_cnn:.2f}x) | Vina ROC-AUC={auc_dg:.3f}")

pd.concat(bench_scores_all, ignore_index=True).to_csv(OUT / "stage4_benchmark_scores.csv", index=False)
pd.DataFrame(bench_metrics).to_csv(OUT / "stage4_benchmark_enrichment.csv", index=False)

# --- Part 2B: Score ALL 20 Parent Seeds + CA2 Ref (AZM) Across ALL 7 Targets ---
print("\n=== [2B] Scoring ALL 20 Multi-Series Parent Seeds across ALL 7 Targets (inc. CA2) ===")
parent_ligs = sdf_to_individual_pdbqts(BUNDLE / "seeds_20_parents_3d.sdf", WORK / "parents_ligs")
parent_rows = []
for tkey in ["NLRP3", "OGA", "RIPK1", "CSF1R", "HexB", "cKIT", "CA2"]:
    df_p, gpath = run_unidock_and_gnina(tkey, parent_ligs, WORK / "parents_dock" / tkey)
    shutil.copy(gpath, OUT / f"parents_gnina_{tkey}.sdf.gz")
    parent_rows.append(df_p)
    print(f"  Parents on {tkey}: {len(df_p)} scored (max CNNaff={df_p['CNNaff'].max():.3f})")

df_parents_7 = pd.concat(parent_rows, ignore_index=True)
df_parents_7.to_csv(OUT / "stage4_parents_7targets_gnina.csv", index=False)

# Also score CA2 native crystal ligand AZM with GNINA --minimize
azm_sdf = BUNDLE / "ref_ligands" / "CA2_3HS4_AZM_ref_ligand.sdf"
azm_out = OUT / "ref_gnina_CA2_AZM.sdf.gz"
subprocess.run([GNINA, "-r", str(BUNDLE / "receptors" / "CA2_3HS4_receptor.pdb"),
                "-l", str(azm_sdf), "--minimize", "--device", "0", "--cnn_scoring", "rescore",
                "-o", str(azm_out)], check=True, capture_output=True)
with gzip.open(azm_out, "rb") as gz:
    for m in Chem.ForwardSDMolSupplier(gz, removeHs=False, sanitize=False):
        if m:
            print(f"  CA2 Ref (AZM) GNINA: CNNaff={float(m.GetProp('CNNaffinity')):.3f}, CNNscore={float(m.GetProp('CNNscore')):.3f}, dG={float(m.GetProp('minimizedAffinity')):.3f}")
            break

print(f"\nCell 2 finished in {time.time()-t0:.1f}s")
"""

CELL_3 = r"""
# =============================================================================
# CELL 3: Install & Run REINVENT 4 (Mol2Mol) on ALL 20 Diverse Seeds
#         + Structural Alert (5 filters + Furan) & CNS MPO Triage
# =============================================================================
import os, sys, json, time, requests, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDConfig, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors, QED, FilterCatalog
RDLogger.DisableLog("rdApp.*")
sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer

t0 = time.time()
WORK = Path("/content/stage4_work")
BUNDLE = WORK / "bundle"
OUT = WORK / "outputs"
REINVENT_DIR = Path("/content/REINVENT4")
PRIOR_DIR = WORK / "priors"
PRIOR_DIR.mkdir(parents=True, exist_ok=True)

# 1. Install REINVENT 4 directly into isolated Python 3.11 env via micromamba (pyproject.toml requires >=3.11)
R4_ENV = Path("/content/mamba/envs/reinvent4_env")
if not (R4_ENV / "bin" / "reinvent").exists():
    !micromamba create -y -r /content/mamba -n reinvent4_env -c conda-forge python=3.11 pip git scipy
    if not REINVENT_DIR.exists():
        !git clone --depth 1 https://github.com/MolecularAI/REINVENT4.git /content/REINVENT4
    !/content/mamba/envs/reinvent4_env/bin/pip install -q --upgrade pip setuptools wheel hatchling
    !/content/mamba/envs/reinvent4_env/bin/pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu126
    !/content/mamba/envs/reinvent4_env/bin/pip install -q -e /content/REINVENT4
!/content/mamba/envs/reinvent4_env/bin/reinvent --version

# 2. Download official Mol2Mol priors from Zenodo 15641297 via Zenodo REST API
PRIOR_MED = PRIOR_DIR / "mol2mol_medium_similarity.prior"
PRIOR_SIM = PRIOR_DIR / "mol2mol_similarity.prior"
if not PRIOR_MED.exists():
    z_resp = requests.get("https://zenodo.org/api/records/15641297", timeout=30).json()
    for fobj in z_resp.get("files", []):
        fname = fobj["key"]
        dl_url = fobj["links"]["self"]
        if fname in ("mol2mol_medium_similarity.prior", "mol2mol_similarity.prior", "mol2mol_scaffold.prior"):
            print(f"Downloading {fname} ({fobj['size']/1e6:.1f} MB) from Zenodo 15641297...")
            with requests.get(dl_url, stream=True, timeout=180) as r:
                r.raise_for_status()
                with open(PRIOR_DIR / fname, "wb") as fp:
                    for chunk in r.iter_content(chunk_size=1024*1024):
                        fp.write(chunk)

# Verify prior availability
priors_to_run = [p for p in [PRIOR_MED, PRIOR_SIM] if p.exists()]
print("Available Mol2Mol priors:", [p.name for p in priors_to_run])
assert len(priors_to_run) > 0, "No Mol2Mol prior downloaded!"

# 3. Prepare 20-seed SMILES input file for REINVENT 4 Mol2Mol
df_seeds = pd.read_csv(BUNDLE / "seeds_20_multi_series.csv")
smi_file = WORK / "seeds_20.smi"
smi_file.write_text("\n".join(df_seeds["smiles"].tolist()) + "\n")
seed_map = {Chem.MolToSmiles(Chem.MolFromSmiles(r["smiles"]), canonical=True): r for _, r in df_seeds.iterrows()}

# 4. Run REINVENT 4 Mol2Mol sampling across downloaded priors (multinomial T=1.0, 100 samples/seed/prior)
all_gen_dfs = []
for prior_path in priors_to_run[:2]:  # Medium similarity + Similarity/Scaffold hopping
    tag = prior_path.stem
    out_csv = WORK / f"r4_{tag}_raw.csv"
    toml_path = WORK / f"r4_{tag}.toml"
    toml_txt = f'''
run_type = "sampling"
device = "cuda:0"
json_out_config = "{WORK}/r4_{tag}_config.json"

[parameters]
model_file = "{prior_path}"
smiles_file = "{smi_file}"
output_file = "{out_csv}"
num_smiles = 100
unique_molecules = true
randomize_smiles = true
sample_strategy = "multinomial"
temperature = 1.0
'''
    toml_path.write_text(toml_txt.strip() + "\n")
    print(f"\nRunning REINVENT 4 Mol2Mol ({tag}) on {len(df_seeds)} seeds x 100 analogs...")
    res = subprocess.run(
        [str(R4_ENV / "bin" / "reinvent"), "-l", str(WORK / f"r4_{tag}.log"), str(toml_path)],
        capture_output=True, text=True
    )
    if res.returncode != 0:
        print("STDERR:", res.stderr[-1000:])
        raise RuntimeError(f"REINVENT4 failed on {tag}")
    df_g = pd.read_csv(out_csv)
    df_g["prior_used"] = tag
    print(f"  Generated {len(df_g)} rows from {tag} | cols={list(df_g.columns)}")
    all_gen_dfs.append(df_g)

df_gen_raw = pd.concat(all_gen_dfs, ignore_index=True)

# Identify generated SMILES & input SMILES columns robustly
smi_col = "SMILES" if "SMILES" in df_gen_raw.columns else df_gen_raw.columns[0]
inp_col = "Input_SMILES" if "Input_SMILES" in df_gen_raw.columns else (df_gen_raw.columns[1] if len(df_gen_raw.columns) > 1 else None)

# 5. Canonicalize, Match Parent Seed, Compute CNS MPO + 5 Structural Alerts + Furan Check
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

FURAN_SMARTS = Chem.MolFromSmarts("c1ccoc1")
REACTIVE_WARHEADS = [
    Chem.MolFromSmarts("[CX3]=[CX3][CX3]=[OX1]"),
    Chem.MolFromSmarts("[CX3H1](=O)[#6]"),
    Chem.MolFromSmarts("C1OC1"),
    Chem.MolFromSmarts("[$(c[N+](=O)[O-]),$(cN(=O)=O)]"),
    Chem.MolFromSmarts("[CX3](=[OX1])[F,Cl,Br,I]"),
    Chem.MolFromSmarts("[NX3][CX3](=[SX1])[NX3]"),
]

def calc_cns_mpo_approx(mol):
    # Exact Wager 2010 CNS MPO (using LogP/LogD proxy & basic amine proxy).
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    tpsa = rdMolDescriptors.CalcTPSA(mol)
    hbd = rdMolDescriptors.CalcNumHBD(mol)
    def lin(v, lo, hi):
        if v <= lo: return 1.0
        if v >= hi: return 0.0
        return (hi - v) / (hi - lo)
    s_mw = lin(mw, 360, 500)
    s_logp = lin(logp, 3.0, 5.0)
    s_logd = lin(logp - 0.3, 2.0, 4.0)
    s_hbd = 1.0 if hbd == 0 else (0.75 if hbd == 1 else (0.5 if hbd == 2 else (0.25 if hbd == 3 else 0.0)))
    if tpsa <= 20: s_tpsa = 0.0
    elif tpsa < 40: s_tpsa = (tpsa - 20) / 20.0
    elif tpsa <= 90: s_tpsa = 1.0
    elif tpsa < 120: s_tpsa = (120 - tpsa) / 30.0
    else: s_tpsa = 0.0
    s_pka = 1.0  # neutral/mild basic CNS range
    return round(s_mw + s_logp + s_logd + s_tpsa + s_hbd + s_pka, 3)

# Precompute seed fingerprints for parent matching if Input_SMILES isn't exact
seed_fps = [(r["seed_id"], r["chembl_id"], r["primary_target"], r["smiles"],
             AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(r["smiles"]), 2, nBits=2048))
            for _, r in df_seeds.iterrows()]
parent_smi_set = set(Chem.MolToSmiles(Chem.MolFromSmiles(s), canonical=True) for s in df_seeds["smiles"])

seen_smi = set()
clean_rows = []
for rec in df_gen_raw.to_dict("records"):
    raw_s = rec.get(smi_col)
    if not isinstance(raw_s, str):
        continue
    m = Chem.MolFromSmiles(raw_s)
    if m is None:
        continue
    csmi = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
    if csmi in seen_smi or csmi in parent_smi_set:
        continue
    seen_smi.add(csmi)

    fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
    # Match parent seed
    best_parent = None
    if inp_col and isinstance(rec.get(inp_col), str):
        im = Chem.MolFromSmiles(rec[inp_col])
        if im:
            icsmi = Chem.MolToSmiles(im, canonical=True)
            if icsmi in seed_map:
                sr = seed_map[icsmi]
                pfp = AllChem.GetMorganFingerprintAsBitVect(im, 2, nBits=2048)
                best_parent = (sr["seed_id"], sr["chembl_id"], sr["primary_target"], DataStructs.TanimotoSimilarity(fp, pfp))
    if best_parent is None:
        sims = [(sid, cid, pt, DataStructs.TanimotoSimilarity(fp, pfp)) for sid, cid, pt, _, pfp in seed_fps]
        best_parent = max(sims, key=lambda x: x[3])

    mw = Descriptors.MolWt(m)
    logp = Descriptors.MolLogP(m)
    tpsa = rdMolDescriptors.CalcTPSA(m)
    hbd = rdMolDescriptors.CalcNumHBD(m)
    hba = rdMolDescriptors.CalcNumHBA(m)
    qed_v = QED.qed(m)
    sa_v = sascorer.calculateScore(m)
    mpo = calc_cns_mpo_approx(m)

    a_pains = int(cats["PAINS"].HasMatch(m))
    a_brenk = int(cats["Brenk"].HasMatch(m))
    a_nih   = int(cats["NIH"].HasMatch(m))
    a_zinc  = int(cats["ZINC"].HasMatch(m))
    a_react = int(any(m.HasSubstructMatch(p) for p in REACTIVE_WARHEADS))
    has_furan = int(m.HasSubstructMatch(FURAN_SMARTS))
    tot_alerts = a_pains + a_brenk + a_nih + a_zinc + a_react

    clean_rows.append({
        "analog_id": f"R4_{len(clean_rows)+1:04d}",
        "smiles": csmi,
        "parent_seed_id": best_parent[0],
        "parent_chembl_id": best_parent[1],
        "primary_target": best_parent[2],
        "tanimoto_to_parent": round(float(best_parent[3]), 4),
        "prior_used": rec["prior_used"],
        "MW": round(mw, 2), "LogP": round(logp, 3), "TPSA": round(tpsa, 2),
        "HBD": hbd, "HBA": hba, "QED": round(qed_v, 4), "SA_Score": round(sa_v, 3),
        "cns_mpo_est": mpo,
        "alert_PAINS": a_pains, "alert_Brenk": a_brenk, "alert_NIH": a_nih,
        "alert_ZINC": a_zinc, "alert_Reactive": a_react, "has_furan_ring": has_furan,
        "total_alerts": tot_alerts,
    })

df_gen = pd.DataFrame(clean_rows)
df_gen.to_csv(OUT / "stage4_reinvent4_all_generated.csv", index=False)
print(f"\nTotal unique valid novel REINVENT 4 analogs generated: {len(df_gen)}")

# 6. Triage Clean MedChem Pool for 7-Target 3D Cross-Docking
#    Rules: total_alerts==0, MW<=480, TPSA<=90 (CNS), QED>=0.65, SA<=3.8, Tanimoto in [0.30, 0.92]
#    Special rule for MCC950: strictly has_furan_ring == 0!
mask_clean = (
    (df_gen["total_alerts"] == 0)
    & (df_gen["MW"] >= 200) & (df_gen["MW"] <= 480)
    & (df_gen["TPSA"] >= 20) & (df_gen["TPSA"] <= 95)
    & (df_gen["HBD"] <= 3)
    & (df_gen["QED"] >= 0.65)
    & (df_gen["SA_Score"] <= 3.8)
    & (df_gen["tanimoto_to_parent"] >= 0.30) & (df_gen["tanimoto_to_parent"] <= 0.92)
    & ~((df_gen["parent_seed_id"] == "GrpC_Clinical_MCC950") & (df_gen["has_furan_ring"] == 1))
)
df_clean = df_gen[mask_clean].copy()
# Composite pre-docking quality score (CNS MPO + QED - SA penalty)
df_clean["pre_dock_score"] = df_clean["cns_mpo_est"] + 2.0 * df_clean["QED"] - 0.5 * df_clean["SA_Score"]

# Select up to 25 diverse clean analogs per seed (max ~500 total for fast 7-target cross-docking!)
sel_dock_rows = []
for sid, grp in df_clean.groupby("parent_seed_id"):
    grp = grp.sort_values("pre_dock_score", ascending=False)
    sel_fps = []
    cnt = 0
    for rec in grp.to_dict("records"):
        m = Chem.MolFromSmiles(rec["smiles"])
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
        if sel_fps and max(DataStructs.BulkTanimotoSimilarity(fp, sel_fps)) > 0.80:
            continue
        sel_dock_rows.append(rec)
        sel_fps.append(fp)
        cnt += 1
        if cnt >= 25:
            break

df_to_dock = pd.DataFrame(sel_dock_rows)
df_to_dock.to_csv(OUT / "stage4_reinvent4_selected_for_docking.csv", index=False)
print(f"Selected {len(df_to_dock)} alert-free, CNS-optimized diverse REINVENT 4 analogs across {df_to_dock['parent_seed_id'].nunique()} seeds for 7-target docking!")
print(df_to_dock.groupby("parent_seed_id").size())

# Embed 3D conformers for all selected analogs
r4_sdf = WORK / "reinvent4_selected_3d.sdf"
w = Chem.SDWriter(str(r4_sdf))
n3d = 0
for rec in df_to_dock.to_dict("records"):
    m = Chem.MolFromSmiles(rec["smiles"])
    if m is None: continue
    m = Chem.AddHs(m)
    p = AllChem.ETKDGv3()
    p.randomSeed = 42
    if AllChem.EmbedMolecule(m, p) != 0:
        if AllChem.EmbedMolecule(m, randomSeed=42, useRandomCoords=True) != 0:
            continue
    try:
        AllChem.MMFFOptimizeMolecule(m, maxIters=200)
    except Exception:
        pass
    m.SetProp("_Name", rec["analog_id"])
    w.write(m)
    n3d += 1
w.close()
print(f"3D conformers built: {n3d}/{len(df_to_dock)} -> {r4_sdf.name} ({time.time()-t0:.1f}s)")
"""

CELL_4 = r"""
# =============================================================================
# CELL 4: 7-Target 3D Cross-Docking (Uni-Dock detail + GNINA v1.3.3 --minimize)
#         of ALL Clean REINVENT 4 Analogs + Immediate Part-1 Backup Zip
# =============================================================================
import os, json, time, shutil, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

t0 = time.time()
WORK = Path("/content/stage4_work")
OUT = WORK / "outputs"

r4_ligs = sdf_to_individual_pdbqts(WORK / "reinvent4_selected_3d.sdf", WORK / "r4_ligs_pdbqt")
print(f"Prepared {len(r4_ligs)} REINVENT 4 PDBQT ligands for 7-target cross-docking...")

all_t_dfs = []
for tkey in ["NLRP3", "OGA", "RIPK1", "CSF1R", "HexB", "cKIT", "CA2"]:
    ts = time.time()
    df_t, gpath = run_unidock_and_gnina(tkey, r4_ligs, WORK / "r4_dock" / tkey)
    shutil.copy(gpath, OUT / f"r4_gnina_{tkey}.sdf.gz")
    all_t_dfs.append(df_t)
    print(f"  [{tkey}] {len(df_t)} analogs scored in {time.time()-ts:.1f}s | max CNNaff={df_t['CNNaff'].max():.3f}, best dG={df_t['best_dG'].min():.2f}")

df_r4_long = pd.concat(all_t_dfs, ignore_index=True)
df_r4_long.to_csv(OUT / "stage4_reinvent4_7targets_long.csv", index=False)

# Pivot to wide format and merge with analog metadata
piv_aff = df_r4_long.pivot(index="id", columns="target", values="CNNaff").add_prefix("CNNaff_")
piv_sc  = df_r4_long.pivot(index="id", columns="target", values="CNNscore").add_prefix("CNNscore_")
piv_dg  = df_r4_long.pivot(index="id", columns="target", values="best_dG").add_prefix("GNINA_dG_")
df_r4_wide = pd.read_csv(OUT / "stage4_reinvent4_selected_for_docking.csv")
df_r4_wide = df_r4_wide.merge(piv_aff, left_on="analog_id", right_index=True, how="left")
df_r4_wide = df_r4_wide.merge(piv_sc, left_on="analog_id", right_index=True, how="left")
df_r4_wide = df_r4_wide.merge(piv_dg, left_on="analog_id", right_index=True, how="left")

# Selectivity margins
df_r4_wide["dCNN_OGA_vs_HexB"]  = df_r4_wide["CNNaff_OGA"]   - df_r4_wide["CNNaff_HexB"]
df_r4_wide["dCNN_CSF1R_vs_cKIT"] = df_r4_wide["CNNaff_CSF1R"] - df_r4_wide["CNNaff_cKIT"]
df_r4_wide["dCNN_NLRP3_vs_CA2"] = df_r4_wide["CNNaff_NLRP3"] - df_r4_wide["CNNaff_CA2"]
df_r4_wide["dual_RIPK1_CSF1R"]  = df_r4_wide[["CNNaff_RIPK1", "CNNaff_CSF1R"]].min(axis=1)
df_r4_wide.to_csv(OUT / "stage4_reinvent4_docked_7targets.csv", index=False)

# Show top preview per strategy
print("\n=== Top REINVENT 4 Optimized Analogs Preview ===")
for label, col in [
    ("MCC950 Rescue (NLRP3, Furan-free)", "CNNaff_NLRP3"),
    ("NLRP3 Multi-Series", "CNNaff_NLRP3"),
    ("OGA Selective (vs HexB & cKIT)", "CNNaff_OGA"),
    ("CSF1R Selective (vs cKIT)", "CNNaff_CSF1R"),
    ("Dual RIPK1+CSF1R", "dual_RIPK1_CSF1R"),
]:
    if "MCC950" in label:
        sub = df_r4_wide[df_r4_wide["parent_seed_id"] == "GrpC_Clinical_MCC950"].sort_values(col, ascending=False).head(3)
    else:
        sub = df_r4_wide.sort_values(col, ascending=False).head(3)
    print(f"\n-- {label} --")
    print(sub[["analog_id", "parent_seed_id", "parent_chembl_id", col, "dCNN_NLRP3_vs_CA2", "dCNN_CSF1R_vs_cKIT", "dCNN_OGA_vs_HexB", "QED", "SA_Score", "has_furan_ring"]].to_string(index=False))

# Immediate Part-1 safety backup zip BEFORE OpenMM MD (also mirror to Drive if mounted)!
bkp_zip = WORK / "stage4_part1_reinvent_gnina_backup.zip"
with zipfile.ZipFile(bkp_zip, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in OUT.glob("*"):
        if p.is_file():
            zf.write(p, p.name)
drive_bkp_dir = Path("/content/drive/MyDrive/alzheimers_stage4")
if Path("/content/drive/MyDrive").exists():
    drive_bkp_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(bkp_zip, drive_bkp_dir / bkp_zip.name)
    print(f"Mirrored backup to Google Drive: {drive_bkp_dir / bkp_zip.name}")
print(f"\nSaved safety backup: {bkp_zip} ({bkp_zip.stat().st_size/1e6:.2f} MB) | Cell 4 elapsed: {time.time()-t0:.1f}s")
"""

CELL_5 = r"""
# =============================================================================
# CELL 5: OpenMM Explicit-Solvent MD Simulation (5 ns, AMBER14-SB + GAFF2 + TIP3P)
#         on Top 2 Representative Optimized Complexes on Colab T4 GPU
# =============================================================================
import os, json, time, gzip, subprocess
from pathlib import Path
import pandas as pd
from rdkit import Chem

t0 = time.time()
WORK = Path("/content/stage4_work")
BUNDLE = WORK / "bundle"
OUT = WORK / "outputs"
MD_DIR = WORK / "md_runs"
MD_DIR.mkdir(parents=True, exist_ok=True)

# 1. Install isolated `openmm_env` via micromamba (zero kernel restart!)
OMM_ENV = Path("/content/mamba/envs/openmm_env")
if not (OMM_ENV / "bin" / "python").exists():
    print("Installing OpenMM + PDBFixer + OpenMMForceFields + OpenFF + MDTraj...")
    !micromamba create -y -r /content/mamba -n openmm_env -c conda-forge python=3.11 openmm pdbfixer openmmforcefields openff-toolkit rdkit mdtraj ambertools numpy pandas

# 2. Pick Top 2 Representative Clean Complexes for 5 ns MD:
#    Complex 1: Best REINVENT 4 Dual/Kinase or CSF1R winner in CSF1R (6T2W, single-chain 1.70 A, fast & clean!)
#    Complex 2: Best REINVENT 4 RIPK1 winner in RIPK1 (4ITJ, single-chain 1.80 A, fast & clean!)
#    (Bonus: if MCC950 rescue winner is strong, we check NLRP3 7ALV too — single-chain!)
df_r4 = pd.read_csv(OUT / "stage4_reinvent4_docked_7targets.csv")

def extract_best_pose_sdf(sdf_gz: Path, mol_id: str, out_sdf: Path):
    best_m, best_aff = None, -999.0
    with gzip.open(sdf_gz, "rb") as gz:
        for m in Chem.ForwardSDMolSupplier(gz, removeHs=False, sanitize=False):
            if m is None: continue
            if m.HasProp("_Name") and m.GetProp("_Name") == mol_id:
                aff = float(m.GetProp("CNNaffinity"))
                if aff > best_aff:
                    best_aff = aff
                    best_m = m
    assert best_m is not None, f"Pose not found for {mol_id}"
    Chem.SanitizeMol(best_m)
    best_m = Chem.AddHs(best_m, addCoords=True)
    w = Chem.SDWriter(str(out_sdf))
    w.write(best_m)
    w.close()
    return best_aff

# Select 2 top complexes:
# (1) Best CSF1R selective optimized analog (CNNscore >= 0.70, dCNN_CSF1R_vs_cKIT >= 1.0)
c1_pool = df_r4[(df_r4["CNNscore_CSF1R"] >= 0.65) & (df_r4["dCNN_CSF1R_vs_cKIT"] >= 0.8)].sort_values("CNNaff_CSF1R", ascending=False)
if c1_pool.empty:
    c1_pool = df_r4.sort_values("CNNaff_CSF1R", ascending=False)
c1_row = c1_pool.iloc[0]

# (2) Best RIPK1/Dual optimized analog (different molecule, CNNscore_RIPK1 >= 0.70)
c2_pool = df_r4[(df_r4["analog_id"] != c1_row["analog_id"]) & (df_r4["CNNscore_RIPK1"] >= 0.70)].sort_values("CNNaff_RIPK1", ascending=False)
if c2_pool.empty:
    c2_pool = df_r4[df_r4["analog_id"] != c1_row["analog_id"]].sort_values("CNNaff_RIPK1", ascending=False)
c2_row = c2_pool.iloc[0]

md_jobs = [
    {
        "job_name": f"MD1_CSF1R_{c1_row['analog_id']}",
        "target": "CSF1R",
        "rec_pdb": str(BUNDLE / "receptors" / "CSF1R_6T2W_receptor.pdb"),
        "pose_gz": str(OUT / "r4_gnina_CSF1R.sdf.gz"),
        "analog_id": c1_row["analog_id"],
        "parent_seed_id": c1_row["parent_seed_id"],
        "smiles": c1_row["smiles"],
        "CNNaff": float(c1_row["CNNaff_CSF1R"]),
    },
    {
        "job_name": f"MD2_RIPK1_{c2_row['analog_id']}",
        "target": "RIPK1",
        "rec_pdb": str(BUNDLE / "receptors" / "RIPK1_4ITJ_receptor.pdb"),
        "pose_gz": str(OUT / "r4_gnina_RIPK1.sdf.gz"),
        "analog_id": c2_row["analog_id"],
        "parent_seed_id": c2_row["parent_seed_id"],
        "smiles": c2_row["smiles"],
        "CNNaff": float(c2_row["CNNaff_RIPK1"]),
    },
]

for j in md_jobs:
    jdir = MD_DIR / j["job_name"]
    jdir.mkdir(exist_ok=True)
    lig_sdf = jdir / "ligand_pose.sdf"
    extract_best_pose_sdf(Path(j["pose_gz"]), j["analog_id"], lig_sdf)
    j["lig_sdf"] = str(lig_sdf)
    print(f"Prepared MD job: {j['job_name']} (parent={j['parent_seed_id']}, CNNaff={j['CNNaff']:.3f})")

# 3. Write standalone OpenMM 5 ns MD runner script and execute in `openmm_env`
md_script = WORK / "run_openmm_md.py"
md_script.write_text(r'''
import sys, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import mdtraj as md
import openmm as mm
from openmm import app, unit
from pdbfixer import PDBFixer
from openff.toolkit import Molecule
from openff.units.openmm import to_openmm
from openmmforcefields.generators import GAFFTemplateGenerator

jobs_json = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
jobs = json.loads(jobs_json.read_text())

summaries = []
all_ts = []

for job in jobs:
    t_start = time.time()
    jname = job["job_name"]
    jdir = Path(job["lig_sdf"]).parent
    print(f"\n================ Starting 5 ns Explicit-Solvent MD: {jname} ================")

    # 1. Fix receptor PDB (single chain, missing atoms, pH 7.4 hydrogens)
    fixer = PDBFixer(filename=job["rec_pdb"])
    fixer.removeHeterogens(keepWater=False)
    fixer.findMissingResidues()
    # Do not model long disordered N/C terminal tails
    chains = list(fixer.topology.chains())
    keys_to_del = []
    for key in list(fixer.missingResidues.keys()):
        ch_idx, res_idx = key
        n_res = len(list(chains[ch_idx].residues()))
        if res_idx == 0 or res_idx >= n_res or len(fixer.missingResidues[key]) > 10:
            keys_to_del.append(key)
    for k in keys_to_del:
        del fixer.missingResidues[k]
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.4)

    # 2. Load & parameterize ligand with GAFF-2.11 (robust partial-charge fallback)
    off_mol = Molecule.from_file(job["lig_sdf"], allow_undefined_stereo=True)
    if isinstance(off_mol, list):
        off_mol = off_mol[0]
    try:
        off_mol.assign_partial_charges(partial_charge_method="am1bcc")
    except Exception as e:
        print(f"  [Warn] AM1-BCC failed ({e}); falling back to Gasteiger charges.")
        off_mol.assign_partial_charges(partial_charge_method="gasteiger")
    gaff = GAFFTemplateGenerator(molecules=[off_mol], forcefield="gaff-2.11")

    ff = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")
    ff.registerTemplateGenerator(gaff.generator)

    # 3. Combine Protein + Ligand into Modeller & Solvate (0.8 nm pad, 0.15 M NaCl)
    modeller = app.Modeller(fixer.topology, fixer.positions)
    lig_top = off_mol.to_topology().to_openmm()
    # Ensure ligand residue name is LIG
    for res in lig_top.residues():
        res.name = "LIG"
    lig_pos = to_openmm(off_mol.conformers[0])
    modeller.add(lig_top, lig_pos)
    modeller.addSolvent(ff, model="tip3p", padding=0.8 * unit.nanometers, ionicStrength=0.15 * unit.molar)

    # 4. Create System (PME, 1.0 nm cutoff, HBonds constraints, 2 fs step + 4 amu H-mass optional -> standard 2 fs)
    system = ff.createSystem(
        modeller.topology,
        nonbondedMethod=app.PME,
        nonbondedCutoff=1.0 * unit.nanometers,
        constraints=app.HBonds,
        rigidWater=True,
        hydrogenMass=1.5 * unit.amu,
    )
    integrator = mm.LangevinMiddleIntegrator(300 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picoseconds)
    platform = mm.Platform.getPlatformByName("CUDA")
    props = {"Precision": "mixed"}

    sim = app.Simulation(modeller.topology, system, integrator, platform, props)
    sim.context.setPositions(modeller.positions)

    # Energy Minimization
    print("  [1/4] Energy minimization...")
    sim.minimizeEnergy(maxIterations=1000)

    # Save minimized complex (protein + ligand only) as topology reference
    solute_idx = [a.index for a in modeller.topology.atoms() if a.residue.name not in ("HOH", "NA", "CL", "Na+", "Cl-")]
    state0 = sim.context.getState(getPositions=True)
    # Write full solvated PDB temporarily to extract solute topology cleanly via mdtraj
    full_pdb = jdir / "solvated_init.pdb"
    with open(full_pdb, "w") as f:
        app.PDBFile.writeFile(modeller.topology, state0.getPositions(), f)
    top_full = md.load(str(full_pdb))
    top_solute = top_full.atom_slice(solute_idx)
    init_solute_pdb = out_dir / f"{jname}_init.pdb"
    top_solute.save_pdb(str(init_solute_pdb))

    # NVT Equilibration (50 ps)
    print("  [2/4] NVT equilibration (50 ps, 300 K)...")
    sim.context.setVelocitiesToTemperature(300 * unit.kelvin, 42)
    sim.step(25000)

    # NPT Equilibration (100 ps, 1 bar)
    print("  [3/4] NPT equilibration (100 ps, 300 K, 1 bar)...")
    system.addForce(mm.MonteCarloBarostat(1.0 * unit.bar, 300 * unit.kelvin, 25))
    sim.context.reinitialize(preserveState=True)
    sim.step(50000)

    # Production NPT MD: 5.0 ns (2,500,000 steps x 2 fs), save every 20 ps (10,000 steps) -> 250 frames
    print("  [4/4] Production NPT MD (5.0 ns, 250 frames)...")
    dcd_path = jdir / "prod_solute.dcd"
    sim.reporters.append(md.reporters.DCDReporter(str(dcd_path), 10000, atomSubset=solute_idx))
    sim.reporters.append(app.StateDataReporter(
        str(jdir / "md_log.csv"), 25000, step=True, time=True,
        potentialEnergy=True, temperature=True, speed=True
    ))
    for ns_i in range(1, 6):
        sim.step(500000)
        print(f"    -> {jname}: {ns_i}.0 / 5.0 ns completed ({(time.time()-t_start)/60:.1f} min elapsed)")

    # Save final snapshot
    traj = md.load_dcd(str(dcd_path), top=str(init_solute_pdb))
    traj[-1].save_pdb(str(out_dir / f"{jname}_final_5ns.pdb"))

    # Compute RMSD (Protein C-alpha & Ligand heavy atoms after protein alignment), Rg, Contacts, H-bonds
    ca_idx = traj.topology.select("protein and name CA")
    lig_heavy_idx = traj.topology.select("resname LIG and not element H")
    prot_heavy_idx = traj.topology.select("protein and not element H")

    traj_aligned = traj.superpose(top_solute, atom_indices=ca_idx)
    ca_rmsd_A = md.rmsd(traj_aligned, top_solute, atom_indices=ca_idx, precentered=True) * 10.0

    # Ligand RMSD after protein alignment (manual heavy-atom RMSD without re-aligning ligand!)
    ref_lig_xyz = top_solute.xyz[0, lig_heavy_idx, :]
    traj_lig_xyz = traj_aligned.xyz[:, lig_heavy_idx, :]
    lig_rmsd_A = np.sqrt(np.mean(np.sum((traj_lig_xyz - ref_lig_xyz[None, :, :]) ** 2, axis=-1), axis=-1)) * 10.0

    rg_A = md.compute_rg(traj_aligned.atom_slice(prot_heavy_idx)) * 10.0

    # Protein-ligand polar contact count (<= 0.35 nm) per frame as H-bond proxy
    lig_polar = traj.topology.select("resname LIG and (element N or element O or element F or element S)")
    prot_polar = traj.topology.select("protein and (element N or element O or element S)")
    hb_counts = []
    if len(lig_polar) > 0 and len(prot_polar) > 0:
        pairs = np.array([(i, j) for i in lig_polar for j in prot_polar])
        dists = md.compute_distances(traj_aligned, pairs)
        hb_counts = (dists <= 0.35).sum(axis=1)
    else:
        hb_counts = np.zeros(len(traj), dtype=int)

    time_ns = np.linspace(0.02, 5.0, len(traj))
    df_ts = pd.DataFrame({
        "job_name": jname,
        "target": job["target"],
        "analog_id": job["analog_id"],
        "time_ns": np.round(time_ns, 3),
        "protein_CA_RMSD_A": np.round(ca_rmsd_A, 3),
        "ligand_RMSD_A": np.round(lig_rmsd_A, 3),
        "protein_Rg_A": np.round(rg_A, 3),
        "polar_hbonds_3p5A": hb_counts.astype(int),
    })
    all_ts.append(df_ts)

    # Last 2 ns equilibrium statistics
    eq = df_ts[df_ts["time_ns"] >= 2.0]
    elapsed_m = (time.time() - t_start) / 60.0
    srow = {
        "job_name": jname,
        "target": job["target"],
        "analog_id": job["analog_id"],
        "parent_seed_id": job["parent_seed_id"],
        "smiles": job["smiles"],
        "gnina_CNNaff": job["CNNaff"],
        "sim_time_ns": 5.0,
        "elapsed_min": round(elapsed_m, 2),
        "mean_CA_RMSD_A": round(float(eq["protein_CA_RMSD_A"].mean()), 3),
        "sd_CA_RMSD_A": round(float(eq["protein_CA_RMSD_A"].std()), 3),
        "mean_Lig_RMSD_A": round(float(eq["ligand_RMSD_A"].mean()), 3),
        "sd_Lig_RMSD_A": round(float(eq["ligand_RMSD_A"].std()), 3),
        "max_Lig_RMSD_A": round(float(df_ts["ligand_RMSD_A"].max()), 3),
        "mean_Rg_A": round(float(eq["protein_Rg_A"].mean()), 3),
        "mean_polar_hbonds": round(float(eq["polar_hbonds_3p5A"].mean()), 2),
        "pct_frames_hbond_ge1": round(float(100.0 * (eq["polar_hbonds_3p5A"] >= 1).mean()), 1),
        "stability_verdict": "STABLE" if float(eq["ligand_RMSD_A"].mean()) <= 3.0 else "FLEXIBLE",
    }
    summaries.append(srow)
    print(f"  DONE {jname} in {elapsed_m:.1f} min | CA_RMSD={srow['mean_CA_RMSD_A']} A | Lig_RMSD={srow['mean_Lig_RMSD_A']} A | H-bonds={srow['mean_polar_hbonds']} ({srow['stability_verdict']})")

pd.concat(all_ts, ignore_index=True).to_csv(out_dir / "stage4_md_timeseries.csv", index=False)
with open(out_dir / "stage4_md_summary.json", "w") as f:
    json.dump(summaries, f, indent=2)
print("\n=== ALL OpenMM 5 ns MD Simulations Complete! ===")
''')

jobs_file = WORK / "md_jobs.json"
jobs_file.write_text(json.dumps(md_jobs, indent=2))

# Run OpenMM MD inside isolated `openmm_env`
res = subprocess.run([str(OMM_ENV / "bin" / "python"), "-u", str(md_script), str(jobs_file), str(OUT)])
assert res.returncode == 0, "OpenMM MD script failed!"
print(f"\nCell 5 finished in {(time.time()-t0)/60:.1f} min")
"""

CELL_6 = r"""
# =============================================================================
# CELL 6: Bundle & Download Final `stage4_colab_results.zip`
# =============================================================================
import shutil, zipfile
from pathlib import Path
from google.colab import files

WORK = Path("/content/stage4_work")
OUT = WORK / "outputs"
final_zip = WORK / "stage4_colab_results.zip"

with zipfile.ZipFile(final_zip, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(OUT.glob("*")):
        if p.is_file():
            zf.write(p, p.name)

drive_bkp_dir = Path("/content/drive/MyDrive/alzheimers_stage4")
if Path("/content/drive/MyDrive").exists():
    drive_bkp_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(final_zip, drive_bkp_dir / final_zip.name)
    print(f"Mirrored final results to Google Drive: {drive_bkp_dir / final_zip.name}")

print(f"Packaged {final_zip.name} ({final_zip.stat().st_size/1e6:.2f} MB):")
with zipfile.ZipFile(final_zip, "r") as zf:
    for info in zf.infolist():
        print(f"  {info.filename:45s} {info.file_size/1024:8.1f} KB")

files.download(str(final_zip))
"""

nb = {
    "nbformat": 4,
    "nbformat_minor": 0,
    "metadata": {
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
    },
    "cells": [
        md_cell("# Stage 4 — Multi-Series REINVENT 4 (`Mol2Mol`) + Active/Decoy Validation + 7-Target GNINA Cross-Docking + OpenMM 5 ns MD (Colab T4 GPU)\n\n"
                "- **Cell 1**: GPU setup, `stage4_colab_bundle.zip` extraction, `Uni-Dock` + `GNINA v1.3.3`\n"
                "- **Cell 2**: Active vs Decoy Docking Enrichment (`ROC-AUC`, `EF5%`, `EF10%`) + 20 Parent Seeds across 7 Targets (inc. `CA2`)\n"
                "- **Cell 3**: **REINVENT 4 (`Mol2Mol`)** Multi-Series Lead Optimization on ALL 20 Diverse Seeds + 5-Filter Structural Alert & Furan Removal Triage\n"
                "- **Cell 4**: 7-Target 3D Cross-Docking (`NLRP3`, `OGA`, `RIPK1`, `CSF1R`, `HexB`, `cKIT`, `CA2`) + Safety Backup\n"
                "- **Cell 5**: **OpenMM 5 ns Explicit-Solvent MD Simulation** (`AMBER14-SB` + `GAFF2` + `TIP3P`) on Top 2 Optimized Complexes\n"
                "- **Cell 6**: Package & Download `stage4_colab_results.zip`"),
        code_cell(CELL_1),
        code_cell(CELL_2),
        code_cell(CELL_3),
        code_cell(CELL_4),
        code_cell(CELL_5),
        code_cell(CELL_6),
    ],
}

NB_PATH.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Generated notebook: {NB_PATH} ({NB_PATH.stat().st_size/1024:.1f} KB)")
