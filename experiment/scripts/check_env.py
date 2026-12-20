"""Verify local Alzheimer's Virtual Screening environment (ad-drug)."""
import importlib
import platform
import shutil
import sys

PACKAGES = [
    ("rdkit", "RDKit (Lipinski, CNS MPO, PAINS, QED, Scaffold)"),
    ("pandas", "Pandas (tabular data)"),
    ("pyarrow", "PyArrow (Parquet for 2.92M ChEMBL)"),
    ("openpyxl", "OpenPyXL (Excel export)"),
    ("numpy", "NumPy"),
    ("scipy", "SciPy"),
    ("sklearn", "scikit-learn (QSAR / metrics)"),
    ("lightgbm", "LightGBM (fast 2D QSAR)"),
    ("umap", "UMAP-learn (chemical space plot)"),
    ("matplotlib", "Matplotlib (report figures)"),
    ("seaborn", "Seaborn (statistical plots)"),
    ("Bio", "Biopython (PDB parsing)"),
    ("meeko", "Meeko (PDBQT ligand prep)"),
    ("openbabel", "OpenBabel (3D/PDBQT conversion)"),
    ("admet_ai", "ADMET-AI (Chemprop ADMET prediction)"),
    ("chembl_webresource_client", "ChEMBL API client"),
    ("tqdm", "tqdm (progress bars)"),
]

print(f"Python: {sys.version.split()[0]} ({sys.executable})")
print(f"OS: {platform.platform()}")
print("-" * 72)

ok = 0
for mod, desc in PACKAGES:
    try:
        m = importlib.import_module(mod)
        ver = getattr(m, "__version__", "installed")
        print(f"[OK]   {mod:<28} {str(ver):<14} {desc}")
        ok += 1
    except Exception as e:
        print(f"[MISS] {mod:<28} {'-':<14} {desc} ({type(e).__name__})")

print("-" * 72)
for cli in ["git", "codex", "opencode", "obabel", "vina"]:
    path = shutil.which(cli)
    status = "[OK]  " if path else "[MISS]"
    print(f"{status} CLI {cli:<12} -> {path or 'not in PATH'}")

print(f"\nSummary: {ok}/{len(PACKAGES)} Python modules available.")
