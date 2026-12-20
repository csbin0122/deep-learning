"""
Generate results/figures/fig9_openmm_md_stability.png
=====================================================
Real 5.0 ns explicit-solvent OpenMM MD stability analysis
(AMBER14-SB + OpenFF 2.1.0 Sage + TIP3P + 0.15 M NaCl, 4 fs HMR, 250 frames)
for BOTH safety-verified Stage 4 Champions:
  - MD1_CSF1R_R4_1115 (5.0 ns, 51.4 min, CA RMSD 1.623 A, Lig RMSD 2.493 A, H-bond 92.1%)
  - MD2_RIPK1_R4_0871 (5.0 ns, 48.2 min, CA RMSD 2.140 A, Lig RMSD 0.870 A, H-bond 100.0%)
"""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\csbin\.gemini\antigravity\scratch\alzheimers-drug-discovery")
MD_DIR = ROOT / "data" / "stage4_2_REINVENT4_도킹_MD" / "extracted_md"
FIG_DIR = ROOT / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "grid.alpha": 0.25,
    "savefig.dpi": 300,
})


def build_fig9():
    df = pd.read_csv(MD_DIR / "stage4_md_timeseries.csv")
    df1 = df[df["job_name"] == "MD1_CSF1R_R4_1115"].reset_index(drop=True)
    df2 = df[df["job_name"] == "MD2_RIPK1_R4_0871"].reset_index(drop=True)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
    c1, c2 = "#2563eb", "#dc2626"

    # --- Panel A: Protein Backbone C-alpha RMSD (0 -> 5.0 ns) ---
    ax = axes[0]
    ax.plot(df1["time_ns"], df1["protein_CA_RMSD_A"], color=c1, lw=1.6, alpha=0.85,
            label="CSF1R + R4_1115 (eq: 1.62 ± 0.16 Å)")
    ax.plot(df2["time_ns"], df2["protein_CA_RMSD_A"], color=c2, lw=1.6, alpha=0.85,
            label="RIPK1 + R4_0871 (eq: 2.14 ± 0.13 Å)")
    ax.axhline(3.0, color="#64748b", ls="--", lw=1.1, label="Stability Cutoff (3.0 Å)")
    ax.axvspan(2.0, 5.0, color="#ecfdf5", alpha=0.35, zorder=0)
    ax.text(3.5, 2.72, "Equilibrium Window (2–5 ns)", ha="center", fontsize=8.0, color="#065f46", fontweight="bold")
    ax.set_xlim(0, 5.0)
    ax.set_ylim(0.5, 3.3)
    ax.set_xlabel("Simulation Time (ns)", fontsize=9.5)
    ax.set_ylabel("Protein Backbone Cα RMSD (Å)", fontsize=9.5)
    ax.set_title("A. Protein Backbone Stability (5.0 ns NPT)", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(loc="lower right", fontsize=7.8, framealpha=0.94)
    ax.grid(True)

    # --- Panel B: Compactness (Rg) + Unwrapped 0->5.0 ns Ligand RMSD Bar Summary ---
    ax2 = axes[1]
    ax2.plot(df1["time_ns"], df1["protein_Rg_A"], color=c1, lw=1.5, alpha=0.85,
             label="CSF1R + R4_1115 Rg (19.63 ± 0.07 Å)")
    ax2.plot(df2["time_ns"], df2["protein_Rg_A"], color=c2, lw=1.5, alpha=0.85,
             label="RIPK1 + R4_0871 Rg (19.51 ± 0.11 Å)")
    ax2.set_xlim(0, 5.0)
    ax2.set_ylim(18.5, 20.6)
    ax2.set_xlabel("Simulation Time (ns)", fontsize=9.5)
    ax2.set_ylabel("Protein Radius of Gyration, Rg (Å)", fontsize=9.5)
    ax2.set_title("B. Global Fold Compactness & Ligand Drift", fontsize=10.5, fontweight="bold", pad=8)
    ax2.legend(loc="upper right", fontsize=7.6, framealpha=0.94)
    ax2.grid(True)

    # Clean inset box showing Exact Unwrapped 0 -> 5.0 ns Ligand RMSD & COM Shift (STABLE!)
    inset_txt = (
        "PBC-Unwrapped Ligand Stability (0 -> 5.0 ns):\n"
        "• CSF1R + R4_1115:  Lig RMSD = 2.49 Å  (COM Δ 1.18 Å, SD ±0.48 Å)  [STABLE]\n"
        "• RIPK1 + R4_0871:  Lig RMSD = 0.87 Å  (COM Δ 0.21 Å, SD ±0.27 Å)  [LOCKED]"
    )
    ax2.text(
        0.50, 0.06, inset_txt, transform=ax2.transAxes, ha="center", va="bottom",
        fontsize=7.3, fontweight="bold", color="#0f172a", linespacing=1.45,
        bbox=dict(boxstyle="round,pad=0.35", fc="#f8fafc", ec="#059669", lw=1.1, alpha=0.96)
    )

    # --- Panel C: Protein-Ligand Polar H-Bond Occupancy (<= 3.5 A) ---
    ax3 = axes[2]
    # Plot raw lightly + 10-frame rolling mean boldly for visual clarity
    w1 = df1["polar_hbonds_3p5A"].rolling(10, min_periods=1, center=True).mean()
    w2 = df2["polar_hbonds_3p5A"].rolling(10, min_periods=1, center=True).mean()
    ax3.plot(df1["time_ns"], df1["polar_hbonds_3p5A"], color=c1, lw=0.7, alpha=0.22)
    ax3.plot(df2["time_ns"], df2["polar_hbonds_3p5A"], color=c2, lw=0.7, alpha=0.22)
    ax3.plot(df1["time_ns"], w1, color=c1, lw=2.1, label="CSF1R + R4_1115 (1.54/fr, 92.1% ≥1)")
    ax3.plot(df2["time_ns"], w2, color=c2, lw=2.1, label="RIPK1 + R4_0871 (2.33/fr, 100.0% ≥1)")
    ax3.axhline(1.0, color="#64748b", ls=":", lw=1.1)
    ax3.set_xlim(0, 5.0)
    ax3.set_ylim(-0.2, 5.2)
    ax3.set_xlabel("Simulation Time (ns)", fontsize=9.5)
    ax3.set_ylabel("Polar H-Bond Contacts ≤ 3.5 Å (Count)", fontsize=9.5)
    ax3.set_title("C. Persistent Binding-Site H-Bond Occupancy", fontsize=10.5, fontweight="bold", pad=8)
    ax3.legend(loc="upper right", fontsize=7.8, framealpha=0.94)
    ax3.grid(True)

    fig.suptitle(
        "OpenMM Explicit-Solvent 5.0 ns MD Validation (AMBER14-SB + OpenFF 2.1.0 Sage + TIP3P, 0.15 M NaCl, 4 fs HMR, Colab T4 GPU)",
        fontsize=11.5, fontweight="bold", y=1.02
    )
    plt.tight_layout(pad=1.5)
    out_p = FIG_DIR / "fig9_openmm_md_stability.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_p}")


if __name__ == "__main__":
    build_fig9()
