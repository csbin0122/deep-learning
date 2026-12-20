"""
Stage 4-3B: Publication-Grade Figures for REINVENT 4 Multi-Series Lead Optimization
===================================================================================
Generates 3 high-density, zero-overlap matplotlib figures:
  1. results/figures/fig6_chemical_space_and_roc.png
     - Panel A: UMAP Chemical Space (ChEMBL CNS pool vs Approved AD drugs vs Stage 3 Seeds vs REINVENT 4 500 + 6 Champions w/ Parent->Child arrows)
     - Panel B: Active vs Decoy Docking Benchmark ROC Curves (GNINA 3D CNN vs Vina across all 4 targets)
  2. results/figures/fig7_before_after_pareto_overtake.png
     - Panel A: Before -> After Dumbbell Improvement Chart across 6 Missions (BBB, DILI, hERG, Binding, Selectivity)
     - Panel B: Multi-Series Overtake Scatter (Parent Score vs Best Safe REINVENT 4 Analog across all 20 seeds, colored by Rank #1 vs #2-#4 / Near-Miss / Clinical)
     - Panel C: Pareto Frontier Shift (GNINA Binding vs CNS Safety Score: Parents vs REINVENT 4 Safe Pool)
     - Panel D: 3D Structure AI (GNINA) vs 2D Experimental AI (LightGBM QSAR pIC50) Consensus Quadrant
  3. results/figures/fig8_toxicity41_and_mmp_diff.png
     - Top: Full Multi-Layer Toxicity Heatmap (Before vs After across DILI, hERG, AMES, ClinTox, Carcinogens, Tox21 12 pathways, CYP 5 isoforms)
     - Bottom: 2D Matched Molecular Pair (MMP) Structural Diff Cards (Removed risk atoms highlighted RED, newly added safe bioisosteres highlighted GREEN via RDKit MCS!)
"""

import io
import os
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import umap
from PIL import Image
from sklearn.metrics import roc_curve, roc_auc_score

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdFMCS
from rdkit.Chem.Draw import rdMolDraw2D

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

ROOT = Path(r"C:\Users\csbin\.gemini\antigravity\scratch\alzheimers-drug-discovery")
S41_DIR = ROOT / "data" / "stage4_1_QSAR_검증세트_다중시드"
S42_DIR = ROOT / "data" / "stage4_2_REINVENT4_도킹_MD" / "extracted_part1"
S43_DIR = ROOT / "data" / "stage4_3_독성41종_외부교차검증_ADCNet"
FIG_DIR = ROOT / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "grid.alpha": 0.25,
    "savefig.dpi": 300,
})


def fp_matrix(smiles_list, nbits=1024):
    arr = np.zeros((len(smiles_list), nbits), dtype=np.float32)
    for i, s in enumerate(smiles_list):
        m = Chem.MolFromSmiles(s)
        if m is not None:
            fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=nbits)
            DataStructs.ConvertToNumpyArray(fp, arr[i])
    return arr


# =============================================================================
# FIGURE 6: UMAP Chemical Space Expansion + Active/Decoy Docking ROC Curves
# =============================================================================
def build_fig6(df_parents, df_r4, df_ch):
    print("[1/3] Building fig6_chemical_space_and_roc.png ...")
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2))

    # --- Panel A: UMAP Chemical Space ---
    ax = axes[0]
    df_bg = pd.read_parquet(ROOT / "data" / "stage3_Tier1_3of3" / "01_Tier1_전체3D도킹_1489개.parquet", columns=["chembl_id", "smiles"])
    df_bg = df_bg.sample(n=min(1200, len(df_bg)), random_state=42).reset_index(drop=True)
    df_ref = pd.read_csv(ROOT / "results" / "reference_drugs_admet_ai.csv")
    df_ref = df_ref[df_ref["group"].str.contains("Approved AD|Withdrawn|Clinical", na=False)].reset_index(drop=True)

    all_smiles = (
        df_bg["smiles"].tolist()
        + df_r4["smiles"].tolist()
        + df_parents["smiles"].tolist()
        + df_ref["smiles"].tolist()
    )
    X_fp = fp_matrix(all_smiles, nbits=1024)
    reducer = umap.UMAP(n_neighbors=25, min_dist=0.25, metric="jaccard", random_state=42)
    emb = reducer.fit_transform(X_fp)

    n_bg = len(df_bg)
    n_r4 = len(df_r4)
    n_par = len(df_parents)
    emb_bg = emb[:n_bg]
    emb_r4 = emb[n_bg:n_bg + n_r4]
    emb_par = emb[n_bg + n_r4:n_bg + n_r4 + n_par]
    emb_ref = emb[n_bg + n_r4 + n_par:]

    ax.scatter(emb_bg[:, 0], emb_bg[:, 1], s=10, c="#cbd5e1", alpha=0.45, label=f"ChEMBL Oral CNS Pool (n={n_bg})", zorder=1)
    safe_mask = (df_r4["SAFETY_ALL_PASS"] == 1).values
    ax.scatter(emb_r4[~safe_mask, 0], emb_r4[~safe_mask, 1], s=14, c="#93c5fd", alpha=0.45, label=f"REINVENT 4 Docked (n={(~safe_mask).sum()})", zorder=2)
    ax.scatter(emb_r4[safe_mask, 0], emb_r4[safe_mask, 1], s=26, c="#10b981", alpha=0.75, edgecolors="white", linewidths=0.3, label=f"REINVENT 4 41-EP Safe (n={safe_mask.sum()})", zorder=3)
    ax.scatter(emb_par[:, 0], emb_par[:, 1], s=65, c="#f97316", marker="D", edgecolors="#1e293b", linewidths=0.7, label="20 Multi-Series Seeds (Before)", zorder=4)
    ax.scatter(emb_ref[:, 0], emb_ref[:, 1], s=130, c="#7c3aed", marker="*", edgecolors="white", linewidths=0.6, label="Approved/Clinical AD Drugs", zorder=5)

    # Highlight 6 Champions + Parent -> Champion Arrows
    par_id_to_xy = {df_parents.at[i, "seed_id"]: emb_par[i] for i in range(n_par)}
    r4_id_to_xy = {df_r4.at[i, "analog_id"]: emb_r4[i] for i in range(n_r4)}

    short_labels = {
        "M1_MCC950_Clinical_Rescue": "R4_0094\n(MCC950)",
        "M2_NLRP3_MultiSeries_Opt": "R4_0235\n(NLRP3)",
        "M3_OGA_Selective_Opt": "R4_2613\n(OGA)",
        "M4_CSF1R_Selective_Opt": "R4_1115\n(CSF1R)",
        "M5_Dual_RIPK1_CSF1R_Opt": "R4_0871\n(Dual)",
        "M6_NearMiss_Oral_BBB_Rescue": "R4_1247\n(BBB↑)",
    }
    offsets = [(10, 12), (-38, 12), (10, -22), (-42, -20), (12, 8), (10, -18)]
    for ci, rec in df_ch.iterrows():
        pxy = par_id_to_xy[rec["parent_seed_id"]]
        cxy = r4_id_to_xy[rec["analog_id"]]
        ax.scatter([cxy[0]], [cxy[1]], s=110, c="#dc2626", marker="o", edgecolors="white", linewidths=1.2, zorder=6,
                   label="6 Stage 4 Champions (After)" if ci == 0 else None)
        ax.annotate(
            "", xy=(cxy[0], cxy[1]), xytext=(pxy[0], pxy[1]),
            arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.4, shrinkA=5, shrinkB=5), zorder=5
        )
        dx, dy = offsets[ci % len(offsets)]
        ax.annotate(
            short_labels.get(rec["mission"], rec["analog_id"]),
            xy=(cxy[0], cxy[1]), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.8, fontweight="bold", color="#7f1d1d",
            bbox=dict(boxstyle="round,pad=0.2", fc="#fef2f2", ec="#fca5a5", lw=0.7),
            arrowprops=dict(arrowstyle="-", color="#fca5a5", lw=0.6), zorder=7
        )

    ax.set_title("A. Chemical Space Exploration (UMAP, Morgan ECFP4 Jaccard)\n97.2% Novel REINVENT 4 Analogs vs ChEMBL CNS Pool", fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel("UMAP-1", fontsize=10)
    ax.set_ylabel("UMAP-2", fontsize=10)
    ax.legend(loc="lower left", fontsize=7.6, framealpha=0.92, ncol=1)
    ax.grid(True)

    # --- Panel B: Active vs Decoy Docking Benchmark ROC Curves ---
    ax2 = axes[1]
    df_bs = pd.read_csv(S42_DIR / "stage4_benchmark_scores.csv")
    df_be = pd.read_csv(S42_DIR / "stage4_benchmark_enrichment.csv").set_index("target")
    tcol = "target" if "target" in df_bs.columns else "target_x"

    colors = {"OGA": "#2563eb", "RIPK1": "#dc2626", "NLRP3": "#059669", "CSF1R": "#d97706"}
    for tkey in ["OGA", "RIPK1", "NLRP3", "CSF1R"]:
        sub = df_bs[df_bs[tcol] == tkey]
        y = sub["label"].values
        fpr_g, tpr_g, _ = roc_curve(y, sub["CNNaff"].values)
        auc_g = roc_auc_score(y, sub["CNNaff"].values)
        fpr_v, tpr_v, _ = roc_curve(y, -sub["best_dG"].values)
        auc_v = roc_auc_score(y, -sub["best_dG"].values)
        ef5 = df_be.at[tkey, "GNINA_EF5pct"]
        ax2.plot(fpr_g, tpr_g, color=colors[tkey], lw=2.3, label=f"{tkey} GNINA CNN (AUC={auc_g:.3f}, EF5%={ef5:.2f}x)")
        ax2.plot(fpr_v, tpr_v, color=colors[tkey], lw=1.2, ls="--", alpha=0.55, label=f"{tkey} Vina only (AUC={auc_v:.3f})")

    ax2.plot([0, 1], [0, 1], "k:", lw=1.1, alpha=0.6, label="Random Baseline (AUC=0.500)")
    ax2.set_title("B. Property-Matched Active vs Decoy Docking Validation (n=462)\nGNINA 3D CNN (Solid) vs Pure Vina (Dashed)", fontsize=11, fontweight="bold", pad=10)
    ax2.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=10)
    ax2.set_ylabel("True Positive Rate (Sensitivity)", fontsize=10)
    ax2.legend(loc="lower right", fontsize=7.6, framealpha=0.94)
    ax2.grid(True)

    plt.tight_layout(pad=1.8)
    out_p = FIG_DIR / "fig6_chemical_space_and_roc.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_p.name}")


# =============================================================================
# FIGURE 7: Before->After Dumbbell + Multi-Series Overtake + Pareto + Consensus
# =============================================================================
def build_fig7(df_parents, df_r4, df_20, df_ch):
    print("[2/3] Building fig7_before_after_pareto_overtake.png ...")
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 11.5))

    # --- Panel A: Before -> After Dumbbell Arrow Chart across 6 Missions ---
    ax = axes[0, 0]
    mission_labels = [
        "M1: MCC950 Rescue\n(DILI 0.94->0.31, BBB 0.46->0.86)",
        "M2: NLRP3 Opt\n(Rank#3 Seed -> R4_0235)",
        "M3: OGA Selective\n(Rank#4 Overtake -> R4_2613)",
        "M4: CSF1R Selective\n(hERG 0.32->0.11, BBB 0.99)",
        "M5: Dual RIPK1+CSF1R\n(Bind +0.47, cKIT Sel +0.75)",
        "M6: Low-BBB Rescue\n(BBB 0.69->0.93, Bind +0.77)",
    ]
    # Show 3 normalized key axes side-by-side per mission: CNS Safety Score, BBB, and 1 - DILI
    y_pos = np.arange(len(df_ch))
    # Plot CNS Safety Score (primary composite improvement) + BBB + (1 - DILI)
    for i, rec in df_ch.iterrows():
        # Composite Safety
        b_s, a_s = rec["Before_SafetyScore"], rec["After_SafetyScore"]
        ax.plot([b_s, a_s], [i + 0.18, i + 0.18], color="#059669" if a_s >= b_s else "#dc2626", lw=2.2, zorder=2)
        ax.scatter([b_s], [i + 0.18], color="#f97316", s=55, zorder=3, label="Before (Safety Score)" if i == 0 else None)
        ax.scatter([a_s], [i + 0.18], color="#059669", s=70, marker=">", zorder=4, label="After (Safety Score)" if i == 0 else None)

        # BBB_Martins
        b_b, a_b = rec["Before_BBB"], rec["After_BBB"]
        ax.plot([b_b, a_b], [i, i], color="#2563eb", lw=2.0, ls="-", alpha=0.85, zorder=2)
        ax.scatter([b_b], [i], color="#93c5fd", edgecolors="#1d4ed8", s=45, zorder=3, label="Before (BBB)" if i == 0 else None)
        ax.scatter([a_b], [i], color="#1d4ed8", s=60, marker="^", zorder=4, label="After (BBB)" if i == 0 else None)

        # 1 - DILI (Liver Safety = higher is safer)
        b_d, a_d = 1.0 - rec["Before_DILI"], 1.0 - rec["After_DILI"]
        ax.plot([b_d, a_d], [i - 0.18, i - 0.18], color="#7c3aed", lw=1.8, alpha=0.8, zorder=2)
        ax.scatter([b_d], [i - 0.18], color="#ddd6fe", edgecolors="#6d28d9", s=45, zorder=3, label="Before (1 - DILI)" if i == 0 else None)
        ax.scatter([a_d], [i - 0.18], color="#6d28d9", s=55, marker="s", zorder=4, label="After (1 - DILI)" if i == 0 else None)

    ax.axvline(0.70, color="#64748b", ls=":", lw=1.0, alpha=0.7)
    ax.text(0.705, 5.45, "BBB/Safety\nThreshold (0.70)", fontsize=7.5, color="#475569")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(mission_labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.06)
    ax.set_xlabel("Score (Higher = Better Brain Penetration & Lower Toxicity)", fontsize=9.5)
    ax.set_title("A. Before vs After REINVENT 4 Improvement (6 Final Champions)\nSafety Score, BBB Permeability, & Liver Safety (1 - DILI)", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(loc="lower left", fontsize=7.2, ncol=2, framealpha=0.92)
    ax.grid(True, axis="x")

    # --- Panel B: Multi-Series Overtake Scatter (20 Seeds: Before vs After) ---
    ax2 = axes[0, 1]
    lims = [5.7, 7.85]
    ax2.plot(lims, lims, "k--", lw=1.1, alpha=0.55, label="No Change (y = x)")
    ax2.fill_between(lims, lims, [lims[1], lims[1]], color="#dcfce7", alpha=0.35, label="Binding Improved Zone (After > Before)")

    grp_styles = [
        ("Rank #1 Oral Seeds", (df_20["series_rank"] == 1) & (df_20["seed_group"].str.startswith("GrpA")), "#f97316", "o", 85),
        ("Rank #2-#4 Diverse Seeds", (df_20["series_rank"] > 1) & (df_20["seed_group"].str.startswith("GrpA")), "#2563eb", "^", 90),
        ("Low-BBB Near-Miss Seeds", df_20["seed_group"].str.startswith("GrpB"), "#9333ea", "s", 95),
        ("Clinical Fail (MCC950)", df_20["seed_group"].str.startswith("GrpC"), "#dc2626", "*", 170),
    ]
    for lbl, msk, col, mk, sz in grp_styles:
        sub = df_20[msk]
        ax2.scatter(sub["Before_Binding"], sub["After_Binding"], c=col, marker=mk, s=sz, edgecolors="#1e293b", linewidths=0.7, label=lbl, zorder=4)

    # Annotate top overtakes & key jumps with custom non-overlapping offsets
    ann_offsets = {
        "GrpA_Dual_RIPK1_CSF1R_S4": (-10, 14),
        "GrpB_ADC_NearMiss_S1": (-8, 14),
        "GrpA_Dual_RIPK1_CSF1R_S1": (-108, 10),
        "GrpA_OGA_S1": (-92, 14),
        "GrpC_Clinical_MCC950": (10, -24),
        "GrpA_CSF1R_S3": (10, -18),
    }
    for _, r in df_20[df_20["seed_id"].isin(ann_offsets.keys())].iterrows():
        ox, oy = ann_offsets[r["seed_id"]]
        tag = f"{r['best_analog_id']} ({r['seed_id'].replace('GrpA_', '').replace('GrpB_', '').replace('GrpC_', '').replace('Dual_RIPK1_CSF1R_', 'Dual_')}, Δ{r['Delta_Binding']:+.2f})"
        ax2.annotate(
            tag, xy=(r["Before_Binding"], r["After_Binding"]),
            xytext=(ox, oy), textcoords="offset points",
            fontsize=7.1, fontweight="bold", color="#1e293b",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#94a3b8", alpha=0.93, lw=0.6),
            arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.7), zorder=6
        )

    ax2.set_xlim(lims)
    ax2.set_ylim(lims)
    ax2.set_xlabel("Parent Seed Primary Target GNINA CNNaffinity (Before)", fontsize=9.5)
    ax2.set_ylabel("Best Safe REINVENT 4 Analog GNINA CNNaffinity (After)", fontsize=9.5)
    ax2.set_title("B. Multi-Series Overtake Analysis (All 20 Diverse Seeds)\nNon-#1 & Near-Miss Scaffolds Surpass Rank #1 Ceilings", fontsize=10.5, fontweight="bold", pad=8)
    ax2.legend(loc="lower right", fontsize=7.6, framealpha=0.92)
    ax2.grid(True)

    # --- Panel C: Pareto Frontier Shift (Binding vs CNS Safety Score) ---
    ax3 = axes[1, 0]
    df_r4["max_main_CNNaff"] = df_r4[["CNNaff_NLRP3", "CNNaff_OGA", "CNNaff_RIPK1", "CNNaff_CSF1R"]].max(axis=1)
    df_parents["max_main_CNNaff"] = df_parents[["P_CNNaff_NLRP3", "P_CNNaff_OGA", "P_CNNaff_RIPK1", "P_CNNaff_CSF1R"]].max(axis=1)

    safe_m = df_r4["SAFETY_ALL_PASS"] == 1
    ax3.scatter(df_r4.loc[~safe_m, "max_main_CNNaff"], df_r4.loc[~safe_m, "CNS_Safety_Score"], s=18, c="#cbd5e1", alpha=0.5, label="REINVENT 4 Filtered Out (n=356)", zorder=1)
    ax3.scatter(df_r4.loc[safe_m, "max_main_CNNaff"], df_r4.loc[safe_m, "CNS_Safety_Score"], s=32, c="#10b981", alpha=0.72, edgecolors="white", lw=0.3, label="REINVENT 4 41-EP Safe (n=144)", zorder=2)
    ax3.scatter(df_parents["max_main_CNNaff"], df_parents["CNS_Safety_Score"], s=65, c="#f97316", marker="D", edgecolors="#1e293b", lw=0.7, label="20 Parent Seeds (Before)", zorder=3)

    # Compute & draw Pareto frontiers (Parents vs REINVENT 4 Safe)
    def pareto_front(xs, ys):
        pts = sorted(zip(xs, ys), key=lambda p: (-p[0], -p[1]))
        front = []
        best_y = -1e9
        for x, y in pts:
            if y > best_y:
                front.append((x, y))
                best_y = y
        return np.array(sorted(front, key=lambda p: p[0]))

    pf_par = pareto_front(df_parents["max_main_CNNaff"].values, df_parents["CNS_Safety_Score"].values)
    pf_r4 = pareto_front(df_r4.loc[safe_m, "max_main_CNNaff"].values, df_r4.loc[safe_m, "CNS_Safety_Score"].values)
    ax3.plot(pf_par[:, 0], pf_par[:, 1], color="#ea580c", ls="--", lw=1.8, label="Parent Pareto Frontier", zorder=4)
    ax3.plot(pf_r4[:, 0], pf_r4[:, 1], color="#047857", ls="-", lw=2.3, label="REINVENT 4 Shifted Frontier", zorder=5)

    # Highlight dream quadrant & MCC950 jump arrow!
    ax3.axvspan(7.2, 8.0, ymin=0.68, ymax=1.0, color="#fef9c3", alpha=0.35, zorder=0)
    ax3.text(7.72, 0.825, "Optimal Zone\n(High Affinity +\nUltra-Safe)", ha="center", fontsize=7.6, fontweight="bold", color="#854d0e")

    # MCC950 -> R4_0094 dramatic safety jump arrow
    mcc_p = df_parents[df_parents["seed_id"] == "GrpC_Clinical_MCC950"].iloc[0]
    r4_mcc = df_r4[df_r4["analog_id"] == "R4_0094"].iloc[0]
    ax3.annotate(
        "", xy=(r4_mcc["max_main_CNNaff"], r4_mcc["CNS_Safety_Score"]),
        xytext=(mcc_p["max_main_CNNaff"], mcc_p["CNS_Safety_Score"]),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=2.2), zorder=6
    )
    ax3.annotate("MCC950 -> R4_0094\n(Safety +0.21!)", xy=(r4_mcc["max_main_CNNaff"], r4_mcc["CNS_Safety_Score"]),
                 xytext=(-95, -18), textcoords="offset points", fontsize=7.6, fontweight="bold", color="#991b1b",
                 bbox=dict(boxstyle="round,pad=0.2", fc="#fef2f2", ec="#f87171", lw=0.8), zorder=7)

    # Also annotate R4_1115 (highest safety frontier star)
    r4_csf = df_r4[df_r4["analog_id"] == "R4_1115"].iloc[0]
    ax3.scatter([r4_csf["max_main_CNNaff"]], [r4_csf["CNS_Safety_Score"]], s=130, c="#dc2626", marker="*", edgecolors="white", lw=0.7, zorder=7)
    ax3.annotate("R4_1115\n(Safety 0.895)", xy=(r4_csf["max_main_CNNaff"], r4_csf["CNS_Safety_Score"]),
                 xytext=(-55, -26), textcoords="offset points", fontsize=7.5, fontweight="bold", color="#065f46")

    ax3.set_xlim(6.0, 7.95)
    ax3.set_ylim(0.50, 0.93)
    ax3.set_xlabel("Best Main-Target Binding (GNINA CNNaffinity)", fontsize=9.5)
    ax3.set_ylabel("Composite 41-Endpoint CNS Safety Score", fontsize=9.5)
    ax3.set_title("C. Binding vs Safety Pareto Frontier Shift\nBreaking the Potency-Toxicity Trade-off via REINVENT 4", fontsize=10.5, fontweight="bold", pad=8)
    ax3.legend(loc="lower left", fontsize=7.4, framealpha=0.92)
    ax3.grid(True)

    # --- Panel D: 3D Structure AI (GNINA) vs 2D Experimental AI (QSAR pIC50) Consensus ---
    ax4 = axes[1, 1]
    # Show NLRP3 + CSF1R consensus points for safe analogs + parents (colored by target)
    for tkey, col, mk in [("NLRP3", "#059669", "o"), ("CSF1R", "#2563eb", "^"), ("OGA", "#7c3aed", "s"), ("RIPK1", "#d97706", "v")]:
        sub_s = df_r4[safe_m]
        ax4.scatter(sub_s[f"CNNaff_{tkey}"], sub_s[f"QSAR_pIC50_{tkey}"], s=22, c=col, marker=mk, alpha=0.42, label=f"{tkey} Safe Analogs (n=144)")

    # Highlight the 6 Champions on their target focus with clean non-overlapping offsets!
    ch_offsets = {
        "R4_0094": (-94, 14),
        "R4_0871": (6, 12),
        "R4_1115": (-18, 14),
        "R4_2613": (-12, -22),
        "R4_0235": (-98, 6),
        "R4_1247": (8, -18),
    }
    for _, rec in df_ch.iterrows():
        tf = "CSF1R" if rec["target_focus"] == "RIPK1+CSF1R" else rec["target_focus"]
        x_v = rec["After_CNNaff"]
        y_v = rec[f"After_QSAR_pIC50_{tf}"]
        ox, oy = ch_offsets.get(rec["analog_id"], (6, 6))
        ax4.scatter([x_v], [y_v], s=110, c="#dc2626", edgecolors="white", lw=1.0, zorder=6)
        ax4.annotate(f"{rec['analog_id']} ({tf})", xy=(x_v, y_v), xytext=(ox, oy), textcoords="offset points",
                     fontsize=7.4, fontweight="bold", color="#7f1d1d",
                     bbox=dict(boxstyle="round,pad=0.16", fc="#fff1f2", ec="#fda4af", lw=0.6),
                     arrowprops=dict(arrowstyle="-", color="#f87171", lw=0.7), zorder=7)

    # Highlight MCC950 parent reference
    ax4.scatter([mcc_p["P_CNNaff_NLRP3"]], [mcc_p["QSAR_pIC50_NLRP3"]], s=140, c="#111827", marker="*", zorder=7, label="Clinical MCC950 (pIC50=7.96, DILI=0.94)")
    ax4.axvline(6.8, color="#475569", ls=":", lw=1.0)
    ax4.axhline(6.0, color="#475569", ls=":", lw=1.0)
    ax4.axvspan(6.8, 8.0, ymin=(6.0 - 4.3) / (8.3 - 4.3), ymax=1.0, color="#dcfce7", alpha=0.25, zorder=0)
    ax4.text(7.45, 7.95, "3D + 2D Consensus\nHit Quadrant", ha="center", fontsize=8.0, fontweight="bold", color="#166534")

    ax4.set_xlim(4.8, 7.95)
    ax4.set_ylim(4.3, 8.3)
    ax4.set_xlabel("3D Structure-Based Binding (GNINA CNNaffinity)", fontsize=9.5)
    ax4.set_ylabel("2D Ligand-Based Experimental QSAR (LightGBM pIC50)", fontsize=9.5)
    ax4.set_title("D. Dual-AI Consensus Quadrant (3D GNINA vs 2D ChEMBL QSAR)\nIndependent Structural & Experimental Bioactivity Agreement", fontsize=10.5, fontweight="bold", pad=8)
    ax4.legend(loc="lower right", fontsize=7.4, framealpha=0.92)
    ax4.grid(True)

    plt.tight_layout(pad=2.0)
    out_p = FIG_DIR / "fig7_before_after_pareto_overtake.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_p.name}")


# =============================================================================
# FIGURE 8: 41-Endpoint Full Toxicity Heatmap + 2D MMP Structural Diff Cards
# =============================================================================
def draw_mcs_diff_pair(before_smi: str, after_smi: str, title_left: str, title_right: str):
    """Render side-by-side 2D structures with RDKit MCS: removed atoms RED, added atoms GREEN."""
    m1 = Chem.MolFromSmiles(before_smi)
    m2 = Chem.MolFromSmiles(after_smi)
    AllChem.Compute2DCoords(m1)
    AllChem.Compute2DCoords(m2)

    mcs = rdFMCS.FindMCS([m1, m2], ringMatchesRingOnly=True, completeRingsOnly=False, timeout=5)
    pat = Chem.MolFromSmarts(mcs.smartsString) if mcs.smartsString else None

    keep1 = set(m1.GetSubstructMatch(pat)) if (pat and m1.HasSubstructMatch(pat)) else set()
    keep2 = set(m2.GetSubstructMatch(pat)) if (pat and m2.HasSubstructMatch(pat)) else set()

    diff1 = [i for i in range(m1.GetNumAtoms()) if i not in keep1]
    diff2 = [i for i in range(m2.GetNumAtoms()) if i not in keep2]

    def mol_to_pil(mol, hl_atoms, color_rgb):
        d = rdMolDraw2D.MolDraw2DCairo(460, 290)
        opts = d.drawOptions()
        opts.bondLineWidth = 2.0
        opts.padding = 0.12
        atom_cols = {a: color_rgb for a in hl_atoms}
        hl_bonds = [b.GetIdx() for b in mol.GetBonds() if b.GetBeginAtomIdx() in hl_atoms or b.GetEndAtomIdx() in hl_atoms]
        bond_cols = {b: color_rgb for b in hl_bonds}
        d.DrawMolecule(mol, highlightAtoms=hl_atoms, highlightAtomColors=atom_cols,
                       highlightBonds=hl_bonds, highlightBondColors=bond_cols)
        d.FinishDrawing()
        return Image.open(io.BytesIO(d.GetDrawingText()))

    img1 = mol_to_pil(m1, diff1, (0.98, 0.72, 0.72))  # soft red = removed/modified
    img2 = mol_to_pil(m2, diff2, (0.68, 0.95, 0.75))  # soft green = added bioisostere
    return img1, img2


def build_fig8(df_parents, df_r4, df_ch):
    print("[3/3] Building fig8_toxicity41_and_mmp_diff.png ...")
    fig = plt.figure(figsize=(15.5, 13.5))
    gs = gridspec.GridSpec(3, 4, height_ratios=[1.45, 1.0, 1.0], hspace=0.42, wspace=0.14)

    # --- Top Panel: Full Multi-Layer Toxicity Heatmap (Before vs After for 6 Champions) ---
    ax_hm = fig.add_subplot(gs[0, :])
    tox_cols = [
        ("DILI", "DILI\n(Liver)"),
        ("hERG", "hERG\n(Heart)"),
        ("AMES", "AMES\n(Mutagen)"),
        ("ClinTox", "ClinTox"),
        ("Carcinogens_Lagunin", "Carcino-\ngenic"),
        ("Skin_Reaction", "Skin\nSens."),
        ("NR-AR", "NR-AR"),
        ("NR-AhR", "NR-AhR"),
        ("NR-Aromatase", "NR-Arom"),
        ("NR-ER", "NR-ER"),
        ("NR-PPAR-gamma", "PPAR-γ"),
        ("SR-ARE", "SR-ARE"),
        ("SR-ATAD5", "ATAD5"),
        ("SR-HSE", "SR-HSE"),
        ("SR-MMP", "SR-MMP"),
        ("SR-p53", "SR-p53"),
        ("CYP1A2_Veith", "CYP1A2"),
        ("CYP2C9_Veith", "CYP2C9"),
        ("CYP2C19_Veith", "CYP2C19"),
        ("CYP2D6_Veith", "CYP2D6"),
        ("CYP3A4_Veith", "CYP3A4"),
    ]
    col_keys = [k for k, _ in tox_cols]
    col_lbls = [l for _, l in tox_cols]

    p_map = df_parents.set_index("seed_id")
    r_map = df_r4.set_index("analog_id")

    mat_rows = []
    row_lbls = []
    short_m = {
        "M1_MCC950_Clinical_Rescue": "M1 MCC950",
        "M2_NLRP3_MultiSeries_Opt": "M2 NLRP3",
        "M3_OGA_Selective_Opt": "M3 OGA",
        "M4_CSF1R_Selective_Opt": "M4 CSF1R",
        "M5_Dual_RIPK1_CSF1R_Opt": "M5 Dual",
        "M6_NearMiss_Oral_BBB_Rescue": "M6 BBB-Fix",
    }
    for _, rec in df_ch.iterrows():
        sm = short_m[rec["mission"]]
        prow = p_map.loc[rec["parent_seed_id"]]
        arow = r_map.loc[rec["analog_id"]]
        mat_rows.append([float(prow[k]) for k in col_keys])
        row_lbls.append(f"{sm} Before ({rec['parent_chembl_id']})")
        mat_rows.append([float(arow[k]) for k in col_keys])
        row_lbls.append(f"{sm} After  ({rec['analog_id']}) ★")

    M = np.array(mat_rows)
    im = ax_hm.imshow(M, cmap="RdYlGn_r", vmin=0.0, vmax=1.0, aspect="auto")
    ax_hm.set_xticks(np.arange(len(col_lbls)))
    ax_hm.set_xticklabels(col_lbls, fontsize=8.0, rotation=28, ha="right")
    ax_hm.set_yticks(np.arange(len(row_lbls)))
    ax_hm.set_yticklabels(row_lbls, fontsize=8.2)
    for idx_y in range(1, len(row_lbls), 2):
        ax_hm.get_yticklabels()[idx_y].set_fontweight("bold")
        ax_hm.get_yticklabels()[idx_y].set_color("#065f46")
    # Pair separators
    for sep in range(2, len(row_lbls), 2):
        ax_hm.axhline(sep - 0.5, color="#1e293b", lw=1.2)
    # Group vertical dividers (Organ | Tox21 | CYP)
    ax_hm.axvline(5.5, color="#1e293b", lw=1.6, ls="--")
    ax_hm.axvline(15.5, color="#1e293b", lw=1.6, ls="--")

    for r_i in range(M.shape[0]):
        for c_i in range(M.shape[1]):
            v = M[r_i, c_i]
            txt_c = "white" if v >= 0.72 else "#111827"
            ax_hm.text(c_i, r_i, f"{v:.2f}", ha="center", va="center", fontsize=6.6, color=txt_c,
                       fontweight="bold" if v >= 0.50 else "normal")

    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.015, pad=0.01)
    cbar.set_label("Toxicity / Inhibition Probability\n(0=Safe Green, >0.5=Risk Red)", fontsize=8.5)
    ax_hm.set_title("A. Full Multi-Layer Toxicity & Unexpected Side-Effect Verification (Before vs After REINVENT 4)\nOrgan Toxicity (6)  |  Tox21 Nuclear Receptor & Cell Stress Pathways (10 shown, 0/12 flags)  |  Elderly Polypharmacy CYP450 DDI (5)",
                    fontsize=11, fontweight="bold", pad=10)

    # --- Bottom 2 Rows: 2D MMP Structural Diff Cards for the 4 Most Dramatic Transformations ---
    mmp_cards = [
        ("M1_MCC950_Clinical_Rescue", "MCC950 (Furan Toxicophore)\nDILI 0.94 | BBB 0.46 | CA2 +0.67",
         "R4_0094 (N-Methylpiperidine)\nDILI 0.31 | BBB 0.86 | CA2 +1.74"),
        ("M6_NearMiss_Oral_BBB_Rescue", "CHEMBL3450036 (-COOH Blocked)\nBBB 0.69 | RIPK1 6.02 | DILI 0.42",
         "R4_1247 (-CONH2 Bioisostere)\nBBB 0.93 | RIPK1 6.79 | DILI 0.29"),
        ("M5_Dual_RIPK1_CSF1R_Opt", "CHEMBL3453195 (m-OMe)\nDual 6.86 | hERG 0.47 | cKIT +0.11",
         "R4_0871 (o-F Metabolic Block)\nDual 7.33 | hERG 0.38 | cKIT +0.86"),
        ("M3_OGA_Selective_Opt", "CHEMBL5010233 (5-Ring, Rank#4)\nOGA 5.83 | HexB Sel -0.59",
         "R4_2613 (6-Ring Expansion)\nOGA 7.39 | HexB Sel +2.38"),
    ]
    ch_map = df_ch.set_index("mission")
    positions = [(1, 0), (1, 2), (2, 0), (2, 2)]
    for (mission_k, t_left, t_right), (row_i, col_i) in zip(mmp_cards, positions):
        rec = ch_map.loc[mission_k]
        img1, img2 = draw_mcs_diff_pair(rec["Before_SMILES"], rec["After_SMILES"], t_left, t_right)

        ax_l = fig.add_subplot(gs[row_i, col_i])
        ax_l.imshow(img1)
        ax_l.axis("off")
        ax_l.set_title(f"Before: {t_left}", fontsize=8.4, fontweight="bold", color="#991b1b",
                       bbox=dict(boxstyle="round,pad=0.25", fc="#fef2f2", ec="#fca5a5", lw=0.8))

        ax_r = fig.add_subplot(gs[row_i, col_i + 1])
        ax_r.imshow(img2)
        ax_r.axis("off")
        ax_r.set_title(f"After: {t_right}", fontsize=8.4, fontweight="bold", color="#065f46",
                       bbox=dict(boxstyle="round,pad=0.25", fc="#ecfdf5", ec="#6ee7b7", lw=0.8))

    fig.suptitle("Stage 4 Safety Proof & Structural Transformations (Red = Removed/Modified, Green = REINVENT 4 Safe Bioisostere)",
                 fontsize=12.5, fontweight="bold", y=0.995)
    out_p = FIG_DIR / "fig8_toxicity41_and_mmp_diff.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_p.name}")


def main():
    df_parents = pd.read_csv(S43_DIR / "00_20개부모시드_7타겟도킹_41종ADMET통합.csv")
    df_r4 = pd.read_parquet(S43_DIR / "01_REINVENT4_500개_전체독성41종_QSAR_7타겟도킹.parquet")
    df_20 = pd.read_csv(S43_DIR / "03_Before_vs_After_20개시드_개선성적표.csv")
    df_ch = pd.read_csv(S43_DIR / "04_Stage4_최종챔피언_6개_BeforeAfter상세.csv")

    build_fig6(df_parents, df_r4, df_ch)
    build_fig7(df_parents, df_r4, df_20, df_ch)
    build_fig8(df_parents, df_r4, df_ch)
    print("\n=== All Stage 4 Figures (fig6, fig7, fig8) Generated Successfully! ===")


if __name__ == "__main__":
    main()
