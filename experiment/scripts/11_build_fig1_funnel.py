"""
Generate results/figures/fig1_funnel.png
========================================
Publication-grade, compute-aware End-to-End Hybrid Virtual Screening &
Multi-Series Lead Optimization Pipeline Funnel (Local CPU vs Colab T4 GPU).
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

ROOT = Path(r"C:\Users\csbin\.gemini\antigravity\scratch\alzheimers-drug-discovery")
FIG_DIR = ROOT / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "savefig.dpi": 300,
})


def build_fig1():
    fig, ax = plt.subplots(figsize=(13.5, 8.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # Title banner
    ax.text(
        50, 96.5,
        "Compute-Aware Hybrid AI Virtual Screening & Multi-Series Lead Optimization Pipeline",
        ha="center", va="center", fontsize=14, fontweight="bold", color="#0f172a"
    )
    ax.text(
        50, 92.8,
        "Alzheimer's Disease 4-Axis Neuroprotection (NLRP3 · OGA · RIPK1 · CSF1R)  |  3 Off-Targets (HexB · c-KIT · CA2)",
        ha="center", va="center", fontsize=10, color="#475569"
    )

    # Legend pills for compute environment
    env_legend = [
        ("#e0f2fe", "#0284c7", "Local CPU (i3 2C/4T, 8 GB RAM — RDKit, LightGBM QSAR, ADMET-AI, Vina Redock)"),
        ("#fef3c7", "#d97706", "Colab Free T4 GPU (Uni-Dock detail, GNINA v1.3.3 3D CNN, REINVENT 4 Mol2Mol, OpenMM MD)"),
        ("#dcfce7", "#059669", "Multi-Layer Verification & Dual-Path Output (41-EP Safety, Reverse Off-Target, PubChem, ADCNet)"),
    ]
    for idx, (fc, ec, txt) in enumerate(env_legend):
        y_l = 88.2 - idx * 3.1
        rect = patches.FancyBboxPatch((8, y_l - 1.1), 2.5, 2.1, boxstyle="round,pad=0.2", fc=fc, ec=ec, lw=1.2)
        ax.add_patch(rect)
        ax.text(11.6, y_l, txt, va="center", ha="left", fontsize=8.4, color="#1e293b", fontweight="bold" if idx == 2 else "normal")

    # Funnel stages (top -> bottom, progressively narrowing centered boxes + right-side detail cards)
    stages = [
        ("Stage 0–1A — Library & CNS MPO", "2,921,148 -> 345,400",
         "ChEMBL v37 (2.92M) -> Lipinski (2.50M) -> CNS MPO >=4.0 (1.32M)\n-> Elite Clean (345,400: MPO>=5, PAINS/Brenk=0, QED>=0.6, SA<=4)",
         46, "#e0f2fe", "#0284c7"),
        ("Stage 1B — Scaffold & Tier Split", "153,804 -> 66,339",
         "153,804 Unique Murcko Scaffolds -> Overlap-Allowed CNS Criteria:\nTier 1 (3/3: 16,821) + Tier 2 (2/3: 49,518) = 66,339 Tiered Pool",
         42, "#e0f2fe", "#0284c7"),
        ("Stage 2 — CNS ADMET-AI (CPU)", "66,339 -> 5,018",
         "Chemprop GNN ADMET-AI (validated on 9 AD ref drugs):\n4,875 Oral CNS Pass (T1 1,489 + T2 3,386) + 143 Low-BBB ADCNet Pool",
         38, "#e0f2fe", "#0284c7"),
        ("Stage 3A — Uni-Dock GPU (detail)", "5,018 x 4 = 20,024",
         "7-PDB Redocking Validated (RMSD 0.21–1.09 A; OGA CNNscore 0.98)\n-> Uni-Dock detail (exh=512) on all 5,018 + Off-targets HexB & c-KIT",
         34, "#fef3c7", "#d97706"),
        ("Stage 3B — GNINA 3D CNN + QSAR", "306 Unique -> Top 4 + 2",
         "GNINA v1.3.3 Rescoring (800 pairs) + 4-Target LightGBM QSAR (6,134 acts,\nAUC 0.72–0.90) + Active/Decoy Benchmark (GNINA AUC up to 0.796)",
         31, "#fef3c7", "#d97706"),
        ("Stage 4A — REINVENT 4 Mol2Mol", "20 Seeds -> 2,680 -> 500",
         "20 Diverse Multi-Series Seeds (16 Oral + 3 Near-Miss + MCC950) ->\n2,680 Novel Analogs -> 500 Alert/Furan-Free x 7 Targets (3,500 GNINA)",
         29, "#fef3c7", "#d97706"),
        ("Stage 4B–C — 6-Layer Safety & MD", "144 Safe -> 6 Champions",
         "41-EP ADMET-AI (Tox21 0/12, CYP <=2) + ChEMBL Reverse Off-Target (6/6 LOW)\n+ PubChem 118M (4/6 Novel) + Pfizer 3/75 (6/6) + OpenMM 5 ns MD",
         27, "#dcfce7", "#059669"),
    ]

    y_top = 76.2
    step_y = 10.3
    cx = 25.5  # Funnel center x

    for i, (st_lbl, count_lbl, desc, width, fc, ec) in enumerate(stages):
        y = y_top - i * step_y
        h = 7.0
        # Draw funnel bar
        box = patches.FancyBboxPatch(
            (cx - width / 2, y - h / 2), width, h,
            boxstyle="round,pad=0.35,rounding_size=1.1",
            fc=fc, ec=ec, lw=1.6, zorder=3
        )
        ax.add_patch(box)
        ax.text(cx, y + 1.35, st_lbl, ha="center", va="center",
                fontsize=8.1, fontweight="bold", color="#0f172a", zorder=4)
        ax.text(cx, y - 1.55, count_lbl, ha="center", va="center",
                fontsize=9.2, fontweight="bold", color=ec, zorder=4)

        # Downward connector arrow between funnel stages
        if i < len(stages) - 1:
            ax.annotate(
                "", xy=(cx, y - h / 2 - 2.6), xytext=(cx, y - h / 2 - 0.3),
                arrowprops=dict(arrowstyle="-|>", color="#64748b", lw=1.7), zorder=2
            )

        # Connector line + right-hand description card
        rx_left = 51.0
        rx_w = 47.0
        ax.plot([cx + width / 2 + 0.4, rx_left - 0.4], [y, y], color=ec, lw=1.1, ls="--", alpha=0.75, zorder=2)
        card = patches.FancyBboxPatch(
            (rx_left, y - h / 2 + 0.25), rx_w, h - 0.5,
            boxstyle="round,pad=0.3,rounding_size=0.8",
            fc="#f8fafc", ec="#cbd5e1", lw=0.9, zorder=2
        )
        ax.add_patch(card)
        ax.text(rx_left + 1.0, y, desc, ha="left", va="center", fontsize=7.6, color="#1e293b",
                linespacing=1.35, zorder=4)

    # Bottom highlight strip summarizing Final Deliverables (clean 2-line fit!)
    banner = patches.FancyBboxPatch((2.0, 1.0), 96.0, 6.8, boxstyle="round,pad=0.3,rounding_size=1.0",
                                    fc="#0f172a", ec="#0f172a", lw=1.0, zorder=3)
    ax.add_patch(banner)
    ax.text(
        50.0, 4.4,
        "FINAL OUTPUTS:  4 Oral Screening Winners (Int. Div 0.847)  +  6 REINVENT 4 Champions (97.2% Novel vs ChEMBL 37, Tox21 0/12)\n"
        "Key Breakthrough: MCC950 -> R4_0094 (DILI 0.94->0.31, BBB 0.46->0.86, CA2 Sel +1.74)  +  2 Brain-Shuttle ADCNet Payloads",
        ha="center", va="center", fontsize=8.3, fontweight="bold", color="#f8fafc", linespacing=1.45, zorder=4
    )

    out_p = FIG_DIR / "fig1_funnel.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_p}")


if __name__ == "__main__":
    build_fig1()
