"""
Stage 1b: Criterion 1 (Unique Murcko Scaffold) + Independent Overlap Classification
for Criteria 2 (Kelder CNS BBB), 3 (Lead-like QED/SA), and 4 (Top CNS MPO >= 5.5).
Exports clearly named Parquet/CSV/Excel lists and an overlap summary figure.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    in_path = Path("data/processed/stage1_cns_elite_clean.parquet")
    out_dir = Path("data/classified")
    out_dir.mkdir(parents=True, exist_ok=True)
    Path("results/figures").mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(in_path)
    n_elite = len(df)

    # Criterion 1: Keep 1 best molecule per unique Murcko scaffold
    df1 = (
        df.sort_values(["cns_mpo", "QED", "SA_Score"], ascending=[False, False, True])
        .drop_duplicates(subset=["murcko_scaffold"])
        .reset_index(drop=True)
    )

    # Independent overlap flags for Criteria 2, 3, 4
    df1["pass_c2_kelder_bbb"] = (
        (df1["TPSA"] <= 70.0)
        & (df1["HBD"] <= 1)
        & (df1["MW"] >= 220.0)
        & (df1["MW"] <= 420.0)
        & (df1["LogP"] >= 1.0)
        & (df1["LogP"] <= 4.0)
    )
    df1["pass_c3_leadlike"] = (df1["QED"] >= 0.80) & (df1["SA_Score"] <= 3.0)
    df1["pass_c4_mpo55"] = df1["cns_mpo"] >= 5.5

    df1["criteria_passed_count"] = (
        df1["pass_c2_kelder_bbb"].astype(int)
        + df1["pass_c3_leadlike"].astype(int)
        + df1["pass_c4_mpo55"].astype(int)
    )
    tier_map = {3: "Tier1_3of3", 2: "Tier2_2of3", 1: "Tier3_1of3", 0: "Tier4_0of3"}
    df1["tier"] = df1["criteria_passed_count"].map(tier_map)

    # Slices
    df_c2 = df1[df1["pass_c2_kelder_bbb"]].reset_index(drop=True)
    df_c3 = df1[df1["pass_c3_leadlike"]].reset_index(drop=True)
    df_c4 = df1[df1["pass_c4_mpo55"]].reset_index(drop=True)
    df_t1 = df1[df1["criteria_passed_count"] == 3].reset_index(drop=True)
    df_t2 = df1[df1["criteria_passed_count"] == 2].reset_index(drop=True)

    # Save with clear Korean-labeled filenames (Parquet + CSV; Tier 1 also XLSX)
    exports = [
        (f"01_기준1_고유스캐폴드_전체_{len(df1)}개", df1, False),
        (f"02_기준2_Kelder_BBB최적구간_{len(df_c2)}개", df_c2, False),
        (f"03_기준3_LeadLike_QED080_SA30_{len(df_c3)}개", df_c3, False),
        (f"04_기준4_최상위_CNSMPO55_{len(df_c4)}개", df_c4, False),
        (f"05_Tier1_기준234_모두만족_교집합_{len(df_t1)}개", df_t1, True),
        (f"06_Tier2_기준2개만족_{len(df_t2)}개", df_t2, False),
    ]

    saved_files = {}
    for stem, sub_df, save_xlsx in exports:
        pq_path = out_dir / f"{stem}.parquet"
        csv_path = out_dir / f"{stem}.csv"
        sub_df.to_parquet(pq_path, index=False)
        sub_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        saved_files[stem] = {"rows": len(sub_df), "parquet": str(pq_path), "csv": str(csv_path)}
        if save_xlsx:
            xlsx_path = out_dir / f"{stem}.xlsx"
            sub_df.to_excel(xlsx_path, index=False)
            saved_files[stem]["xlsx"] = str(xlsx_path)
        print(f"[SAVED] {stem} ({len(sub_df):,} rows)")

    # Exact 8-way combination breakdown for UpSet-style chart
    c2 = df1["pass_c2_kelder_bbb"]
    c3 = df1["pass_c3_leadlike"]
    c4 = df1["pass_c4_mpo55"]
    combos = [
        ("C2 + C3 + C4\n(Tier 1: All 3)", int((c2 & c3 & c4).sum()), "#2E7D32"),
        ("C2 + C4 only\n(BBB + MPO>=5.5)", int((c2 & ~c3 & c4).sum()), "#4C78A8"),
        ("C2 + C3 only\n(BBB + Lead-like)", int((c2 & c3 & ~c4).sum()), "#5B8EC9"),
        ("C3 + C4 only\n(Lead + MPO>=5.5)", int((~c2 & c3 & c4).sum()), "#72B7B2"),
        ("C2 only\n(Kelder BBB)", int((c2 & ~c3 & ~c4).sum()), "#A0CBE8"),
        ("C4 only\n(MPO>=5.5)", int((~c2 & ~c3 & c4).sum()), "#B6D7E8"),
        ("C3 only\n(Lead-like)", int((~c2 & c3 & ~c4).sum()), "#C7E9C0"),
        ("None (0/3)\n(Elite Clean base)", int((~c2 & ~c3 & ~c4).sum()), "#BDBDBD"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), dpi=200)

    # Left: Individual criterion counts (overlap allowed)
    ind_labels = [
        "Criterion 1:\nUnique Scaffolds\n(Total Pool)",
        "Criterion 2:\nKelder CNS BBB\n(TPSA<=70, HBD<=1)",
        "Criterion 3:\nLead-Like\n(QED>=0.80, SA<=3.0)",
        "Criterion 4:\nTop CNS MPO\n(MPO >= 5.5)",
        "Tier 1 (All 3):\nC2 ∩ C3 ∩ C4",
    ]
    ind_vals = [len(df1), len(df_c2), len(df_c3), len(df_c4), len(df_t1)]
    ind_cols = ["#757575", "#4C78A8", "#F58518", "#B279A2", "#2E7D32"]
    b1 = axes[0].barh(ind_labels[::-1], ind_vals[::-1], color=ind_cols[::-1], alpha=0.9)
    axes[0].set_title("Independent Criteria Classification (Overlap Allowed)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Number of Unique-Scaffold Compounds")
    for bar, v in zip(b1, ind_vals[::-1]):
        pct = v / len(df1) * 100
        axes[0].text(v + 2000, bar.get_y() + bar.get_height() / 2, f"{v:,} ({pct:.1f}%)", va="center", fontsize=8.5, fontweight="bold")
    axes[0].set_xlim(0, len(df1) * 1.28)
    axes[0].grid(axis="x", alpha=0.3)

    # Right: Exact 8-way overlap breakdown
    c_labels = [x[0] for x in combos]
    c_vals = [x[1] for x in combos]
    c_cols = [x[2] for x in combos]
    b2 = axes[1].barh(c_labels[::-1], c_vals[::-1], color=c_cols[::-1], alpha=0.92)
    axes[1].set_title("Exact Criteria Intersection Breakdown (n = 153,804)", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Number of Compounds")
    for bar, v in zip(b2, c_vals[::-1]):
        axes[1].text(v + 500, bar.get_y() + bar.get_height() / 2, f"{v:,}", va="center", fontsize=8.5, fontweight="bold")
    axes[1].set_xlim(0, max(c_vals) * 1.22)
    axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    fig_path = Path("results/figures/fig2b_criteria_overlap.png")
    plt.savefig(fig_path, dpi=200)
    plt.close()

    summary = {
        "input_elite_clean": n_elite,
        "criterion1_unique_scaffolds": len(df1),
        "independent_counts": {
            "criterion2_kelder_bbb": len(df_c2),
            "criterion3_leadlike": len(df_c3),
            "criterion4_mpo55": len(df_c4),
        },
        "tier_counts": {
            "Tier1_3of3": int((df1["criteria_passed_count"] == 3).sum()),
            "Tier2_2of3": int((df1["criteria_passed_count"] == 2).sum()),
            "Tier3_1of3": int((df1["criteria_passed_count"] == 1).sum()),
            "Tier4_0of3": int((df1["criteria_passed_count"] == 0).sum()),
        },
        "figure": str(fig_path),
        "saved_files": saved_files,
    }
    Path("results/stage1b_classification_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nSaved figure -> {fig_path}")
    print("Saved summary -> results/stage1b_classification_summary.json")


if __name__ == "__main__":
    main()
