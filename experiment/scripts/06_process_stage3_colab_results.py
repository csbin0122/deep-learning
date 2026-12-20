"""
Stage 3-4 Post-Processor: Unpacks stage3_colab_results.zip downloaded from Google Colab T4 GPU,
splits results cleanly into dedicated Tier 1 / Tier 2 / ADCNet folders, computes advanced
medicinal-chemistry metrics (LE, LipE, ddG/dCNN selectivity, Dual-Target Pareto, Internal Diversity),
and generates publication-grade matplotlib figures (fig3, fig4, fig5) + stage3_final_summary.json.
"""

import argparse
import json
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Draw

RDLogger.DisableLog("rdApp.*")


def internal_diversity(smiles_list: list) -> float:
    fps = []
    for s in smiles_list:
        m = Chem.MolFromSmiles(str(s))
        if m is not None:
            fps.append(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048))
    if len(fps) < 2:
        return 0.0
    sims = []
    for i in range(len(fps)):
        s_row = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :])
        sims.extend(s_row)
    return round(1.0 - float(np.mean(sims)), 4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-zip",
        default=r"C:\Users\csbin\Downloads\stage3_colab_results.zip",
        help="Path to stage3_colab_results.zip downloaded from Google Colab",
    )
    args = parser.parse_args()

    res_zip = Path(args.results_zip)
    if not res_zip.exists():
        # Also check inside data/stage3_Colab_GPU패키지/
        alt = Path("data/stage3_Colab_GPU패키지/stage3_colab_results.zip")
        if alt.exists():
            res_zip = alt
        else:
            raise FileNotFoundError(f"Could not find {res_zip} or {alt}. Download stage3_colab_results.zip from Colab first.")

    raw_out = Path("data/stage3_Colab_GPU패키지/extracted_results")
    raw_out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(res_zip, "r") as zf:
        zf.extractall(raw_out)

    ud_df = pd.read_parquet(raw_out / "unidock_all_5018_with_offtarget.parquet")
    gn_df = pd.read_csv(raw_out / "gnina_all_scores.csv")
    gn_ref = pd.read_csv(raw_out / "gnina_ref_scores.csv")

    # Pivot GNINA scores by target onto ud_df
    piv_cnn_aff = gn_df.pivot(index="chembl_id", columns="target", values="CNNaffinity").add_prefix("CNNaff_")
    piv_cnn_sc = gn_df.pivot(index="chembl_id", columns="target", values="CNNscore").add_prefix("CNNscore_")
    piv_min_aff = gn_df.pivot(index="chembl_id", columns="target", values="gnina_minimizedAffinity").add_prefix("GNINA_dG_")

    merged = ud_df.merge(piv_cnn_aff, on="chembl_id", how="left")
    merged = merged.merge(piv_cnn_sc, on="chembl_id", how="left")
    merged = merged.merge(piv_min_aff, on="chembl_id", how="left")

    # Advanced metrics: LipE (CNNaffinity - LogP) and GNINA Selectivity (higher dCNN = better Main selectivity)
    for tk in ["NLRP3", "OGA", "RIPK1", "CSF1R"]:
        c_col = f"CNNaff_{tk}"
        if c_col in merged.columns:
            merged[f"LipE_{tk}"] = (merged[c_col] - merged["LogP"]).round(3)

    if "CNNaff_OGA" in merged.columns and "CNNaff_HexB" in merged.columns:
        merged["dCNN_OGA_vs_HexB"] = (merged["CNNaff_OGA"] - merged["CNNaff_HexB"]).round(3)
    if "CNNaff_CSF1R" in merged.columns and "CNNaff_cKIT" in merged.columns:
        merged["dCNN_CSF1R_vs_cKIT"] = (merged["CNNaff_CSF1R"] - merged["CNNaff_cKIT"]).round(3)

    # GNINA Dual-Target balanced score (min CNNaffinity across pairs)
    pairs = [("NLRP3", "RIPK1"), ("RIPK1", "CSF1R"), ("NLRP3", "CSF1R"), ("NLRP3", "OGA"), ("OGA", "RIPK1"), ("OGA", "CSF1R")]
    for a, b in pairs:
        ca, cb = f"CNNaff_{a}", f"CNNaff_{b}"
        if ca in merged.columns and cb in merged.columns:
            merged[f"gnina_dual_{a}_{b}"] = np.minimum(merged[ca], merged[cb]).round(3)

    # 1. Save cleanly into dedicated Tier 1, Tier 2, and ADCNet folders
    d_t1 = Path("data/stage3_Tier1_3of3")
    d_t2 = Path("data/stage3_Tier2_2of3")
    d_adc = Path("data/stage3_ADCNet_저BBB풀")
    for d in (d_t1, d_t2, d_adc):
        d.mkdir(parents=True, exist_ok=True)

    t1 = merged[merged["source_group"] == "Tier1_Oral"].reset_index(drop=True)
    t2 = merged[merged["source_group"] == "Tier2_Oral"].reset_index(drop=True)
    adc = merged[merged["source_group"].str.endswith("ADC")].reset_index(drop=True)

    t1.to_parquet(d_t1 / f"01_Tier1_전체3D도킹_{len(t1)}개.parquet", index=False)
    t1.to_csv(d_t1 / f"01_Tier1_전체3D도킹_{len(t1)}개.csv", index=False, encoding="utf-8-sig")
    t1.to_excel(d_t1 / f"01_Tier1_전체3D도킹_{len(t1)}개.xlsx", index=False)

    t2.to_parquet(d_t2 / f"01_Tier2_전체3D도킹_{len(t2)}개.parquet", index=False)
    t2.to_csv(d_t2 / f"01_Tier2_전체3D도킹_{len(t2)}개.csv", index=False, encoding="utf-8-sig")
    t2.to_excel(d_t2 / f"01_Tier2_전체3D도킹_{len(t2)}개.xlsx", index=False)

    # ADCNet rescue top hits (strongest binding across 4 main targets despite low BBB)
    adc["best_main_vina"] = adc[["vina_NLRP3", "vina_OGA", "vina_RIPK1", "vina_CSF1R"]].min(axis=1)
    adc = adc.sort_values("best_main_vina").reset_index(drop=True)
    adc.to_parquet(d_adc / f"01_ADCNet_저BBB_도킹결과_{len(adc)}개.parquet", index=False)
    adc.to_csv(d_adc / f"01_ADCNet_저BBB_도킹결과_{len(adc)}개.csv", index=False, encoding="utf-8-sig")
    adc.to_excel(d_adc / f"01_ADCNet_저BBB_도킹결과_{len(adc)}개.xlsx", index=False)
    adc.head(15).to_csv(d_adc / "02_ADCNet_투입용_상위15개.csv", index=False, encoding="utf-8-sig")

    # 2. Identify overall winning Top Candidates per strategy (across Oral Tier1 + Tier2)
    oral = merged[merged["source_group"].str.endswith("Oral")].copy()
    winners = []

    # Strategy 3: Next-gen Neuroinflammation (NLRP3)
    w_nlrp3 = oral.dropna(subset=["CNNaff_NLRP3"]).sort_values(["CNNaff_NLRP3", "CNNscore_NLRP3", "cns_admet_score"], ascending=False).head(1)
    if len(w_nlrp3):
        r = w_nlrp3.iloc[0].to_dict(); r["selected_strategy"] = "Strategy3_NLRP3_Neuroinflammation"; winners.append(r)

    # Strategy 1A: Selective OGA (high OGA CNNaff + positive dCNN_OGA_vs_HexB)
    s1a = oral.dropna(subset=["CNNaff_OGA", "dCNN_OGA_vs_HexB"])
    s1a = s1a[s1a["dCNN_OGA_vs_HexB"] > 0].sort_values(["CNNaff_OGA", "dCNN_OGA_vs_HexB"], ascending=False).head(1)
    if len(s1a):
        r = s1a.iloc[0].to_dict(); r["selected_strategy"] = "Strategy1A_Selective_OGA_vs_HexB"; winners.append(r)

    # Strategy 1B: Selective CSF1R (high CSF1R CNNaff + positive dCNN_CSF1R_vs_cKIT)
    s1b = oral.dropna(subset=["CNNaff_CSF1R", "dCNN_CSF1R_vs_cKIT"])
    s1b = s1b[s1b["dCNN_CSF1R_vs_cKIT"] > 0].sort_values(["CNNaff_CSF1R", "dCNN_CSF1R_vs_cKIT"], ascending=False).head(1)
    if len(s1b):
        r = s1b.iloc[0].to_dict(); r["selected_strategy"] = "Strategy1B_Selective_CSF1R_vs_cKIT"; winners.append(r)

    # Strategy 2: Best Dual-Target across ALL 6 pairs
    best_pair, best_val, best_row = None, -1e9, None
    for a, b in pairs:
        col = f"gnina_dual_{a}_{b}"
        if col in oral.columns and oral[col].notna().any():
            top_r = oral.dropna(subset=[col]).sort_values([col, "cns_admet_score"], ascending=False).iloc[0]
            if top_r[col] > best_val:
                best_val = float(top_r[col]); best_pair = f"{a}+{b}"; best_row = top_r.to_dict()
    if best_row is not None:
        best_row["selected_strategy"] = f"Strategy2_DualTarget_{best_pair}"
        winners.append(best_row)

    win_df = pd.DataFrame(winners)
    Path("results/figures").mkdir(parents=True, exist_ok=True)
    win_df.to_csv("results/top_candidates.csv", index=False, encoding="utf-8-sig")
    win_df.to_excel("results/top_candidates.xlsx", index=False)
    gn_ref.to_csv("results/gnina_ref_scores.csv", index=False, encoding="utf-8-sig")

    # 3. Generate fig3: Multi-target GNINA heatmap & Selectivity/Dual-target scatter
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=200)
    top20 = oral.dropna(subset=["CNNaff_NLRP3", "CNNaff_OGA", "CNNaff_RIPK1", "CNNaff_CSF1R"]).copy()
    if len(top20) > 0:
        top20["mean_cnn"] = top20[["CNNaff_NLRP3", "CNNaff_OGA", "CNNaff_RIPK1", "CNNaff_CSF1R"]].mean(axis=1)
        top20 = top20.sort_values("mean_cnn", ascending=False).head(15)
        hm = top20[["CNNaff_NLRP3", "CNNaff_OGA", "CNNaff_RIPK1", "CNNaff_CSF1R"]].to_numpy()
        im = axes[0].imshow(hm, cmap="viridis", aspect="auto")
        axes[0].set_xticks(range(4)); axes[0].set_xticklabels(["NLRP3", "OGA", "RIPK1", "CSF1R"], fontsize=9)
        axes[0].set_yticks(range(len(top20))); axes[0].set_yticklabels(top20["chembl_id"].tolist(), fontsize=7.5)
        axes[0].set_title("Top 15 Multi-Target GNINA CNNaffinity", fontsize=10, fontweight="bold")
        plt.colorbar(im, ax=axes[0], fraction=0.046)

    # Middle: Off-target selectivity (CSF1R vs c-KIT)
    sub_sel = oral.dropna(subset=["CNNaff_CSF1R", "CNNaff_cKIT"])
    if len(sub_sel) > 0:
        axes[1].scatter(sub_sel["CNNaff_cKIT"], sub_sel["CNNaff_CSF1R"], c=sub_sel["BBB_Martins"], cmap="RdYlGn", alpha=0.8, s=28)
        mn = min(sub_sel["CNNaff_cKIT"].min(), sub_sel["CNNaff_CSF1R"].min())
        mx = max(sub_sel["CNNaff_cKIT"].max(), sub_sel["CNNaff_CSF1R"].max())
        axes[1].plot([mn, mx], [mn, mx], "k--", linewidth=1.2, label="Equal Affinity")
        axes[1].set_xlabel("Off-target c-KIT CNNaffinity (Lower=Safer)")
        axes[1].set_ylabel("Main CSF1R CNNaffinity (Higher=Better)")
        axes[1].set_title("Selectivity: CSF1R vs c-KIT", fontsize=10, fontweight="bold")
        axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)

    # Right: Dual-Target Pareto (NLRP3 vs RIPK1)
    sub_dual = oral.dropna(subset=["CNNaff_NLRP3", "CNNaff_RIPK1"])
    if len(sub_dual) > 0:
        sc = axes[2].scatter(sub_dual["CNNaff_NLRP3"], sub_dual["CNNaff_RIPK1"], c=sub_dual["cns_admet_score"], cmap="plasma", alpha=0.8, s=28)
        axes[2].set_xlabel("NLRP3 CNNaffinity")
        axes[2].set_ylabel("RIPK1 CNNaffinity")
        axes[2].set_title("Dual-Target Space (NLRP3 vs RIPK1)", fontsize=10, fontweight="bold")
        plt.colorbar(sc, ax=axes[2], label="CNS-ADMET Score", fraction=0.046)
        axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("results/figures/fig3_target_matrix.png", dpi=200)
    plt.close()

    # 4. Generate fig4: ADMET Radar Chart (Donepezil vs Winners)
    ctrl_admet = pd.read_csv("results/reference_drugs_admet_ai.csv")
    don = ctrl_admet[ctrl_admet["name"] == "Donepezil"].iloc[0]
    axes_labels = ["BBB", "Non-Pgp", "Non-DILI", "Non-hERG", "Non-AMES", "QED"]
    angles = np.linspace(0, 2 * np.pi, len(axes_labels), endpoint=False).tolist()
    angles += angles[:1]

    fig = plt.figure(figsize=(6.8, 6.2), dpi=200)
    ax = fig.add_subplot(111, polar=True)
    don_vals = [don["BBB_Martins"], 1 - don["Pgp_Broccatelli"], 1 - don["DILI"], 1 - don["hERG"], 1 - don["AMES"], 0.748]
    don_vals += don_vals[:1]
    ax.plot(angles, don_vals, "k--", linewidth=2, label="Donepezil (Ref AD Drug)")
    ax.fill(angles, don_vals, color="gray", alpha=0.12)

    palette = ["#E45756", "#4C78A8", "#54A24B", "#F58518"]
    for idx, (_, r) in enumerate(win_df.iterrows()):
        vals = [r["BBB_Martins"], 1 - r["Pgp_Broccatelli"], 1 - r["DILI"], 1 - r["hERG"], 1 - r["AMES"], r["QED"]]
        vals += vals[:1]
        lbl = f"{r['chembl_id']} ({r['selected_strategy'].split('_')[1]})"
        ax.plot(angles, vals, linewidth=2, color=palette[idx % len(palette)], label=lbl)
        ax.fill(angles, vals, color=palette[idx % len(palette)], alpha=0.10)

    ax.set_xticks(angles[:-1]); ax.set_xticklabels(axes_labels, fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_title("CNS-ADMET Profile: Final Candidates vs Donepezil", fontsize=11, fontweight="bold", pad=18)
    ax.legend(loc="upper right", bbox_to_anchor=(1.32, 1.12), fontsize=8)
    plt.tight_layout()
    plt.savefig("results/figures/fig4_admet_radar.png", dpi=200)
    plt.close()

    # 5. Generate fig5: 2D Structure Cards of Winning Candidates
    mols = [Chem.MolFromSmiles(s) for s in win_df["smiles"]]
    legends = [f"{r['chembl_id']}\n{r['selected_strategy'].replace('_',' ')}\nMPO={r['cns_mpo']:.2f}, BBB={r['BBB_Martins']:.2f}" for _, r in win_df.iterrows()]
    if mols:
        img = Draw.MolsToGridImage(mols, molsPerRow=2, subImgSize=(420, 320), legends=legends)
        img.save("results/figures/fig5_candidates_2d.png")

    # 6. Save Stage 3 summary JSON (including Internal Diversity!)
    gnina_cids = gn_df["chembl_id"].unique().tolist()
    gnina_smiles = merged[merged["chembl_id"].isin(gnina_cids)]["smiles"].tolist()
    summary = {
        "total_docked_unidock": int(len(merged)),
        "tier1_oral_docked": int(len(t1)),
        "tier2_oral_docked": int(len(t2)),
        "adc_rescue_docked": int(len(adc)),
        "gnina_unique_compounds_evaluated": len(gnina_cids),
        "gnina_total_target_pairs_evaluated": int(len(gn_df)),
        "internal_diversity_gnina_pool": internal_diversity(gnina_smiles[:300]),
        "internal_diversity_final_winners": internal_diversity(win_df["smiles"].tolist()),
        "best_dual_target_pair": best_pair,
        "winners_count": int(len(win_df)),
        "winners_preview": win_df[["selected_strategy", "chembl_id", "source_group", "cns_mpo", "BBB_Martins", "DILI", "hERG"]].to_dict(orient="records"),
    }
    Path("results/stage3_final_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== Stage 3 Post-Processing Complete ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
