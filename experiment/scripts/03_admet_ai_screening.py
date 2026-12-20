"""
Stage 2: CNS-Focused ADMET-AI Screening (Pretrained Chemprop GNN, Local CPU)
Supports running one or multiple Tiers (e.g., Tier1 & Tier2) into separate,
cleanly labeled directories with per-chunk Parquet checkpointing for safe resume.
"""

import argparse
import gc
import json
import shutil
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from admet_ai import ADMETModel

CONTROL_DRUGS = [
    ("Donepezil", "COc1cc2c(cc1OC)C(=O)C(CC1CCN(Cc3ccccc3)CC1)C2", "Approved AD (BBB+)"),
    ("Rivastigmine", "CCN(C)C(=O)Oc1cccc([C@H](C)N(C)C)c1", "Approved AD (BBB+)"),
    ("Galantamine", "COc1ccc2c3c1O[C@H]1C[C@@H](O)C=C[C@@]31CCN(C)C2", "Approved AD (BBB+)"),
    ("Memantine", "CC12CC3CC(C)(C1)CC(N)(C3)C2", "Approved AD (BBB+)"),
    ("Tacrine", "Nc1c2c(nc3ccccc13)CCCC2", "Withdrawn AD (DILI+)"),
    ("Verubecestat", "C[C@@]1(c2cc(NC(=O)c3ccc(F)cn3)ccc2F)CC(=O)N(C)C(=N)N1", "Clinical BACE1"),
    ("MCC950", "CC(C)c1cc2c(cc1NC(=O)NS(=O)(=O)c1cc(C(C)(C)O)sc1)CC2", "Ref NLRP3"),
    ("Atenolol", "CC(C)NCC(O)COc1ccc(CC(N)=O)cc1", "Neg Control (BBB-)"),
    ("Loperamide", "CN(C)C(=O)C(CCN1CCC(O)(c2ccc(Cl)cc2)CC1)(c1ccccc1)c1ccccc1", "Neg Control (P-gp+)"),
]

KEY_ADMET_COLS = [
    "BBB_Martins",
    "Pgp_Broccatelli",
    "DILI",
    "hERG",
    "AMES",
    "ClinTox",
    "Solubility_AqSolDB",
    "HIA_Hou",
    "Bioavailability_Ma",
    "CYP2D6_Veith",
    "CYP3A4_Veith",
    "CYP2C9_Veith",
    "CYP1A2_Veith",
    "CYP2C19_Veith",
    "Clearance_Hepatocyte_AZ",
    "Half_Life_Obach",
]


def run_tier(model: ADMETModel, ctrl_out: pd.DataFrame, keep_cols: list, tag: str, input_path: Path, out_dir: Path, args):
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    ck_dir = out_dir / "chunks"
    ck_dir.mkdir(parents=True, exist_ok=True)
    Path("results/figures").mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(input_path) if input_path.suffix == ".parquet" else pd.read_csv(input_path)
    n_total = len(df)
    print(f"\n================ [{tag}] Starting ADMET-AI on {n_total:,} compounds ================", flush=True)

    chunk_files = []
    n_chunks = (n_total + args.chunk_size - 1) // args.chunk_size
    for idx in range(n_chunks):
        start = idx * args.chunk_size
        end = min(n_total, start + args.chunk_size)
        ck_path = ck_dir / f"chunk_{idx:03d}.parquet"
        if ck_path.exists():
            print(f"[{tag} Chunk {idx+1:02d}/{n_chunks:02d}] Resuming cached {ck_path.name}", flush=True)
            chunk_files.append(ck_path)
            continue

        sub = df.iloc[start:end].reset_index(drop=True)
        preds = model.predict(smiles=sub["smiles"].tolist()).reset_index(drop=True)
        merged = pd.concat([sub, preds[keep_cols].round(4)], axis=1)
        merged.to_parquet(ck_path, index=False)
        chunk_files.append(ck_path)
        del sub, preds, merged
        gc.collect()

        elapsed = time.time() - t0
        rate = end / max(elapsed, 0.1)
        print(f"[{tag} Chunk {idx+1:02d}/{n_chunks:02d}] {end:>6,}/{n_total:,} done | {elapsed:6.1f}s ({rate:.1f} mol/s)", flush=True)

    full_df = pd.concat([pd.read_parquet(p) for p in chunk_files], ignore_index=True)

    cyp_cols = [c for c in ["CYP2D6_Veith", "CYP3A4_Veith", "CYP2C9_Veith", "CYP1A2_Veith", "CYP2C19_Veith"] if c in full_df.columns]
    full_df["cyp_inhib_count"] = (full_df[cyp_cols] >= 0.5).sum(axis=1)

    pass_bbb = full_df["BBB_Martins"] >= args.bbb_min
    pass_pgp = full_df["Pgp_Broccatelli"] <= args.pgp_max
    pass_dili = full_df["DILI"] <= args.dili_max
    pass_herg = full_df["hERG"] <= args.herg_max
    pass_ames = full_df["AMES"] <= args.ames_max
    pass_sol = full_df["Solubility_AqSolDB"] >= args.sol_min
    pass_cyp = full_df["cyp_inhib_count"] <= 2

    safe_core = pass_dili & pass_herg & pass_ames & pass_sol
    oral_cns_pass = safe_core & pass_bbb & pass_pgp & pass_cyp
    adc_rescue_pool = safe_core & (~(pass_bbb & pass_pgp))

    full_df["cns_admet_score"] = (
        0.30 * full_df["BBB_Martins"]
        + 0.20 * (1.0 - full_df["Pgp_Broccatelli"])
        + 0.20 * (1.0 - full_df["DILI"])
        + 0.15 * (1.0 - full_df["hERG"])
        + 0.10 * (1.0 - full_df["AMES"])
        + 0.05 * (1.0 - full_df["cyp_inhib_count"] / max(len(cyp_cols), 1))
    ).round(4)

    full_df["stage2_status"] = np.where(
        oral_cns_pass,
        "PASS_ORAL_CNS",
        np.where(adc_rescue_pool, "ADC_RESCUE_LOW_BBB", "FAIL_TOX_OR_SOL"),
    )

    passed_df = full_df[oral_cns_pass].sort_values(["cns_admet_score", "cns_mpo", "QED"], ascending=False).reset_index(drop=True)
    adc_df = full_df[adc_rescue_pool].sort_values(["cns_mpo", "QED"], ascending=False).reset_index(drop=True)

    # Save clearly named files inside the tier's dedicated folder
    all_stem = f"01_{tag}_ADMET_전체예측_{len(full_df)}개"
    pass_stem = f"02_{tag}_CNS_ADMET통과_도킹후보_{len(passed_df)}개"
    adc_stem = f"03_{tag}_ADCNet용_저BBB_안전풀_{len(adc_df)}개"

    full_df.to_parquet(out_dir / f"{all_stem}.parquet", index=False)
    full_df.to_csv(out_dir / f"{all_stem}.csv", index=False, encoding="utf-8-sig")

    passed_df.to_parquet(out_dir / f"{pass_stem}.parquet", index=False)
    passed_df.to_csv(out_dir / f"{pass_stem}.csv", index=False, encoding="utf-8-sig")
    if len(passed_df) <= 15000:
        passed_df.to_excel(out_dir / f"{pass_stem}.xlsx", index=False)
    else:
        passed_df.head(5000).to_excel(out_dir / f"{pass_stem}_Top5000.xlsx", index=False)

    adc_df.to_parquet(out_dir / f"{adc_stem}.parquet", index=False)
    adc_df.to_csv(out_dir / f"{adc_stem}.csv", index=False, encoding="utf-8-sig")

    ctrl_out.to_csv(out_dir / f"04_{tag}_대조약물9종_ADMET검증.csv", index=False, encoding="utf-8-sig")

    # Plot validation heatmap + sequential filter funnel for this tier
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=200)

    hm_cols = ["BBB_Martins", "Pgp_Broccatelli", "DILI", "hERG", "AMES"]
    hm_data = ctrl_out[hm_cols].to_numpy()
    risk_aligned = hm_data.copy()
    risk_aligned[:, 0] = 1.0 - risk_aligned[:, 0]
    axes[0].imshow(risk_aligned, cmap="RdYlGn_r", vmin=0.0, vmax=1.0, aspect="auto")
    axes[0].set_xticks(range(len(hm_cols)))
    axes[0].set_xticklabels(["BBB\n(High=Good)", "P-gp\n(Low=Good)", "DILI\n(Low=Good)", "hERG\n(Low=Good)", "AMES\n(Low=Good)"], fontsize=8.5)
    axes[0].set_yticks(range(len(ctrl_out)))
    axes[0].set_yticklabels([f"{r['name']} [{r['group']}]" for _, r in ctrl_out.iterrows()], fontsize=8)
    for i in range(hm_data.shape[0]):
        for j in range(hm_data.shape[1]):
            axes[0].text(j, i, f"{hm_data[i, j]:.2f}", ha="center", va="center", fontsize=8, color="black", fontweight="bold")
    axes[0].set_title("ADMET-AI Benchmark on Reference AD & Control Drugs", fontsize=10.5, fontweight="bold")

    m1 = pass_bbb
    m2 = m1 & pass_pgp
    m3 = m2 & pass_dili
    m4 = m3 & pass_herg
    m5 = m4 & pass_ames
    m6 = oral_cns_pass
    f_labels = [
        f"{tag} Input",
        f"BBB >= {args.bbb_min}",
        f"+ P-gp <= {args.pgp_max}",
        f"+ DILI <= {args.dili_max}",
        f"+ hERG <= {args.herg_max}",
        f"+ AMES <= {args.ames_max}",
        f"+ Sol >= {args.sol_min} & CYP<=2\n(Oral CNS Pass)",
        "ADCNet Rescue Pool\n(Safe, Low BBB/P-gp)",
    ]
    f_counts = [n_total, int(m1.sum()), int(m2.sum()), int(m3.sum()), int(m4.sum()), int(m5.sum()), int(m6.sum()), int(adc_rescue_pool.sum())]
    f_cols = ["#757575", "#4C78A8", "#3B6291", "#2A4B7C", "#54A24B", "#388E3C", "#1B5E20", "#F58518"]
    bars = axes[1].barh(f_labels[::-1], f_counts[::-1], color=f_cols[::-1], alpha=0.9)
    axes[1].set_title(f"Stage 2 CNS-Focused ADMET-AI Filtering ({tag})", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Number of Unique-Scaffold Compounds")
    for bar, v in zip(bars, f_counts[::-1]):
        axes[1].text(v + n_total * 0.015, bar.get_y() + bar.get_height() / 2, f"{v:,} ({v/n_total*100:.1f}%)", va="center", fontsize=8, fontweight="bold")
    axes[1].set_xlim(0, n_total * 1.38)
    axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    fig_local = out_dir / f"06_{tag}_ADMET_시각화.png"
    plt.savefig(fig_local, dpi=200)
    plt.close()

    fig_results = Path(f"results/figures/fig2c_{tag.lower()}_admet.png")
    shutil.copy2(fig_local, fig_results)

    elapsed_total = round(time.time() - t0, 2)
    summary = {
        "tag": tag,
        "input_file": str(input_path),
        "input_count": n_total,
        "thresholds": {
            "BBB_Martins_min": args.bbb_min,
            "Pgp_Broccatelli_max": args.pgp_max,
            "DILI_max": args.dili_max,
            "hERG_max": args.herg_max,
            "AMES_max": args.ames_max,
            "Solubility_AqSolDB_min": args.sol_min,
            "CYP_inhib_max": 2,
        },
        "step_counts": {
            "pass_bbb": int(m1.sum()),
            "pass_bbb_pgp": int(m2.sum()),
            "pass_bbb_pgp_dili": int(m3.sum()),
            "pass_bbb_pgp_dili_herg": int(m4.sum()),
            "pass_bbb_pgp_dili_herg_ames": int(m5.sum()),
            "pass_oral_cns_final": int(len(passed_df)),
            "adc_rescue_pool_low_bbb_safe": int(len(adc_df)),
        },
        "passed_means": {
            "BBB_Martins": round(float(passed_df["BBB_Martins"].mean()), 4) if len(passed_df) else None,
            "Pgp_Broccatelli": round(float(passed_df["Pgp_Broccatelli"].mean()), 4) if len(passed_df) else None,
            "DILI": round(float(passed_df["DILI"].mean()), 4) if len(passed_df) else None,
            "hERG": round(float(passed_df["hERG"].mean()), 4) if len(passed_df) else None,
            "AMES": round(float(passed_df["AMES"].mean()), 4) if len(passed_df) else None,
            "Solubility_AqSolDB": round(float(passed_df["Solubility_AqSolDB"].mean()), 4) if len(passed_df) else None,
            "cns_admet_score": round(float(passed_df["cns_admet_score"].mean()), 4) if len(passed_df) else None,
        },
        "elapsed_seconds": elapsed_total,
        "out_dir": str(out_dir),
        "outputs": {
            "all_admet_parquet": str(out_dir / f"{all_stem}.parquet"),
            "oral_cns_passed_parquet": str(out_dir / f"{pass_stem}.parquet"),
            "oral_cns_passed_csv": str(out_dir / f"{pass_stem}.csv"),
            "adc_rescue_parquet": str(out_dir / f"{adc_stem}.parquet"),
            "figure": str(fig_local),
            "results_figure": str(fig_results),
        },
    }
    (out_dir / f"05_{tag}_ADMET_요약.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    Path(f"results/stage2_{tag.lower()}_admet_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[{tag}] DONE in {elapsed_total}s -> Oral CNS Pass: {len(passed_df):,} | ADCNet Rescue Pool: {len(adc_df):,}", flush=True)
    del full_df, passed_df, adc_df
    gc.collect()
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiers", nargs="+", default=["Tier1", "Tier2"], choices=["Tier1", "Tier2"])
    parser.add_argument("--chunk-size", type=int, default=2000)
    parser.add_argument("--bbb-min", type=float, default=0.70)
    parser.add_argument("--pgp-max", type=float, default=0.50)
    parser.add_argument("--dili-max", type=float, default=0.50)
    parser.add_argument("--herg-max", type=float, default=0.50)
    parser.add_argument("--ames-max", type=float, default=0.50)
    parser.add_argument("--sol-min", type=float, default=-4.5)
    args = parser.parse_args()

    print("Loading ADMET-AI model (CPU)...", flush=True)
    model = ADMETModel()

    # 1. Benchmark 9 control drugs once
    ctrl_df = pd.DataFrame(CONTROL_DRUGS, columns=["name", "smiles", "group"])
    ctrl_pred = model.predict(smiles=ctrl_df["smiles"].tolist()).reset_index(drop=True)
    keep_cols = [c for c in KEY_ADMET_COLS if c in ctrl_pred.columns]
    ctrl_out = pd.concat([ctrl_df, ctrl_pred[keep_cols].round(4)], axis=1)
    Path("results").mkdir(parents=True, exist_ok=True)
    ctrl_out.to_csv("results/reference_drugs_admet_ai.csv", index=False, encoding="utf-8-sig")

    print("\n=== Control Drugs ADMET-AI Verification ===")
    disp_cols = [c for c in ["name", "group", "BBB_Martins", "Pgp_Broccatelli", "DILI", "hERG", "AMES", "Solubility_AqSolDB"] if c in ctrl_out.columns]
    print(ctrl_out[disp_cols].to_string(index=False), flush=True)

    tier_specs = {
        "Tier1": (
            Path("data/classified/05_Tier1_기준234_모두만족_교집합_16821개.parquet"),
            Path("data/stage2_Tier1_3of3"),
        ),
        "Tier2": (
            Path("data/classified/06_Tier2_기준2개만족_49518개.parquet"),
            Path("data/stage2_Tier2_2of3"),
        ),
    }

    combined = {}
    for t in args.tiers:
        in_p, out_d = tier_specs[t]
        combined[t] = run_tier(model, ctrl_out, keep_cols, t, in_p, out_d, args)

    Path("results/stage2_combined_summary.json").write_text(
        json.dumps(combined, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== ALL REQUESTED TIERS COMPLETED ===", flush=True)


if __name__ == "__main__":
    main()
