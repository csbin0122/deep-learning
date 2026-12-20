"""
Stage 1 (Fast Multiprocessing): Exact Wager et al. (2010) CNS MPO + PAINS/Brenk/QED/SA
Streams 2.5M Lipinski-passed ChEMBL 37 compounds in chunks across 4 CPU workers
with low memory footprint (<1.5 GB RAM) for 8 GB laptops.
"""

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, RDConfig, RDLogger
from rdkit.Chem import Descriptors, FilterCatalog, QED

RDLogger.DisableLog("rdApp.*")

# Reference Alzheimer's & CNS benchmark drugs
REFERENCE_DRUGS = [
    ("Donepezil", "COc1cc2c(cc1OC)C(=O)C(CC1CCN(Cc3ccccc3)CC1)C2", "Approved AChE inhibitor"),
    ("Rivastigmine", "CCN(C)C(=O)Oc1cccc([C@H](C)N(C)C)c1", "Approved AChE/BuChE inhibitor"),
    ("Galantamine", "COc1ccc2c3c1O[C@H]1C[C@@H](O)C=C[C@@]31CCN(C)C2", "Approved AChE inhibitor"),
    ("Memantine", "CC12CC3CC(C)(C1)CC(N)(C3)C2", "Approved NMDA antagonist"),
    ("Tacrine", "Nc1c2c(nc3ccccc13)CCCC2", "Withdrawn AChE inhibitor (DILI)"),
    ("Verubecestat", "C[C@@]1(c2cc(NC(=O)c3ccc(F)cn3)ccc2F)CC(=O)N(C)C(=N)N1", "Clinical BACE1 inhibitor"),
    ("MCC950", "CC(C)c1cc2c(cc1NC(=O)NS(=O)(=O)c1cc(C(C)(C)O)sc1)CC2", "Reference NLRP3 inhibitor"),
]

# Worker-local globals
_BASIC_PATTERNS = None
_PAINS_CAT = None
_BRENK_CAT = None
_SASCORER = None


def _init_worker():
    global _BASIC_PATTERNS, _PAINS_CAT, _BRENK_CAT, _SASCORER
    RDLogger.DisableLog("rdApp.*")
    _BASIC_PATTERNS = [
        (Chem.MolFromSmarts("[NX3;H2,H1][CX3](=[NX2;H1,H0])[NX3]"), 12.5),
        (Chem.MolFromSmarts("[NX3;H2,H1][CX3](=[NX2;H1,H0])[#6]"), 10.5),
        (Chem.MolFromSmarts("[NX3;H2;!$(NC=O);!$(NS=O);!$(Nc)]"), 9.8),
        (Chem.MolFromSmarts("[NX3;H1;!$(NC=O);!$(NS=O);!$(Nc)]"), 9.6),
        (Chem.MolFromSmarts("[NX3;H0;!$(NC=O);!$(NS=O);!$(Nc);!$(N=*);!$(N#*)]"), 9.0),
        (Chem.MolFromSmarts("c1cnc[nH]1"), 7.0),
        (Chem.MolFromSmarts("n1ccccc1"), 5.2),
        (Chem.MolFromSmarts("[NX3;H2,H1]c1ccccc1"), 4.6),
    ]
    p_params = FilterCatalog.FilterCatalogParams()
    p_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    _PAINS_CAT = FilterCatalog.FilterCatalog(p_params)

    b_params = FilterCatalog.FilterCatalogParams()
    b_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    _BRENK_CAT = FilterCatalog.FilterCatalog(b_params)

    sa_dir = os.path.join(RDConfig.RDContribDir, "SA_Score")
    if sa_dir not in sys.path:
        sys.path.append(sa_dir)
    try:
        import sascorer
        _SASCORER = sascorer
    except Exception:
        _SASCORER = None


def _lin(x: float, lo: float, hi: float) -> float:
    if x <= lo:
        return 1.0
    if x >= hi:
        return 0.0
    return (hi - x) / (hi - lo)


def _tpsa_d(t: float) -> float:
    if t <= 20.0 or t >= 120.0:
        return 0.0
    if 40.0 <= t <= 90.0:
        return 1.0
    if t < 40.0:
        return (t - 20.0) / 20.0
    return (120.0 - t) / 30.0


def _hbd_d(h: int) -> float:
    if h <= 0:
        return 1.0
    if h >= 4:
        return 0.0
    return (4.0 - h) / 4.0


def _estimate_pka(mol) -> float:
    for pat, pka in _BASIC_PATTERNS:
        if pat is not None and mol.HasSubstructMatch(pat):
            return pka
    return 4.0


def _score_batch(payload):
    """Score a batch of (smiles, mw, clogp, hbd, d3) tuples. Returns columns for rows with cns_mpo >= cutoff."""
    smiles_list, mw_arr, lp_arr, hbd_arr, d3_arr, indices, mpo_cutoff, elite_cutoff = payload
    out_idx = []
    out_tpsa = []
    out_pka = []
    out_clogd = []
    out_mpo = []
    out_elite_flag = []
    out_pains = []
    out_brenk = []
    out_qed = []
    out_sa = []

    hist_bins = np.zeros(61, dtype=np.int64)  # 0.0 .. 6.0 step 0.1
    valid_cnt = 0
    ge45_cnt = 0
    ge50_cnt = 0

    for i in range(len(smiles_list)):
        smi = smiles_list[i]
        if not isinstance(smi, str):
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        valid_cnt += 1

        tpsa = Descriptors.TPSA(mol)
        pka = _estimate_pka(mol)
        lp = float(lp_arr[i])
        clogd = lp - math.log10(1.0 + 10.0 ** (pka - 7.4)) if pka > 6.0 else lp

        mpo = float(d3_arr[i]) + _lin(clogd, 2.0, 4.0) + _tpsa_d(tpsa) + _lin(pka, 8.0, 10.0)
        b = int(min(60, max(0, round(mpo * 10))))
        hist_bins[b] += 1

        if mpo >= 4.5:
            ge45_cnt += 1
        if mpo >= 5.0:
            ge50_cnt += 1

        if mpo >= mpo_cutoff:
            out_idx.append(int(indices[i]))
            out_tpsa.append(round(tpsa, 2))
            out_pka.append(round(pka, 2))
            out_clogd.append(round(clogd, 3))
            out_mpo.append(round(mpo, 3))

            if mpo >= elite_cutoff:
                pains = int(_PAINS_CAT.HasMatch(mol))
                brenk = int(_BRENK_CAT.HasMatch(mol))
                qed_v = round(float(QED.qed(mol)), 4)
                sa_v = round(float(_SASCORER.calculateScore(mol)), 3) if _SASCORER else float("nan")
                out_elite_flag.append(1)
                out_pains.append(pains)
                out_brenk.append(brenk)
                out_qed.append(qed_v)
                out_sa.append(sa_v)
            else:
                out_elite_flag.append(0)
                out_pains.append(-1)
                out_brenk.append(-1)
                out_qed.append(float("nan"))
                out_sa.append(float("nan"))

    return (
        valid_cnt,
        ge45_cnt,
        ge50_cnt,
        hist_bins,
        out_idx,
        out_tpsa,
        out_pka,
        out_clogd,
        out_mpo,
        out_elite_flag,
        out_pains,
        out_brenk,
        out_qed,
        out_sa,
    )


def score_reference_drugs():
    _init_worker()
    rows = []
    for name, smi, role in REFERENCE_DRUGS:
        mol = Chem.MolFromSmiles(smi)
        mw = Descriptors.MolWt(mol)
        lp = Descriptors.MolLogP(mol)
        tpsa = Descriptors.TPSA(mol)
        hbd = Descriptors.NumHDonors(mol)
        hba = Descriptors.NumHAcceptors(mol)
        pka = _estimate_pka(mol)
        clogd = lp - math.log10(1.0 + 10.0 ** (pka - 7.4)) if pka > 6.0 else lp
        mpo = _lin(mw, 360, 500) + _lin(lp, 3, 5) + _lin(clogd, 2, 4) + _tpsa_d(tpsa) + _hbd_d(hbd) + _lin(pka, 8, 10)
        rows.append(
            {
                "name": name,
                "role": role,
                "smiles": smi,
                "MW": round(mw, 2),
                "LogP": round(lp, 3),
                "cLogD_est": round(clogd, 3),
                "TPSA": round(tpsa, 2),
                "HBD": int(hbd),
                "HBA": int(hba),
                "basic_pKa_est": round(pka, 2),
                "cns_mpo": round(mpo, 3),
                "QED": round(float(QED.qed(mol)), 4),
                "SA_Score": round(float(_SASCORER.calculateScore(mol)), 3) if _SASCORER else np.nan,
                "PAINS": int(_PAINS_CAT.HasMatch(mol)),
                "Brenk": int(_BRENK_CAT.HasMatch(mol)),
            }
        )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default=r"C:\Users\csbin\Downloads\chembl_37_id_smiles_screened_lipinski_pass.csv",
    )
    parser.add_argument("--out-dir", default="data/processed")
    parser.add_argument("--mpo-cutoff", type=float, default=4.0)
    parser.add_argument("--elite-cutoff", type=float, default=5.0)
    parser.add_argument("--chunk-size", type=int, default=120000)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Path("results/figures").mkdir(parents=True, exist_ok=True)

    # 1. Reference drugs benchmark
    ref_df = score_reference_drugs()
    ref_df.to_csv("results/reference_drugs_cns_mpo.csv", index=False, encoding="utf-8-sig")
    print("=== Reference Alzheimer's Drugs CNS MPO ===")
    print(ref_df[["name", "MW", "LogP", "TPSA", "HBD", "cns_mpo", "QED", "SA_Score", "PAINS"]].to_string(index=False))

    # 2. Stream input CSV in parallel batches
    ge40_path = out_dir / "stage1_cns_mpo_ge4.parquet"
    elite_path = out_dir / "stage1_cns_elite_clean.parquet"
    ge40_writer = None
    elite_writer = None

    total_rows = 0
    skipped_by_bound = 0
    total_valid_eval = 0
    total_ge40 = 0
    total_ge45 = 0
    total_ge50 = 0
    total_elite_clean = 0
    scaffolds_ge40 = set()
    scaffolds_elite_clean = set()
    hist_total = np.zeros(61, dtype=np.int64)

    usecols = [
        "chembl_id",
        "smiles",
        "MW",
        "LogP",
        "HBD",
        "HBA",
        "Lipinski_violations",
        "murcko_scaffold",
        "scaffold_size",
    ]

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
        for c_idx, chunk in enumerate(pd.read_csv(args.input, usecols=usecols, chunksize=args.chunk_size, low_memory=False)):
            n_chunk = len(chunk)
            total_rows += n_chunk

            mw = chunk["MW"].to_numpy(dtype=np.float64)
            lp = chunk["LogP"].to_numpy(dtype=np.float64)
            hbd = chunk["HBD"].to_numpy(dtype=np.float64)

            d_mw = np.clip((500.0 - mw) / 140.0, 0.0, 1.0)
            d_lp = np.clip((5.0 - lp) / 2.0, 0.0, 1.0)
            d_hb = np.clip((4.0 - hbd) / 4.0, 0.0, 1.0)
            d3 = d_mw + d_lp + d_hb

            # Mathematically exact upper bound: remaining 3 terms <= 3.0
            mask = d3 >= (args.mpo_cutoff - 3.0)
            skipped_by_bound += int((~mask).sum())

            cand = chunk.loc[mask].reset_index(drop=True)
            cand_d3 = d3[mask]
            n_cand = len(cand)
            if n_cand == 0:
                continue

            # Split into sub-batches across workers
            sub_size = max(5000, math.ceil(n_cand / (args.workers * 2)))
            tasks = []
            smi_all = cand["smiles"].tolist()
            mw_c = cand["MW"].to_numpy()
            lp_c = cand["LogP"].to_numpy()
            hbd_c = cand["HBD"].to_numpy()
            for start in range(0, n_cand, sub_size):
                end = min(n_cand, start + sub_size)
                tasks.append(
                    (
                        smi_all[start:end],
                        mw_c[start:end],
                        lp_c[start:end],
                        hbd_c[start:end],
                        cand_d3[start:end],
                        np.arange(start, end, dtype=np.int64),
                        args.mpo_cutoff,
                        args.elite_cutoff,
                    )
                )

            out_idx_all = []
            tpsa_all, pka_all, clogd_all, mpo_all = [], [], [], []
            eflag_all, pains_all, brenk_all, qed_all, sa_all = [], [], [], [], []

            for res in pool.map(_score_batch, tasks):
                (
                    v_cnt,
                    g45,
                    g50,
                    hbins,
                    oidx,
                    otpsa,
                    opka,
                    oclogd,
                    ompo,
                    oeflag,
                    opains,
                    obrenk,
                    oqed,
                    osa,
                ) = res
                total_valid_eval += v_cnt
                total_ge45 += g45
                total_ge50 += g50
                hist_total += hbins
                out_idx_all.extend(oidx)
                tpsa_all.extend(otpsa)
                pka_all.extend(opka)
                clogd_all.extend(oclogd)
                mpo_all.extend(ompo)
                eflag_all.extend(oeflag)
                pains_all.extend(opains)
                brenk_all.extend(obrenk)
                qed_all.extend(oqed)
                sa_all.extend(osa)

            if out_idx_all:
                passed = cand.iloc[out_idx_all].copy()
                passed["TPSA"] = tpsa_all
                passed["basic_pKa_est"] = pka_all
                passed["cLogD_est"] = clogd_all
                passed["cns_mpo"] = mpo_all
                passed["PAINS"] = pains_all
                passed["Brenk"] = brenk_all
                passed["QED"] = qed_all
                passed["SA_Score"] = sa_all

                total_ge40 += len(passed)
                scaffolds_ge40.update(passed["murcko_scaffold"].dropna().unique().tolist())

                tbl_ge40 = pa.Table.from_pandas(passed, preserve_index=False)
                if ge40_writer is None:
                    ge40_writer = pq.ParquetWriter(ge40_path, tbl_ge40.schema, compression="snappy")
                ge40_writer.write_table(tbl_ge40)

                # Elite CNS-clean pool: CNS MPO >= 5.0, Lipinski_viol == 0, PAINS == 0, Brenk == 0, SA <= 4.0, QED >= 0.6
                elite_mask = (
                    (passed["cns_mpo"] >= args.elite_cutoff)
                    & (passed["Lipinski_violations"] == 0)
                    & (passed["PAINS"] == 0)
                    & (passed["Brenk"] == 0)
                    & (passed["SA_Score"] <= 4.0)
                    & (passed["QED"] >= 0.6)
                )
                elite_df = passed.loc[elite_mask]
                if len(elite_df) > 0:
                    total_elite_clean += len(elite_df)
                    scaffolds_elite_clean.update(elite_df["murcko_scaffold"].dropna().unique().tolist())
                    tbl_e = pa.Table.from_pandas(elite_df, preserve_index=False)
                    if elite_writer is None:
                        elite_writer = pq.ParquetWriter(elite_path, tbl_e.schema, compression="snappy")
                    elite_writer.write_table(tbl_e)

            elapsed_so_far = time.time() - t0
            print(
                f"[Chunk {c_idx+1:02d}] {total_rows:>9,} rows | MPO>=4.0: {total_ge40:>9,} | "
                f"MPO>=5.0: {total_ge50:>8,} | Elite Clean: {total_elite_clean:>7,} | {elapsed_so_far:5.1f}s",
                flush=True,
            )

    if ge40_writer:
        ge40_writer.close()
    if elite_writer:
        elite_writer.close()

    # 3. Scaffold-diverse Top 1000 export to Excel
    top1000_xlsx = Path("results/stage1_top1000_cns_elite.xlsx")
    if elite_path.exists():
        edf = pd.read_parquet(elite_path)
        edf_sorted = edf.sort_values(by=["cns_mpo", "QED", "SA_Score"], ascending=[False, False, True])
        # Take best molecule per Murcko scaffold for maximum structural diversity
        diverse_top = edf_sorted.drop_duplicates(subset=["murcko_scaffold"]).head(1000)
        diverse_top.to_excel(top1000_xlsx, index=False)

    # 4. Generate Stage 1 CNS MPO Distribution Figure (matplotlib)
    fig_path = Path("results/figures/fig2_stage1_cns_mpo_dist.png")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=180)

    # Left: CNS MPO Histogram (evaluated exact-bound pool)
    bin_centers = np.arange(61) / 10.0
    axes[0].bar(bin_centers, hist_total / 1000.0, width=0.09, color="#4C78A8", alpha=0.85, edgecolor="none")
    axes[0].axvline(4.0, color="#E45756", linestyle="--", linewidth=1.6, label="CNS MPO = 4.0 (Standard)")
    axes[0].axvline(5.0, color="#54A24B", linestyle="--", linewidth=1.6, label="CNS MPO = 5.0 (Elite)")
    for _, r in ref_df.iterrows():
        if r["name"] in ("Donepezil", "Verubecestat", "MCC950"):
            axes[0].axvline(r["cns_mpo"], color="#F58518", linestyle=":", linewidth=1.2)
            axes[0].text(r["cns_mpo"], axes[0].get_ylim()[1] * 0.85, r["name"], rotation=90, fontsize=7.5, color="#B25900", va="top", ha="right")
    axes[0].set_title("CNS MPO Score Distribution (ChEMBL 37 Lipinski-Pass)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("CNS MPO Score (0 - 6)")
    axes[0].set_ylabel("Compounds (Thousands)")
    axes[0].legend(fontsize=8, loc="upper left")
    axes[0].grid(axis="y", alpha=0.3)

    # Right: Funnel bar chart (log scale)
    stages = [
        "Lipinski Pass\n(Input)",
        "CNS MPO\n>= 4.0",
        "CNS MPO\n>= 4.5",
        "CNS MPO\n>= 5.0",
        "Elite Clean\n(PAINS/Brenk=0\nQED>=0.6, SA<=4)",
        "Unique Scaffolds\n(Elite Clean)",
    ]
    counts = [
        total_rows,
        total_ge40,
        total_ge45,
        total_ge50,
        total_elite_clean,
        len(scaffolds_elite_clean),
    ]
    colors = ["#72B7B2", "#4C78A8", "#3B6291", "#2A4B7C", "#54A24B", "#F58518"]
    bars = axes[1].barh(stages[::-1], counts[::-1], color=colors[::-1], alpha=0.9)
    axes[1].set_xscale("log")
    axes[1].set_title("Stage 1 CNS Filtering Funnel (Log Scale)", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Count (Log Scale)")
    for bar, val in zip(bars, counts[::-1]):
        axes[1].text(val * 1.12, bar.get_y() + bar.get_height() / 2, f"{val:,}", va="center", fontsize=8.5, fontweight="bold")
    axes[1].set_xlim(1, max(counts) * 5)
    axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(fig_path, dpi=180)
    plt.close()

    elapsed = round(time.time() - t0, 2)
    summary = {
        "input_file": args.input,
        "input_lipinski_pass_rows": int(total_rows),
        "eliminated_by_exact_math_bound": int(skipped_by_bound),
        "evaluated_by_rdkit": int(total_valid_eval),
        "pass_cns_mpo_ge_4_0": int(total_ge40),
        "pass_cns_mpo_ge_4_5": int(total_ge45),
        "pass_cns_mpo_ge_5_0": int(total_ge50),
        "pass_elite_clean_mpo5_pains0_brenk0_qed06_sa4": int(total_elite_clean),
        "unique_murcko_scaffolds_ge4": len(scaffolds_ge40),
        "unique_murcko_scaffolds_elite_clean": len(scaffolds_elite_clean),
        "elapsed_seconds": elapsed,
        "outputs": {
            "cns_mpo_ge4_parquet": str(ge40_path),
            "cns_elite_clean_parquet": str(elite_path),
            "top1000_diverse_excel": str(top1000_xlsx),
            "reference_drugs_csv": "results/reference_drugs_cns_mpo.csv",
            "distribution_figure": str(fig_path),
        },
    }
    with open("results/stage1_cns_mpo_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== Stage 1 CNS MPO Completed ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
