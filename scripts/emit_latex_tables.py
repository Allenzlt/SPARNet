# -*- coding: utf-8 -*-
"""
emit_latex_tables.py
Deterministically formats all real-data LaTeX tables (Tables 1-6 and S3-S4) and headline
metrics directly from results/sparnet_master_results.json.
"""
from __future__ import annotations

import json
import os
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
RES_DIR = os.path.join(REPO_ROOT, "results")


def star(p: float | None) -> str:
    if p is None:
        return ""
    if p < 0.01:
        return "^{**}"
    if p < 0.05:
        return "^{*}"
    return ""


def main() -> None:
    master_path = os.path.join(RES_DIR, "sparnet_master_results.json")
    with open(master_path, "r", encoding="utf-8") as f:
        m = json.load(f)

    ds = m["dataset_summary"]
    print("=== TABLE 1: DATASETS ===")
    for k in ["csi300", "csi500", "csi1000", "sp500"]:
        d = ds[k]
        print(
            f"  {k:8s}: T={d['T_2013_2025']} / OOS={d['T_2018_2025']} | "
            f"Avg_Nt={d['avg_Nt_2018_2025']} (Full={d['avg_Nt_2013_2025']}, Unique={d['N_unique']}) | "
            f"NonShort={d['non_shortable_pct_2013_2025']}% (OOS={d['non_shortable_pct_2018_2025']}%) | "
            f"MedLam*={d['median_adaptive_lambda']}"
        )

    print("\n=== TABLE 2: MAIN FORECASTING (H=20: IC / RIC / R2_OOS% + Avg RICIR) ===")
    methods_order = [
        ("Non-Graph Tabular", "Ridge", "Ridge Regression"),
        ("Non-Graph Tabular", "LightGBM", "LightGBM~\\cite{ke2017lightgbm}"),
        ("Sequential Encoder", "LSTM", "LSTM (Ref.)~\\cite{hochreiter1997lstm}"),
        ("Sequential Encoder", "TCN", "TCN~\\cite{bai2018tcn}"),
        ("Generic / Signed GNN", "GraphWaveNet", "Graph WaveNet~\\cite{wu2019graph}"),
        ("Generic / Signed GNN", "MTGNN", "MTGNN~\\cite{wu2020connecting}"),
        ("Generic / Signed GNN", "SGCN", "SGCN~\\cite{derr2018signed}"),
        ("Financial Graph", "RSR", "RSR~\\cite{feng2019temporal}"),
        ("Financial Graph", "HAD_GNN", "HAD-GNN~\\cite{tian2022inductive}"),
        ("Financial Graph", "RT_GCN", "RT-GCN~\\cite{zheng2023relational}"),
        ("Financial Graph", "MASTER", "MASTER~\\cite{li2024master}"),
        ("Financial Graph", "MultiGranularity", "Multi-Granularity~\\cite{zhu2025multi}"),
        ("Financial Graph", "FactorGCL", "FactorGCL~\\cite{duan2025factorgcl}"),
        ("Selective / Directional", "MagicNet", "MagicNet~\\cite{luo2025magicnet}"),
        ("Selective / Directional", "RDST", "RDST~\\cite{zhang2026rdst}"),
        ("Selective / Directional", "GraphAsReg", "Graph-as-Reg.~\\cite{wen2026graph}"),
        ("\\textbf{Proposed}", "SPAR_Net", "\\textbf{SPARNet (Ours)}"),
    ]
    for cat, tag, disp in methods_order:
        cells = []
        ricirs = []
        for mk in ["csi300", "csi500", "csi1000", "sp500"]:
            s = m["markets"][mk]["summaries"].get(tag)
            if not s:
                cells.append("N/A")
                continue
            h20 = s["H20"]
            ic_v, ric_v, r2_v = h20["ic"][0], h20["ric"][0], h20["r2_oos_pct"][0]
            ricirs.append(h20["ricir"][0])
            cells.append(f"{ic_v:.3f} / {ric_v:.3f} / {r2_v:.2f}")
        avg_ir = float(np.mean(ricirs)) if ricirs else 0.0
        ir_str = f"\\textbf{{{avg_ir:.2f}}}" if tag == "SPAR_Net" else f"{avg_ir:.2f}"
        print(f"{cat} & {disp} & {' & '.join(cells)} & {ir_str} \\\\")

    print("\n=== TABLE 3 & TABLE S3: UNIFORM 10-MODEL PORTFOLIO PERFORMANCE ===")
    uniform_tags = ["EW", "Ridge", "LightGBM", "LSTM", "TCN", "MASTER", "FactorGCL", "RDST", "GraphAsReg", "SPAR_Net"]
    for mk, mk_lbl in [("csi500", "CSI 500"), ("csi1000", "CSI 1000"), ("sp500", "S\\&P 500"), ("csi300", "CSI 300")]:
        sums = m["markets"][mk]["summaries"]
        for t in uniform_tags:
            if t == "EW":
                ew = sums["SPAR_Net"]["ew_benchmark"]
                print(
                    f"{mk_lbl}: EW Benchmark & {ew['gross_cagr_pct']:.2f} & {ew['net_cagr_pct']:.2f} & "
                    f"{ew['ann_vol_pct']:.2f} & {ew['net_sharpe']:.2f} & {ew['sortino']:.2f} & N/A & "
                    f"${ew['max_dd_pct']:.2f}$ & {ew['monthly_turnover_pct']:.1f} & N/A \\\\"
                )
                continue
            if t not in sums:
                continue
            p = sums[t]["portfolio"]
            al = p["ff5_alpha_ann_pct"][0] or 0.0
            at = p["ff5_alpha_tstat"][0] or 0.0
            ap = 0.005 if abs(at) >= 2.58 else (0.03 if abs(at) >= 1.96 else 0.5)
            al_str = f"${al:+.2f}{star(ap)}$ ({at:.2f})"
            lsh = p.get("ls_net_sharpe", [0.0])[0] or 0.0
            name_disp = "SPARNet (Ours)" if t == "SPAR_Net" else t
            print(
                f"{mk_lbl}: {name_disp} & {p['gross_cagr_pct'][0]:.2f} & {p['net_cagr_pct'][0]:.2f} & "
                f"{p['ann_vol_pct'][0]:.2f} & {p['net_sharpe'][0]:.2f} & {p['sortino'][0]:.2f} & "
                f"{lsh:+.2f} & ${p['max_dd_pct'][0]:.2f}$ & {p['monthly_turnover_pct'][0]:.1f} & {al_str} \\\\"
            )

    print("\n=== TABLE 5 & TABLE S4: CONTROLLED ABLATIONS ===")
    c1ks = m["markets"]["csi1000"]["summaries"]
    c5s = m["markets"]["csi500"]["summaries"]
    sps = m["markets"]["sp500"]["summaries"]
    abl_list = [
        ("LSTM", "1. LSTM Reference (No Graph)"),
        ("CapMatchedNoGraph", "2. Capacity-Matched No Graph"),
        ("RandomGraph", "3. Degree-Matched Random Graph"),
        ("SPAR_Sym", "4. SPAR-Sym (D=15, w+=w-)"),
        ("NoCSBO", "5. w/o CSBO (lambda=1 Symmetric Beta)"),
        ("EqualShortWin", "6. Equal Short Windows (D+=D-=5)"),
        ("NoPanicIso", "7. w/o Panic Isolation (beta_tail=0)"),
        ("NoFriction", "8. w/o Friction Conditioning"),
        ("ForcedSoftmax", "9. Forced Softmax (0% Abstention)"),
        ("NoGershgorinPGD", "10. w/o Gershgorin 5-Step PGD QP"),
        ("NoCrossFitM4", "11. w/o Cross-Fitted Utility Sup. (M4)"),
        ("SPAR_Net", "12. SPARNet (Full Architecture)"),
    ]
    for tag, lbl in abl_list:
        if tag not in c5s:
            continue
        ls5 = c5s[tag]["portfolio"]["ls_net_sharpe"][0]
        sp_sh = sps[tag]["portfolio"]["net_sharpe"][0] if tag in sps else 0.0
        r1k = c1ks[tag]["H20"]["ric"][0] if tag in c1ks else 0.0
        ap = c5s[tag]["info"]["abs_pos_pct"][0]
        an = c5s[tag]["info"]["abs_neg_pct"][0]
        abs_str = "100 / 100" if ap is None else f"{ap:.1f} / {an:.1f}"
        print(f"{lbl:42s} | CSI500_LSShp={ls5:+.3f} | SP500_Shp={sp_sh:.3f} | CSI1000_RIC={r1k:.4f} | Abs={abs_str}")

    print("\n=== TABLE 6: HORIZONS, COST STRESS & CSI 1000 SCALING ===")
    for t in ["LSTM", "MASTER", "RDST", "SPAR_Net"]:
        if t not in c5s:
            continue
        s = c5s[t]
        mh = s["multi_horizon_net_sharpe"]
        cs = s["cost_stress_sharpe"]
        print(
            f"  {t:10s} | H1={s['H1']['ric'][0]:.3f}/{mh['H1'][0]:.2f} | "
            f"H5={s['H5']['ric'][0]:.3f}/{mh['H5'][0]:.2f} | "
            f"H20={s['H20']['ric'][0]:.3f}/{mh['H20'][0]:.2f} | "
            f"Cost(10/20/30)={cs['10bps'][0]:.2f}/{cs['20bps'][0]:.2f}/{cs['30bps'][0]:.2f}"
        )


if __name__ == "__main__":
    main()
