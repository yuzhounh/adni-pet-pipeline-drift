"""Programmatically generate zero-overfull booktabs LaTeX tables from PET drift CSVs."""
from __future__ import annotations

import argparse
import os
import numpy as np
import pandas as pd

from display_precision import format_decimal


def _fmt(v, dec=3):
    if pd.isna(v) or not np.isfinite(v):
        return "--"
    if abs(v) < 0.5 * (10.0 ** (-dec)):
        return f"{format_decimal(0.0, dec)}"
    if v < 0:
        return f"$-${format_decimal(abs(v), dec)}"
    return f"{format_decimal(v, dec)}"


def make_tables(res_dir: str, tab_dir: str) -> None:
    os.makedirs(tab_dir, exist_ok=True)
    fl = pd.read_csv(os.path.join(res_dir, "pet_threshold_flips_and_fdg.csv"))
    vis = pd.read_csv(os.path.join(res_dir, "visual_read_roc_calibration.csv"))
    dc = pd.read_csv(os.path.join(res_dir, "discordant_group_clinical_outcomes.csv"))
    pr = pd.read_csv(os.path.join(res_dir, "prediction_survival_pet_transfer.csv"))

    # Table 1: Amyloid, Tau, PVC & FDG Negative Control Threshold Reclassification
    picks = [
        ("Amyloid_FBP_Native_to_6mm", "Official A+ cutoff", "Amyloid FBP Nat.$\\to$6mm"),
        ("Amyloid_FBB_Native_to_6mm", "Official A+ cutoff", "Amyloid FBB Nat.$\\to$6mm"),
        ("Amyloid_6mm_vs_ADSP_PHC", "Official A+ cutoff", "Amyloid 6mm vs.\\ PHC"),
        ("Tau_AV1451_Native_to_6mm", "SUVR>=1.20", "Tau AV1451 Nat.$\\to$6mm"),
        ("Tau_AV1451_Native_to_6mm", "SUVR>=1.25", "Tau AV1451 Nat.$\\to$6mm"),
        ("Tau_AV1451_Native_to_6mm", "SUVR>=1.30", "Tau AV1451 Nat.$\\to$6mm"),
        ("Tau_PVC_NativeNorm_to_6mmPVC", "SUVR>=1.37", "Tau PVC Norm$\\to$6mm PVC"),
        ("Tau_6mm_NonPVC_to_6mmPVC", "SUVR>=1.25", "Tau 6mm NoPVC$\\to$PVC"),
        ("Tau_6mm_NonPVC_to_6mmPVC", "SUVR>=1.37", "Tau 6mm NoPVC$\\to$PVC"),
        ("FDG_NegativeControl_Native_to_8mm", "Q25 hypometab.", "FDG Control Nat.$\\to$8mm"),
    ]
    lines = [
        '\\begin{table}[!htbp]',
        '\\centering',
        '\\caption{\\textbf{Agreement and status reclassification across PET processing pipelines}}',
        '\\label{tab:lc08_flips}',
        '\\ManuscriptTableSize{7.2}{9.0}',
        '\\setlength{\\tabcolsep}{1.6pt}',
        '\\begin{tabular}{@{}llrrrrrrrr@{}}',
        '\\toprule',
        '\\ManuscriptHeader{Pipeline Comparison} & \\ManuscriptHeader{Cutoff} & \\ManuscriptHeader{Scans} & \\ManuscriptHeader{$\\Delta$ Mean} & \\ManuscriptHeader{$r$} & \\ManuscriptHeader{ICC(A,1)} & \\ManuscriptHeader{Flip \\%} & \\ManuscriptHeader{$+\\!\\to\\!-$} & \\ManuscriptHeader{$-\\!\\to\\!+$} & \\ManuscriptHeader{Gray Zone$^{\\text{a}}$} \\\\',
        '\\midrule',
    ]
    for i, (comp, th, lbl) in enumerate(picks):
        if i in (3, 9):
            lines.append(r"\midrule")
        r = fl[(fl["comparison"] == comp) & (fl["threshold"] == th)].iloc[0]
        gz = f"{format_decimal(r['gray_zone_flip_pct'], 1)}\\%" if pd.notna(r["gray_zone_flip_pct"]) else "--"
        th_tex = th.replace(">=", r"$\ge$")
        lines.append(
            f"{lbl} & {th_tex} & {int(r['n_scans']):,} & {_fmt(r['mean_diff'], 4)} & "
            f"{_fmt(r['pearson_r'], 4)} & {_fmt(r['icc_a1'], 4)} & {format_decimal(r['flip_pct'], 2)}\\% & "
            f"{int(r['pos_to_neg'])} & {int(r['neg_to_pos'])} & {gz} \\\\"
        )
    lines += [
        '\\bottomrule',
        '\\end{tabular}',
        '\\par\\vspace{2pt}\\begin{minipage}{\\linewidth}\\ManuscriptNoteStyle\\noindent \\textbf{Note:} Paired amyloid and tau scans compare the indicated processing pipelines. Fluorodeoxyglucose serves as a negative control. $r$ is Pearson correlation. The two direction columns count positive-to-negative and negative-to-positive reclassifications. $^{\\text{a}}$The gray-zone amyloid analysis uses 15--35 Centiloids.',
        '\\par\\noindent\\textbf{Abbreviations:} PET, positron emission tomography. ICC(A,1), single-measure intraclass correlation coefficient for absolute agreement. FBP, florbetapir. FBB, florbetaben. FDG, fluorodeoxyglucose. PVC, partial-volume correction. Nat., native resolution. PHC, Alzheimer\'s Disease Sequencing Project Phenotype Harmonization Consortium (ADSP-PHC). SUVR, standardized uptake value ratio. A+, amyloid positive. Q25, lowest quartile.\\par\\end{minipage}',
        '\\end{table}',
    ]
    with open(os.path.join(tab_dir, "table1_pet_flips.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    # Table 2: Clinical Visual-Read Gold Standard Calibration (Tau Gothenburg & Amyloid AMYREAD)
    pmap = {
        "Tau_Native_AV1451": "Tau Native AV1451",
        "Tau_6mm_NonPVC": "Tau 6mm Non-PVC",
        "Tau_Native_PVC_Norm": "Tau Native PVC (Ref-Norm)",
        "Tau_6mm_PVC": "Tau 6mm PVC",
        "Amyloid_UCB_6mm_CL": "Amyloid UCB 6mm (CL)",
        "Amyloid_ADSP_PHC_CL": "Amyloid ADSP-PHC (CL)",
    }
    lines2 = [
        '\\begin{table}[!htbp]',
        '\\centering',
        '\\caption{\\textbf{Amyloid and tau PET classification against clinical visual reads}}',
        '\\label{tab:lc08_visual}',
        '\\ManuscriptTableSize{7.6}{9.4}',
        '\\setlength{\\tabcolsep}{2.5pt}',
        '\\begin{tabular}{@{}lrrrrrrrr@{}}',
        '\\toprule',
        '\\ManuscriptHeader{PET Pipeline} & \\ManuscriptHeader{$n$} & \\ManuscriptHeader{AUROC} & \\ManuscriptHeader{Opt.\\ Thr} & \\ManuscriptHeader{Sens.} & \\ManuscriptHeader{Spec.} & \\ManuscriptHeader{Opt.\\ Acc} & \\ManuscriptHeader{\\shortstack[r]{Tau acc.\\\\at 1.20}} & \\ManuscriptHeader{\\shortstack[r]{Tau acc.\\\\at 1.30}} \\\\',
        '\\midrule',
    ]
    for i, (_, r) in enumerate(vis.iterrows()):
        if i == 4:
            lines2.append(r"\midrule")
        a120 = f"{format_decimal(r['acc_at_1.20'], 1)}\\%" if pd.notna(r.get("acc_at_1.20")) else "--"
        a130 = f"{format_decimal(r['acc_at_1.30'], 1)}\\%" if pd.notna(r.get("acc_at_1.30")) else "--"
        thr_dec = 1 if str(r["pipeline"]).startswith("Amyloid_") else 3
        lines2.append(
            f"{pmap[r['pipeline']]} & {int(r['n'])} & {_fmt(r['auroc'], 4)} & {_fmt(r['opt_thresh'], thr_dec)} & "
            f"{format_decimal(r['opt_sens'], 2)}\\% & {format_decimal(r['opt_spec'], 2)}\\% & {format_decimal(r['opt_acc'], 1)}\\% & {a120} & {a130} \\\\"
        )
    lines2 += [
        '\\bottomrule',
        '\\end{tabular}',
        "\\par\\vspace{2pt}\\begin{minipage}{\\linewidth}\\ManuscriptNoteStyle\\noindent \\textbf{Note:} Gothenburg flortaucipir reads were the tau reference and AMYREAD was the amyloid reference. Optimal thresholds maximize Youden's index. The fixed thresholds of 1.20 and 1.30 apply to tau only. The UC Berkeley amyloid sample comprised FBP and FBB scans. The ADSP-PHC sample also included NAV4694 scans.",
        "\\par\\noindent\\textbf{Abbreviations:} PET, positron emission tomography. AUROC, area under the receiver operating characteristic curve. CL, Centiloids. UCB, University of California, Berkeley. ADSP-PHC, Alzheimer\'s Disease Sequencing Project Phenotype Harmonization Consortium. PVC, partial-volume correction. FBP, florbetapir. FBB, florbetaben.\\par\\end{minipage}",
        '\\end{table}',
    ]
    with open(os.path.join(tab_dir, "table2_visual_gold_standard.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines2) + "\n")

    # Table 3: Clinical Progression of Concordant vs Discordant Groups
    gmap = {
        "Concordant_A-": "Concordant A$-$/A$-$",
        "Discordant_6mm+_PHC-": "Discordant 6mm$+$ / PHC$-$",
        "Discordant_6mm-_PHC+": "Discordant 6mm$-$ / PHC$+$",
        "Concordant_A+": "Concordant A$+$/A$+$",
        "Concordant_T-": "Concordant T$-$/T$-$",
        "Discordant_Old-_6mm+": "Discordant Old$-$ / 6mm$+$",
        "Discordant_Old+_6mm-": "Discordant Old$+$ / 6mm$-$",
        "Concordant_T+": "Concordant T$+$/T$+$",
    }
    lines3 = [
        '\\begin{table}[!htbp]',
        '\\centering',
        '\\caption{\\textbf{Clinical outcomes by PET classification agreement}}',
        '\\label{tab:lc08_discordant}',
        '\\ManuscriptTableSize{7.4}{9.2}',
        '\\setlength{\\tabcolsep}{1.45pt}',
        '\\begin{tabular}{@{}llrr@{\\hspace{6pt}}rr@{\\hspace{7pt}}rr@{\\hspace{7pt}}r@{}}',
        '\\toprule',
        '\\ManuscriptHeader{Comparison} & \\ManuscriptHeader{PET status} & \\multicolumn{1}{c}{\\ManuscriptHeader{Total}} & \\multicolumn{1}{c}{\\ManuscriptHeader{6 mm}} & \\multicolumn{2}{c}{\\ManuscriptHeader{No dementia at scan}} & \\multicolumn{2}{c}{\\ManuscriptHeader{MCI at scan}} & \\multicolumn{1}{c}{\\ManuscriptHeader{24 months}} \\\\',
        '\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}',
        ' &  & \\ManuscriptHeader{$n$} & \\ManuscriptHeader{Mean} & \\ManuscriptHeader{$n$} & \\ManuscriptHeader{\\shortstack[r]{Dementia\\\\(\\%)}} & \\ManuscriptHeader{$n$} & \\ManuscriptHeader{\\shortstack[r]{Dementia\\\\(\\%)}} & \\ManuscriptHeader{\\shortstack[r]{$\\Delta$CDR-SB\\\\Mean ($n$)}} \\\\',
        '\\midrule',
    ]
    order_d = [
        ("Amyloid_6mm_vs_ADSP_PHC", "Concordant_A-"),
        ("Amyloid_6mm_vs_ADSP_PHC", "Discordant_6mm+_PHC-"),
        ("Amyloid_6mm_vs_ADSP_PHC", "Discordant_6mm-_PHC+"),
        ("Amyloid_6mm_vs_ADSP_PHC", "Concordant_A+"),
        ("Tau_Native_vs_6mm_1.25", "Concordant_T-"),
        ("Tau_Native_vs_6mm_1.25", "Discordant_Old-_6mm+"),
        ("Tau_Native_vs_6mm_1.25", "Discordant_Old+_6mm-"),
        ("Tau_Native_vs_6mm_1.25", "Concordant_T+"),
    ]
    for i, (comp, grp) in enumerate(order_d):
        if i == 4:
            lines3.append(r"\midrule")
        r = dc[(dc["comparison"] == comp) & (dc["group"] == grp)].iloc[0]
        c_lbl = "Amyloid 6mm/PHC" if i == 0 else ("Tau Nat./6mm (1.25)" if i == 4 else "")
        nd_n = int(r["nd_36m_dem_n"])
        mci_n = int(r["mci_36m_conv_n"])
        nd_pct = f"{format_decimal(r['nd_36m_dem_rate_pct'], 2)}" + r"\%" if nd_n >= 5 else "--"
        mci_pct = f"{format_decimal(r['mci_36m_conv_rate_pct'], 1)}" + r"\%" if mci_n >= 5 else "--"
        lines3.append(
            f"{c_lbl} & {gmap[grp]} & {int(r['n_total']):,} & {_fmt(r['mean_cl_6mm'], 2)} & "
            f"{nd_n:,} & {nd_pct} & {mci_n:,} & {mci_pct} & {_fmt(r['mean_dcdrsb_24m'], 3)} ({int(r['dcdrsb_24m_n'])}) " + r"\\"
        )
    lines3 += [
        '\\bottomrule',
        '\\end{tabular}',
        '',
        "\\par\\vspace{2pt}\\begin{minipage}{\\linewidth}\\ManuscriptNoteStyle\\noindent \\textbf{Note:} Groups are defined by paired amyloid or tau classifications. The 6-mm mean is in Centiloids for amyloid and uptake-value ratios for tau. The dementia columns show each group's evaluable count and 36-month dementia proportion among participants without dementia at scanning and in the subset with MCI at scanning. We report a dementia percentage when at least five participants had an evaluable outcome. The final column gives mean CDR-SB change and its own evaluable count, across all scan-day diagnoses.",
        "\\par\\noindent\\textbf{Abbreviations:} PET, positron emission tomography. MCI, mild cognitive impairment. CDR-SB, Clinical Dementia Rating Sum of Boxes. PHC, Alzheimer\'s Disease Sequencing Project Phenotype Harmonization Consortium. Nat., native resolution.\\par\\end{minipage}",
        '\\end{table}',
    ]
    with open(os.path.join(tab_dir, "table3_discordant_outcomes.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines3) + "\n")

    # Table S1: 36-month logistic and Cox model transfer.
    lines_s1 = [
        '\\begin{table}[!htbp]',
        '\\centering',
        '\\caption{\\textbf{Dementia prediction and survival calibration after PET pipeline upgrades}}',
        '\\label{tab:lc08_s1_prediction}',
        '\\ManuscriptTableSize{7.6}{9.4}',
        '\\setlength{\\tabcolsep}{2.1pt}',
        '\\begin{tabular}{@{}llrrrrrrrrr@{}}',
        '\\toprule',
        '\\ManuscriptHeader{Upgrade pair} & \\ManuscriptHeader{Strategy} & \\multicolumn{2}{c}{\\ManuscriptHeader{Evaluation $n$/events}} & \\multicolumn{3}{c}{\\ManuscriptHeader{Logistic}} & \\multicolumn{4}{c}{\\ManuscriptHeader{Cox}} \\\\',
        '\\cmidrule(lr){3-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-11}',
        ' & & \\ManuscriptHeader{Log.} & \\ManuscriptHeader{Cox} & \\ManuscriptHeader{Brier} & \\ManuscriptHeader{AUROC} & \\ManuscriptHeader{E/O} & \\ManuscriptHeader{$C$} & \\ManuscriptHeader{E/O} & \\ManuscriptHeader{Bias} & \\ManuscriptHeader{PET E/O} \\\\',
        '\\midrule',
    ]
    cp = pr[pr["panel"] == "Clin_plus_PET"].set_index(["pair", "strategy"])
    pet = pr[pr["panel"] == "PET_only"].set_index(["pair", "strategy"])
    pm_p = {"Amyloid_FBP_Native_to_6mm": "FBP Nat.$\\to$6mm", "Amyloid_6mm_to_ADSP_PHC_CL": "6mm$\\to$ADSP-PHC", "Tau_Native_to_6mm": "Tau Nat.$\\to$6mm", "Tau_6mm_NonPVC_to_PVC": "Tau 6mm NoPVC$\\to$PVC"}
    sm_p = {"1_source_on_source": "Source baseline", "2_naive_direct_src_on_tgt": "Naive direct", "3_target_restd_rescue": "Target Z-restd", "4_refitted_tgt_on_tgt": "Refitted target"}
    for pi, pk in enumerate(pm_p.keys()):
        if pi > 0:
            lines_s1.append(r"\midrule")
        for si, st in enumerate(sm_p.keys()):
            r = cp.loc[(pk, st), :]
            pet_oe = pet.loc[(pk, st), "cox_oe_36m"]
            log_eval = str(int(r["eval_n_36m"]))
            cox_eval = str(int(r["eval_n_surv"]))
            if pd.notna(r.get("eval_events_36m")):
                log_eval += f"/{int(r['eval_events_36m'])}"
            if pd.notna(r.get("eval_events_surv")):
                cox_eval += f"/{int(r['eval_events_surv'])}"
            p_s = pm_p[pk] if si == 0 else ""
            lines_s1.append(
                f"{p_s} & {sm_p[st]} & {log_eval} & {cox_eval} & "
                f"{_fmt(r['brier_36m'], 4)} & {_fmt(r['auroc_36m'], 4)} & {_fmt(r['oe_36m'], 3)} & "
                f"{_fmt(r['cox_c_index'], 4)} & {_fmt(r['cox_oe_36m'], 3)} & "
                f"{_fmt(r['cox_bias_36m_pct'], 2)}" + r"\%" + f" & {_fmt(pet_oe, 3)} " + r"\\"
            )
    lines_s1 += [
        '\\bottomrule',
        '\\end{tabular}',
        '',
        '\\par\\vspace{2pt}\\begin{minipage}{\\linewidth}\\ManuscriptNoteStyle\\noindent \\textbf{Note:} Clinical and PET predictors are used for all metrics except PET E/O, which gives the Cox E/O for PET-only models. The logistic evaluation required a known 36-month outcome. The Cox count includes all observed events over follow-up. Cox bias is in percentage points.',
        '\\par\\noindent\\textbf{Abbreviations:} PET, positron emission tomography. AUROC, area under the receiver operating characteristic curve. E/O, expected-to-observed ratio. FBP, florbetapir. PVC, partial-volume correction. ADSP-PHC, Alzheimer\'s Disease Sequencing Project Phenotype Harmonization Consortium. Nat., native resolution. Log., logistic model. C, Harrell\'s concordance index.\\par\\end{minipage}',
        '\\end{table}',
    ]
    with open(os.path.join(tab_dir, "tableS1_prediction_survival.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines_s1) + "\n")

    print(f"Generated 4 molecular PET LaTeX tables in {tab_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--res-dir", default="outputs/pet_drift_full")
    parser.add_argument("--tab-dir", default="outputs/tables")
    args = parser.parse_args()
    make_tables(args.res_dir, args.tab_dir)


if __name__ == "__main__":
    main()
