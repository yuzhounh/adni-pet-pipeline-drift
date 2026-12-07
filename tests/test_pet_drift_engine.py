"""Pure-synthetic unit tests for the molecular PET pipeline drift and visual-read ROC engine (zero private data required)."""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from pet_drift_engine import (
    fit_eval_pet_cox,
    fit_eval_pet_logistic,
    fit_predict_tau_subtypes,
    icc_a1,
    youden_optimal_threshold,
)


from tempfile import TemporaryDirectory
import pandas as pd

from run_pet_pipeline_drift import (
    TAU_8_ROI_PAIRS, _norm_key, attach_scan_anchored_outcomes, attach_scan_predictors,
    filter_tau_qc, first_post_index_scan, load_tau_8roi, retain_phc_qc, with_tracer_key,
)


def test_youden_threshold_shifts_with_6mm_offset():
    rng = np.random.default_rng(7)
    y = np.array([0] * 150 + [1] * 100)
    s_old = np.concatenate([rng.normal(1.12, 0.06, 150), rng.normal(1.48, 0.14, 100)])
    # Simulate +0.08 upward shift in 6mm Tau SUVR
    s_6mm = s_old + 0.08
    r_old = youden_optimal_threshold(y, s_old)
    r_new = youden_optimal_threshold(y, s_6mm)
    assert r_old["auroc"] > 0.95 and abs(r_old["auroc"] - r_new["auroc"]) < 1e-4
    assert abs((r_new["opt_thresh"] - r_old["opt_thresh"]) - 0.08) < 0.02
    assert icc_a1(s_old, s_6mm) < 0.96


def test_tau_spatial_subtyping_and_restd_rescue():
    rng = np.random.default_rng(19)
    X_tr = np.vstack([
        rng.normal([1.10, 1.08, 1.05], 0.05, (90, 3)),
        rng.normal([1.35, 1.25, 1.15], 0.06, (90, 3)),
        rng.normal([1.75, 1.65, 1.50], 0.08, (90, 3)),
    ])
    X_ev = np.vstack([
        rng.normal([1.10, 1.08, 1.05], 0.05, (45, 3)),
        rng.normal([1.35, 1.25, 1.15], 0.06, (45, 3)),
        rng.normal([1.75, 1.65, 1.50], 0.08, (45, 3)),
    ])
    # Simulate strong +0.20 PVC upward shift
    res = fit_predict_tau_subtypes(X_tr, X_ev, X_tr + 0.20, X_ev + 0.20, "kmeans", 3, seed=42)
    flip_dir = np.mean(res["A_naive_direct_transfer"] != res["source_on_source"])
    flip_re = np.mean(res["B_target_restd_rescue"] != res["source_on_source"])
    assert flip_dir > 0.20 and flip_re < 0.05


def test_pet_logistic_and_cox_shift_rescue():
    rng = np.random.default_rng(55)
    X_tr = rng.normal(0, 1, (300, 3))
    X_ev_old = rng.normal(0, 1, (150, 3))
    X_ev_pvc = X_ev_old.copy(); X_ev_pvc[:, 2] += 1.2
    b = np.array([0.3, -0.1, 1.1])
    y_tr = rng.binomial(1, 1.0 / (1.0 + np.exp(-(X_tr @ b))))
    y_ev = rng.binomial(1, 1.0 / (1.0 + np.exp(-(X_ev_old @ b))))
    r_dir = fit_eval_pet_logistic(X_tr, y_tr, X_ev_pvc, y_ev, restd_cols=None)
    r_res = fit_eval_pet_logistic(X_tr, y_tr, X_ev_pvc, y_ev, restd_cols=[2])
    assert r_dir["oe_ratio"] > 1.35 and abs(r_res["oe_ratio"] - 1.0) < abs(r_dir["oe_ratio"] - 1.0)

    t_tr = np.minimum(rng.exponential(35.0 * np.exp(-X_tr @ b)), 72.0) + 0.5
    e_tr = (t_tr < 55.0).astype(int)
    t_ev = np.minimum(rng.exponential(35.0 * np.exp(-X_ev_old @ b)), 72.0) + 0.5
    e_ev = (t_ev < 55.0).astype(int)
    c_dir = fit_eval_pet_cox(X_tr, t_tr, e_tr, X_ev_pvc, t_ev, e_ev, ["age", "sex", "tau"], restd_cols=None)
    c_res = fit_eval_pet_cox(X_tr, t_tr, e_tr, X_ev_pvc, t_ev, e_ev, ["age", "sex", "tau"], restd_cols=[2])
    assert c_dir["oe_36m"] > 1.35 and abs(c_res["oe_36m"] - 1.0) < abs(c_dir["oe_36m"] - 1.0)



def test_pet_qc_retains_ftp_and_propagates_failed_image_ids():
    tau = pd.DataFrame({
        "RID": [1, 1, 1, 2, 3, 4], "SCANDATE": "2020-01-01", "META_TEMPORAL_SUVR": 1.4,
        "TRACER": ["FTP", "FTP", "FTP", "FTP", "MK6240", "PI2620"],
        "LONIUID": [101, 102, 103, 201, 301, 401], "qc_flag": [2, 0, -2, -1, 2, 2],
        **{col: 1.3 for _, left, right in TAU_8_ROI_PAIRS for col in (left, right)},
    })
    with TemporaryDirectory() as directory:
        raw, pvc_path = (Path(directory) / name for name in ("tau.csv", "pvc.csv"))
        tau.to_csv(raw, index=False)
        tau.drop(columns="qc_flag").assign(LONIUID=tau["LONIUID"].astype(float)).to_csv(pvc_path, index=False)
        non_pvc = load_tau_8roi(raw, "SCANDATE", tracer="FTP", metadata=("LONIUID", "qc_flag"))
        pvc = load_tau_8roi(pvc_path, "SCANDATE", tracer="FTP", metadata=("LONIUID",))
        assert set(non_pvc["LONIUID"]) == set(pvc["LONIUID"]) == {101, 102, 103, 201}
        non_pvc, pvc = filter_tau_qc(non_pvc, pvc)
        assert set(non_pvc["LONIUID"]) == set(pvc["LONIUID"]) == {101, 201}
    phc = pd.DataFrame({"RID": [1, 2, 3], "PHC_QC_IMAGE": ["0", "1", None]})
    assert list(retain_phc_qc(phc)["RID"]) == [2, 3]


def test_tracer_key_requires_same_rid_date_tracer_and_image():
    source = _norm_key(pd.DataFrame({"RID": [1], "date": ["2020-01-01"], "TRACER": [" fbp "], "LONIUID": [101.0]}), "date")
    target = _norm_key(pd.DataFrame({
        "RID": [1, 2, 1, 1, 1, 1], "date": ["2020-01-01", "2020-01-01", "2020-01-02", "2020-01-01", "2020-01-01", "2020-01-01"],
        "PHC_TRACER": ["FBP", "FBP", "FBP", "FBB", "FBP", "FBP"],
        "PHC_LONIUID": ["101", "101", "101", "101", "999", ""],
    }), "date")
    a = with_tracer_key(source, "TRACER", image_field="LONIUID")
    b = with_tracer_key(target, "PHC_TRACER", image_field="PHC_LONIUID")
    assert list(b.index[b["_k"].isin(a["_k"])]) == [0]
    c = with_tracer_key(target, "PHC_TRACER")
    assert list(c.index[c["_k"].isin(with_tracer_key(source, "TRACER")["_k"])]) == [0, 4, 5]


def test_scan_anchored_windows_and_outcomes():
    index = pd.Timestamp("2020-01-01")
    cutoff = pd.Timestamp("2024-01-01")
    anchor = pd.DataFrame({"RID": [1, 2, 3], "bl_dt": index, "screen_dt": index, "AGE": 70, "sex_male": 0, "educ": 16, "is_eval": False})
    candidates = pd.DataFrame({
        "RID": [1, 1, 1, 2, 3],
        "scan_dt": [index - pd.Timedelta(days=1), index, index + pd.Timedelta(days=10), cutoff, cutoff + pd.Timedelta(days=1)],
    })
    selected = first_post_index_scan(candidates, anchor, cutoff)
    assert selected.set_index("RID")["scan_dt"].to_dict() == {1: index, 2: cutoff}
    scan = selected.loc[selected.RID.eq(1)]
    visits = pd.DataFrame({
        "RID": 1, "visit_dt": index + pd.to_timedelta([-181, -180, 0, 365, 1500], unit="D"),
        "dx": [3, 1, 2, 3, 3], "cdrsb_val": [9, 1, 2, 3, 9],
    })
    cdr = pd.concat([visits, pd.DataFrame({"RID": [1], "visit_dt": [index + pd.Timedelta(days=730)], "cdrsb_val": [5]})])
    observed = attach_scan_anchored_outcomes(scan, visits, cdr, cutoff).iloc[0]
    assert observed.dx_at_scan == 2 and observed.cdrsb_at_scan == 2
    assert observed.surv_event == observed.mci_conv_36m == 1 and 11 < observed.ev_dem_m < 13
    assert observed.dcdrsb_24m == 3
    scores = pd.DataFrame({
        "RID": 1, "visit_dt": index + pd.to_timedelta([-181, -180, 0, 1], unit="D"),
        "PARAMCD": ["MMSCORE", "MMSCORE", "CDRSB", "MMSCORE"], "AVAL": [10, 24, 2, 30],
    })
    pred = attach_scan_predictors(scan, anchor, scores).iloc[0]
    assert pred.mmse == 24 and pred.cdrsb == 2


def run_all() -> None:
    tests = {name: fn for name, fn in globals().items() if name.startswith("test_")}
    for name, fn in tests.items():
        fn()
        print(f"[PASS] {name}")
    print(f"All {len(tests)} synthetic unit tests passed.")

if __name__ == "__main__":
    run_all()
