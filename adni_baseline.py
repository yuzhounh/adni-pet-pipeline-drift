"""ADNI time zero at diagnosis-record availability and baseline measurements."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BASELINE_VISIT = {"ADNI1": "bl", "ADNIGO": "bl", "ADNI2": "v03", "ADNI3": "bl", "ADNI4": "4_bl"}
SCREEN_VISITS = {
    "ADNI1": {"sc"}, "ADNIGO": {"sc", "scmri"}, "ADNI2": {"v01", "v02"},
    "ADNI3": {"sc", "scmri"}, "ADNI4": {"4_sc"},
}
LOOKBACK_DAYS = 180
MAX_DIAGNOSIS_FORM_DELAY_DAYS = 180
TIMING_FIELDS = {"COLPROT", "ORIGPROT", "VISCODE", "VISCODE2", "VISIT", "ABLFL"}


def _labels(series):
    return series.astype("string").str.strip().str.lower()


def _dates(series):
    return pd.to_datetime(series, format="mixed", errors="coerce").dt.normalize()


def _read(directory, filename, columns, optional=()):
    wanted = set(columns) | set(optional)
    frame = pd.read_csv(Path(directory) / filename, usecols=lambda name: name in wanted, low_memory=False)
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{filename} is missing required fields: {sorted(missing)}")
    for name in optional:
        if name not in frame:
            frame[name] = pd.NA
    return frame


def _resolve_index(enrolled, registry, diagnosis):
    same_phase = registry["COLPROT"].eq(registry["ORIGPROT"])
    baseline_visit = registry["VISCODE"].eq(registry["COLPROT"].map(BASELINE_VISIT))
    reported = registry.loc[same_phase & baseline_visit].merge(
        enrolled[["RID", "ORIGPROT"]], on=["RID", "ORIGPROT"], how="inner"
    )
    adni1 = reported["COLPROT"].eq("ADNI1")
    complete = (adni1 & _labels(reported["RGCONDCT"]).eq("yes")) | (
        ~adni1 & reported["VISTYPE"].notna() & _labels(reported["VISTYPE"]).ne("not done")
    )
    dates = reported.loc[complete, ["RID", "visit_dt"]].dropna().drop_duplicates()
    counts = dates.groupby("RID")["visit_dt"].nunique()
    single = dates.loc[dates["RID"].map(counts).eq(1)].set_index("RID")["visit_dt"]

    out = enrolled.copy()
    out["bl_dt"] = out["RID"].map(single)
    consistent = out["enrl_dt"].isna() | out["enrl_dt"].eq(out["bl_dt"])
    out["bl_dt"] = out["bl_dt"].where(consistent)
    out["bl_source"] = np.where(out["bl_dt"].notna(), "registry", "unresolved")

    # If the registry lacks the baseline entry, require two agreeing baseline sources.
    formal = diagnosis.merge(out[["RID", "ORIGPROT", "enrl_dt"]], on="RID", how="inner")
    formal = formal.loc[formal["PHASE"].eq(formal["ORIGPROT"]) & formal["is_formal_baseline"]]
    corroborated = formal.loc[formal["visit_dt"].eq(formal["enrl_dt"]), "RID"]
    use_fallback = (
        out["bl_dt"].isna() & ~out["RID"].isin(reported["RID"])
        & out["RID"].isin(corroborated)
    )
    out.loc[use_fallback, "bl_dt"] = out.loc[use_fallback, "enrl_dt"]
    out.loc[use_fallback, "bl_source"] = "enrollment_date_confirmed_by_baseline_diagnosis"

    # DXSUM.EXAMDATE records when the form was completed. Use it to establish
    # diagnosis-record availability, preserving the separately verified enrollment date.
    out["enrollment_bl_dt"] = out["bl_dt"]
    forms = formal[["RID", "visit_dt", "dx"]].drop_duplicates()
    chosen = forms.loc[~forms["RID"].duplicated(keep=False)].set_index("RID")
    out["diagnosis_form_dt"] = out["RID"].map(chosen["visit_dt"]).where(out["enrollment_bl_dt"].notna())
    delay = out["diagnosis_form_dt"] - out["enrollment_bl_dt"]
    out["pending_late_diagnosis"] = delay.gt(pd.Timedelta(days=MAX_DIAGNOSIS_FORM_DELAY_DAYS))

    # Keep enrollment as time zero when the formal diagnosis is unavailable.
    # A pending late form leaves the participant without an analysis time zero.
    pending = out["pending_late_diagnosis"]
    out["bl_dt"] = out["enrollment_bl_dt"].where(~delay.gt(pd.Timedelta(0)), out["diagnosis_form_dt"]).mask(pending)
    out["bl_dx_dt"] = out["diagnosis_form_dt"].mask(pending)
    out["bl_dx"] = out["RID"].map(chosen["dx"]).where(out["bl_dx_dt"].notna())
    dated = formal.merge(out[["RID", "bl_dt"]], on="RID", how="inner")
    out["formal_dx_after_index"] = out["RID"].isin(dated.loc[dated["visit_dt"].gt(dated["bl_dt"]), "RID"])
    return out


def load_adni_index(adni_raw_dir, directory):
    enrolled = _read(directory, "ADSL.csv", ["SUBJID", "ENRLFL", "ORIGPROT", "ENRLDT", "AGE", "SEX"])
    enrolled = enrolled.loc[enrolled["ENRLFL"].eq("Y") & enrolled["ORIGPROT"].isin(BASELINE_VISIT)].copy()
    enrolled["RID"] = pd.to_numeric(enrolled["SUBJID"], errors="coerce").astype("Int64")
    enrolled = enrolled.dropna(subset=["RID"]).drop_duplicates("RID")
    enrolled["enrl_dt"] = _dates(enrolled["ENRLDT"])

    reg_fields = ["RID", "ORIGPROT", "COLPROT", "VISCODE", "EXAMDATE", "VISTYPE", "RGCONDCT"]
    registry = _read(directory, "REGISTRY.csv", reg_fields)
    registry["RID"] = pd.to_numeric(registry["RID"], errors="coerce").astype("Int64")
    registry = registry.loc[registry["RID"].isin(enrolled["RID"])].copy()
    registry["VISCODE"] = _labels(registry["VISCODE"])
    registry["visit_dt"] = _dates(registry["EXAMDATE"])

    paths = sorted(Path(adni_raw_dir).glob("DXSUM*.csv"))
    if not paths:
        raise FileNotFoundError(f"No DXSUM*.csv found under {adni_raw_dir}")
    diagnosis = _read(paths[-1].parent, paths[-1].name, ["RID", "DIAGNOSIS", "EXAMDATE", "PHASE", "VISCODE"], ["VISCODE2"])
    diagnosis["RID"] = pd.to_numeric(diagnosis["RID"], errors="coerce").astype("Int64")
    diagnosis["visit_dt"] = _dates(diagnosis["EXAMDATE"])
    diagnosis["dx"] = pd.to_numeric(diagnosis["DIAGNOSIS"], errors="coerce")
    diagnosis = diagnosis.loc[
        diagnosis["RID"].isin(enrolled["RID"]) & diagnosis["visit_dt"].notna() & diagnosis["dx"].isin([1, 2, 3])
    ].copy().sort_values(["RID", "visit_dt"])
    code = _labels(diagnosis["VISCODE"])
    diagnosis["is_formal_baseline"] = (
        code.eq(diagnosis["PHASE"].map(BASELINE_VISIT))
        | (code.isna() & _labels(diagnosis["VISCODE2"]).eq("bl"))
    )
    return _resolve_index(enrolled, registry, diagnosis), diagnosis, registry


def read_adni_measurements(directory, filename, date, columns, *, id_column="RID"):
    data = _read(directory, filename, [id_column, date, *columns], TIMING_FIELDS)
    data["RID"] = pd.to_numeric(data[id_column], errors="coerce").astype("Int64")
    data["visit_dt"] = _dates(data[date])
    return data.dropna(subset=["RID", "visit_dt"]).copy()


def prebaseline_rows(rows, base, *, max_days=LOOKBACK_DAYS):
    index = base.reset_index() if "RID" not in base.columns else base
    index = index[["RID", "ORIGPROT", "bl_dt"]].rename(columns={"ORIGPROT": "_entry_phase"})
    rows = rows.merge(index, on="RID", how="inner")
    elapsed = (rows["bl_dt"] - rows["visit_dt"]).dt.days
    rows = rows.loc[elapsed.between(0, max_days)].copy()

    phase = rows["COLPROT"].fillna(rows["_entry_phase"])
    code = _labels(rows["VISCODE"]).fillna(_labels(rows["VISCODE2"]))
    official = code.eq(phase.map(BASELINE_VISIT)) | code.eq("bl")
    screen = code.isin({"sc", "scmri"}) | pd.Series(
        [v in SCREEN_VISITS.get(p, ()) for p, v in zip(phase, code)], index=rows.index
    )
    same_phase = phase.eq(rows["_entry_phase"])
    linked_screen = screen & rows["ORIGPROT"].eq(rows["_entry_phase"])
    visit = _labels(rows["VISIT"])
    visit_phase = visit.str.split(n=1).str[0]
    visit_name = visit.str.split(n=1).str[1]
    labelled_entry = visit_phase.eq(rows["_entry_phase"].str.lower()) & visit_name.str.match(
        r"^(?:screening|baseline)(?:$|[\s-])", na=False
    )

    eligible = (same_phase & (official | screen)) | linked_screen | labelled_entry
    rows = rows.loc[eligible].assign(_abl=_labels(rows.loc[eligible, "ABLFL"]).eq("y"))
    return rows.sort_values(["RID", "visit_dt", "_abl"], ascending=[True, False, False], kind="stable")


def clean_values(series, low, high):
    value = pd.to_numeric(series, errors="coerce")
    return value.where(value.between(low, high))


def add_scales(base, candidates, specs, *, fill=False):
    for col, name, low, high in specs:
        cleaned = clean_values(candidates[col], low, high)
        choice = candidates[["RID", "visit_dt"]].assign(value=cleaned).dropna(subset=["value"]).drop_duplicates("RID").set_index("RID")
        values, dates = choice["value"], choice["visit_dt"]
        if fill:
            missing = base[name].isna()
            base[name] = base[name].fillna(values)
            base[f"_date_{name}"] = base[f"_date_{name}"].where(~missing, dates)
        else:
            base[name] = values
            base[f"_date_{name}"] = dates


FINAL_CUT = pd.Timestamp("2026-11-20")
DAYS_PER_MONTH = 30.4375


def load_clinical_anchor(adni_raw_dir, directory):
    """Return the verified clinical index, baseline demographics, and dated diagnoses."""
    enrollment, diagnosis, _ = load_adni_index(adni_raw_dir, directory)
    base = enrollment.loc[enrollment["bl_dt"].notna(), ["RID", "ORIGPROT", "AGE", "SEX", "bl_dt", "bl_dx"]].copy()

    screening = _read(directory, "DM.csv", ["SUBJID", "ORIGPROT", "SESTDTC"])
    screening["RID"] = pd.to_numeric(screening["SUBJID"], errors="coerce").astype("Int64")
    screening["screen_dt"] = _dates(screening["SESTDTC"])
    keys = ["RID", "ORIGPROT"]
    dates = screening[keys + ["screen_dt"]].dropna().drop_duplicates()
    dates = dates.loc[~dates.duplicated(keys, keep=False)]
    base = base.merge(dates, on=keys, how="left", validate="one_to_one")
    base["age"] = age_at_index(base, "bl_dt")
    base["sex_male"] = base["SEX"].map({"Male": 1.0, "Female": 0.0})

    education = read_adni_measurements(directory, "PTDEMOG.csv", "VISDATE", ["PTEDUCAT"])
    base = base.set_index("RID")
    add_scales(base, prebaseline_rows(education, base), [("PTEDUCAT", "educ", 0.0, 30.0)])
    return base.reset_index(), diagnosis


def age_at_index(base, date_col):
    days = (base[date_col] - base["screen_dt"]).dt.days
    age = clean_values(base["AGE"], 40, 110) + days.where(days.ge(0)) / 365.25
    return clean_values(age, 40, 110)


def read_clinical_scores(directory):
    qc = read_adni_measurements(directory, "ADQS.csv", "ADT", ["PARAMCD", "AVAL"], id_column="SUBJID")
    return qc.loc[qc["PARAMCD"].isin(["MMSCORE", "CDRSB"])]


def read_cdr(directory):
    cdr = read_adni_measurements(directory, "CDR.csv", "VISDATE", ["CDRSB"])
    cdr["cdrsb_val"] = clean_values(cdr["CDRSB"], 0, 18)
    return cdr[["RID", "visit_dt", "cdrsb_val"]].dropna()


def before_index(rows, index, date_col, *, max_days=LOOKBACK_DAYS):
    """Join each candidate to its participant's index and retain the pre-index window."""
    indexes = index[["RID", "bl_dt"]].rename(columns={"bl_dt": "_index_dt"})
    matched = rows.merge(indexes, on="RID", how="inner", validate="many_to_one")
    days = (matched["_index_dt"] - matched[date_col]).dt.days
    return matched.loc[days.between(0, max_days)].drop(columns="_index_dt")


def add_clinical_scales(base, candidates):
    specs = (("MMSCORE", "mmse", 30.0), ("CDRSB", "cdrsb", 18.0))
    for param, name, high in specs:
        rows = candidates.loc[candidates["PARAMCD"].eq(param)]
        add_scales(base, rows, [("AVAL", name, 0.0, high)])


def add_followup_outcomes(base, diagnosis, cdr, *, date_col="bl_dt", dx_col="bl_dx", cutoff=FINAL_CUT):
    """Measure conversion, survival, and 24-month CDR-SB from the chosen index."""
    idx = base[[date_col]].reset_index()
    events = diagnosis.loc[diagnosis["visit_dt"].le(cutoff), ["RID", "visit_dt", "dx"]].merge(
        idx, on="RID", how="inner", validate="many_to_one"
    )
    elapsed_m = (events["visit_dt"] - events[date_col]).dt.days / DAYS_PER_MONTH
    events = events.assign(fu_m=elapsed_m).loc[elapsed_m.gt(0)]
    base["ev_dem_m"] = events.loc[events["dx"].eq(3)].groupby("RID")["fu_m"].min()
    base["max_fu_m"] = events.groupby("RID")["fu_m"].max()
    mci = base[dx_col].eq(2).fillna(False)
    has_followup = base["max_fu_m"].notna()
    event = base["ev_dem_m"].notna()
    base["surv_event"] = event.astype(float).where(mci & has_followup)
    base["surv_time_m"] = base["ev_dem_m"].where(event, base["max_fu_m"]).where(mci & has_followup)
    for horizon, lo, hi in ((24, 21, 27), (36, 33, 39)):
        closed = (base[date_col] + pd.to_timedelta(hi * DAYS_PER_MONTH, unit="D")).le(cutoff)
        base[f"mci_conv_{horizon}m"] = np.where(
            mci & closed & base["ev_dem_m"].le(hi),
            1.0,
            np.where(mci & closed & base["max_fu_m"].ge(lo), 0.0, np.nan),
        )

    later = cdr.loc[cdr["visit_dt"].le(cutoff)].merge(idx, on="RID", how="inner", validate="many_to_one")
    elapsed_m = (later["visit_dt"] - later[date_col]).dt.days / DAYS_PER_MONTH
    window = later.loc[elapsed_m.between(18, 30)].assign(_dist=elapsed_m.sub(24).abs())
    nearest = window.sort_values(["RID", "_dist", "visit_dt"]).drop_duplicates("RID").set_index("RID")
    closed = (base[date_col] + pd.to_timedelta(30.0 * DAYS_PER_MONTH, unit="D")).le(cutoff)
    base["cdrsb_24m"] = nearest["cdrsb_val"].reindex(base.index).where(closed)
