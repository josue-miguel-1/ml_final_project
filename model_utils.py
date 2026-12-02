"""Helpers shared by the Streamlit app: loading, input validation, prediction, explanation.

Kept free of any Streamlit code so it can be tested on its own.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "final_model.joblib"
META_PATH = BASE_DIR / "model" / "model_metadata.json"

PROGRAMS = ["BSCS", "BSIT", "BSIS", "BSEMC"]
STRANDS = ["ABM", "GAS", "HUMSS", "STEM", "TVL"]
INCOME_BANDS = ["Below 10k", "10k-20k", "20k-40k", "40k-80k", "Above 80k"]
INTERNET = ["Home WiFi", "Mobile Data"]

# Field label, plain-language help, hard limits used for validation.
LABELS = {
    "program": "Program",
    "year_level": "Year level",
    "shs_strand": "Senior high school strand",
    "shs_gwa": "Senior high school general weighted average",
    "attendance_rate": "Attendance rate (%)",
    "weekly_study_hours": "Weekly study hours",
    "works_part_time": "Works part time",
    "commute_minutes": "Commute time (minutes, one way)",
    "internet_access": "Main internet access",
    "monthly_family_income": "Monthly family income",
    "lms_logins_per_week": "Learning-system (LMS) logins per week",
    "avg_quiz_score": "Average quiz score",
    "scholarship": "Has a scholarship",
}
NUMERIC_LIMITS = {  # (min, max, whole_number_only)
    "year_level": (1, 4, True),
    "shs_gwa": (60, 100, False),
    "attendance_rate": (0, 100, False),
    "weekly_study_hours": (0, 80, False),
    "commute_minutes": (0, 300, False),
    "lms_logins_per_week": (0, 60, True),
    "avg_quiz_score": (0, 100, False),
}
REQUIRED = ["program", "year_level", "shs_strand", "shs_gwa", "attendance_rate", "works_part_time",
            "monthly_family_income", "lms_logins_per_week", "avg_quiz_score", "scholarship"]
OPTIONAL = ["weekly_study_hours", "commute_minutes", "internet_access"]  # the model was trained with some of these missing


class ModelUnavailable(RuntimeError):
    """Raised when the model files cannot be loaded."""


def load_artifacts():
    """Return (pipeline, metadata). Raises ModelUnavailable with a user-safe message."""
    try:
        pipe = joblib.load(MODEL_PATH)
        meta = json.loads(META_PATH.read_text())
    except FileNotFoundError as exc:
        raise ModelUnavailable("The model files are missing from this deployment.") from exc
    except Exception as exc:  # version mismatch, corrupt file, ...
        raise ModelUnavailable("The model could not be loaded. Check that the library versions match requirements.txt.") from exc
    return pipe, meta


def _yes_no(value) -> int | None:
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("yes", "y", "1", "true"):
            return 1
        if v in ("no", "n", "0", "false"):
            return 0
        return None
    if value in (0, 1, True, False):
        return int(value)
    return None


def validate_inputs(raw: dict, meta: dict | None = None):
    """Check a dict of raw form values.

    Returns (clean, errors, warnings): `clean` has the model's raw columns (optional ones may be NaN),
    `errors` blocks prediction, `warnings` are shown but do not block it.
    """
    clean, errors, warnings = {}, [], []
    choices = {"program": PROGRAMS, "shs_strand": STRANDS, "monthly_family_income": INCOME_BANDS}
    for col in ["program", "shs_strand", "monthly_family_income"]:
        v = raw.get(col)
        if v in (None, ""):
            errors.append(f"{LABELS[col]} is required.")
        elif v not in choices[col]:
            errors.append(f"{LABELS[col]} must be one of: {', '.join(choices[col])}.")
        else:
            clean[col] = v
    for col in ["works_part_time", "scholarship"]:
        v = _yes_no(raw.get(col))
        if v is None:
            errors.append(f"{LABELS[col]}: choose Yes or No.")
        else:
            clean[col] = v
    for col, (lo, hi, whole) in NUMERIC_LIMITS.items():
        v = raw.get(col)
        optional = col in OPTIONAL
        if v is None or (isinstance(v, str) and v.strip() == "") or (isinstance(v, float) and np.isnan(v)):
            if optional:
                clean[col] = np.nan
            else:
                errors.append(f"{LABELS[col]} is required.")
            continue
        try:
            num = float(v)
        except (TypeError, ValueError):
            errors.append(f"{LABELS[col]} must be a number.")
            continue
        if not np.isfinite(num):
            errors.append(f"{LABELS[col]} must be a real number.")
        elif not lo <= num <= hi:
            errors.append(f"{LABELS[col]} must be between {lo} and {hi}.")
        elif whole and num != int(num):
            errors.append(f"{LABELS[col]} must be a whole number.")
        else:
            clean[col] = num
            if meta and col in meta.get("training_ranges", {}):
                tlo, thi = meta["training_ranges"][col]
                if num < tlo or num > thi:
                    warnings.append(f"{LABELS[col]} ({num:g}) is outside the range the model learned from "
                                    f"({tlo:g}–{thi:g}), so the result is less reliable.")
    v = raw.get("internet_access")
    if v in (None, "", "Not sure / not provided"):
        clean["internet_access"] = np.nan
    elif v in INTERNET:
        clean["internet_access"] = v
    else:
        errors.append(f"{LABELS['internet_access']} must be one of: {', '.join(INTERNET)}, or left blank.")
    return clean, errors, warnings


def to_frame(clean: dict, meta: dict) -> pd.DataFrame:
    """One-row DataFrame with the exact column order the pipeline was trained on."""
    cols = meta["feature_columns"]
    return pd.DataFrame([{c: clean.get(c, np.nan) for c in cols}], columns=cols)


def explain_row(pipe, row: pd.DataFrame, reference: dict):
    """Change in risk score when each feature is replaced by a typical value (positive = raises this student's score)."""
    base = float(pipe.predict_proba(row)[0, 1])
    effects = {}
    for c in row.columns:
        alt = row.copy()
        alt[c] = reference[c]
        effects[c] = base - float(pipe.predict_proba(alt)[0, 1])
    return base, effects


def score_band(score: float, meta: dict):
    for b in meta.get("score_bands", []):
        if b["low"] <= score < b["high"] or (score >= b["high"] and b["high"] >= 1.0):
            return b
    return None


def describe_value(col: str, value) -> str:
    if isinstance(value, float) and np.isnan(value):
        return "not provided"
    if col in ("works_part_time", "scholarship"):
        return "yes" if value else "no"
    if isinstance(value, (int, float, np.floating)):
        return f"{value:g}"
    return str(value)


def predict(pipe, meta: dict, clean: dict) -> dict:
    """Return the score, whether it crosses the alert threshold, and the top reasons."""
    row = to_frame(clean, meta)
    score, effects = explain_row(pipe, row, meta["reference_values"])
    threshold = meta["threshold"]
    flagged = score >= threshold
    reasons = []
    for col, eff in sorted(effects.items(), key=lambda kv: -abs(kv[1])):
        if abs(eff) < 0.005:  # under half a point of score: not worth showing
            continue
        reasons.append({
            "feature": col, "label": LABELS[col], "value": describe_value(col, row[col].iloc[0]),
            "effect_points": round(eff * 100, 1), "direction": "raises" if eff > 0 else "lowers",
        })
    return {"score": score, "threshold": threshold, "flagged": bool(flagged),
            "band": score_band(score, meta), "reasons": reasons[:6], "all_effects": effects}


def plain_language(result: dict) -> str:
    s, t = result["score"], result["threshold"]
    if result["flagged"]:
        head = f"This student's risk score is {s:.2f}, at or above the alert level of {t:.2f}. The student is flagged for a check-in."
    else:
        head = f"This student's risk score is {s:.2f}, below the alert level of {t:.2f}. The student is not flagged."
    b = result.get("band")
    if b:
        head += (f" In the training data, about {b['at_risk_rate']:.0%} of students with scores between "
                 f"{b['low']:.1f} and {b['high']:.1f} were actually at risk.")
    return head


# --------------------------------------------------------------------------- batch (CSV) prediction
MAX_BATCH_ROWS = 2000
_ID_COLUMNS = ("student_id", "id", "name")


def template_csv(meta: dict) -> str:
    """A small example file the user can download, fill in and upload again."""
    cols = ["student_id"] + list(meta["feature_columns"])
    rows = [
        {"student_id": "EXAMPLE-1", "program": "BSIT", "year_level": 2, "shs_strand": "STEM", "shs_gwa": 85,
         "attendance_rate": 60, "weekly_study_hours": 5, "works_part_time": "Yes", "commute_minutes": 90,
         "internet_access": "Mobile Data", "monthly_family_income": "Below 10k", "lms_logins_per_week": 6,
         "avg_quiz_score": 62, "scholarship": "No"},
        {"student_id": "EXAMPLE-2", "program": "BSCS", "year_level": 2, "shs_strand": "STEM", "shs_gwa": 92,
         "attendance_rate": 97, "weekly_study_hours": "", "works_part_time": "No", "commute_minutes": "",
         "internet_access": "", "monthly_family_income": "Above 80k", "lms_logins_per_week": 18,
         "avg_quiz_score": 92, "scholarship": "Yes"},
    ]
    return pd.DataFrame(rows, columns=cols).to_csv(index=False)


def _clean_cell(value):
    return None if (isinstance(value, float) and np.isnan(value)) else value


def _canonical(value, options):
    """Accept different capitalisation and dash styles (for example 'bsit', '10k–20k')."""
    if isinstance(value, str):
        v = value.strip().replace("\u2013", "-").replace("\u2014", "-")
        for opt in options:
            if v.lower() == opt.lower():
                return opt
        return v
    return value


def _safe_cell(value):
    """Stop spreadsheet programs from running a cell that starts with =, +, - or @ when the results file is opened."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@"):
        return "'" + value
    return value


def predict_batch(pipe, meta: dict, df: pd.DataFrame) -> dict:
    """Score many students at once.

    Returns a dict with: `results` (DataFrame sorted by score, or None), `skipped` (rows with problems and the reason),
    `missing_columns`, `ignored_columns`, `error` (a user-safe message or None) and `n_rows`.
    Each row goes through the same validation as the single-student form, so the rules cannot drift apart.
    """
    out = {"results": None, "skipped": pd.DataFrame(columns=["Row", "Student", "Problem"]),
           "missing_columns": [], "ignored_columns": [], "error": None, "n_rows": int(len(df))}
    d = df.copy()
    d.columns = [re.sub(r"[\s\-]+", "_", str(c).strip().lower()) for c in d.columns]
    cols = list(meta["feature_columns"])
    missing = [c for c in REQUIRED if c not in d.columns]
    if missing:
        out["missing_columns"] = missing
        out["error"] = "The file is missing required columns: " + ", ".join(missing) + "."
        return out
    if len(d) == 0:
        out["error"] = "The file has a header but no student rows."
        return out
    if len(d) > MAX_BATCH_ROWS:
        out["error"] = f"The file has {len(d):,} rows. Please upload at most {MAX_BATCH_ROWS:,} students at a time."
        return out
    id_col = next((c for c in _ID_COLUMNS if c in d.columns), None)
    out["ignored_columns"] = [c for c in d.columns if c not in cols and c != id_col]

    valid_rows, meta_rows, skipped = [], [], []
    for i, rec in enumerate(d.to_dict("records"), start=1):
        raw = {c: _clean_cell(rec.get(c)) for c in cols}
        for col, options in (("program", PROGRAMS), ("shs_strand", STRANDS),
                             ("monthly_family_income", INCOME_BANDS), ("internet_access", INTERNET)):
            raw[col] = _canonical(raw[col], options)
        clean, errors, warnings = validate_inputs(raw, meta)
        who = "" if id_col is None else str(_clean_cell(rec.get(id_col)) or "")
        if errors:
            skipped.append({"Row": i, "Student": _safe_cell(who), "Problem": " ".join(errors)})
            continue
        valid_rows.append({c: clean.get(c, np.nan) for c in cols})
        meta_rows.append({"Row": i, "Student": _safe_cell(who), "outside": bool(warnings)})
    if skipped:
        out["skipped"] = pd.DataFrame(skipped)
    if not valid_rows:
        out["error"] = "None of the rows could be scored. See the problems listed below."
        return out

    frame = pd.DataFrame(valid_rows, columns=cols)
    frame["internet_access"] = frame["internet_access"].astype(object)
    score = pipe.predict_proba(frame)[:, 1]
    ref = meta["reference_values"]
    effects = {}
    for c in cols:  # one pass per feature (not per student), so large files stay fast
        alt = frame.copy()
        alt[c] = ref[c]
        if c == "internet_access":
            alt[c] = alt[c].astype(object)
        effects[c] = score - pipe.predict_proba(alt)[:, 1]
    eff = pd.DataFrame(effects)
    top_col = eff.abs().idxmax(axis=1)
    threshold = meta["threshold"]
    records = []
    for k, (m, sc) in enumerate(zip(meta_rows, score)):
        c = top_col.iloc[k]
        e = float(eff.iloc[k][c])
        factor = "No single factor stands out" if abs(e) < 0.005 else f"{LABELS[c]} ({'raises' if e > 0 else 'lowers'})"
        band = score_band(float(sc), meta)
        rec = {"Row": m["Row"]}
        if id_col is not None:
            rec["Student"] = m["Student"]
        rec.update({
            "Risk score": round(float(sc), 3),
            "Alert": "Flagged" if sc >= threshold else "Not flagged",
            "At risk in similar band": None if band is None else round(float(band["at_risk_rate"]), 3),
            "Main factor": factor,
            "Note": "Value outside the range the model learned from" if m["outside"] else "",
        })
        records.append(rec)
    out["results"] = pd.DataFrame(records).sort_values("Risk score", ascending=False, kind="stable").reset_index(drop=True)
    return out