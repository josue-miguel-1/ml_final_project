"""Helpers shared by the Streamlit app: loading, input validation, prediction, explanation.

Kept free of any Streamlit code so it can be tested on its own.
"""
from __future__ import annotations

import json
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
