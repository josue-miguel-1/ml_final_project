"""Student Academic Risk — Streamlit app (educational demo built on synthetic data)."""
import logging
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

import model_utils as mu
import ui

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("risk_app")

st.set_page_config(page_title="Student Academic Risk Check", page_icon=Image.open(Path(__file__).parent / "icon.png"), layout="centered",
                   initial_sidebar_state="collapsed")
st.markdown(ui.CSS, unsafe_allow_html=True)

DISCLAIMER = ("Educational use only. This tool was trained on a synthetic (computer-generated) dataset made for a course. "
              "Its results do not describe real students and must not be used for real academic decisions.")


@st.cache_resource(show_spinner="Loading the model...")
def get_artifacts():
    return mu.load_artifacts()


st.markdown(ui.header_html(), unsafe_allow_html=True)
st.markdown(ui.notice_html(DISCLAIMER), unsafe_allow_html=True)

try:
    pipe, meta = get_artifacts()
except mu.ModelUnavailable as exc:
    st.error(f"The app cannot start: {exc}")
    st.stop()


# --------------------------------------------------------------------------- Predict page
def predict_page():
    ref = meta["reference_values"]

    with st.form("student_form"):
        with st.container(border=True):
            st.markdown(ui.section_title("Student background", "Who the student is."), unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            program = c1.selectbox(mu.LABELS["program"], mu.PROGRAMS, index=mu.PROGRAMS.index(ref["program"]))
            year_level = c2.number_input(mu.LABELS["year_level"], 1, 4, int(ref["year_level"]), step=1)
            strand = c1.selectbox(mu.LABELS["shs_strand"], mu.STRANDS, index=mu.STRANDS.index(ref["shs_strand"]))
            gwa = c2.number_input(mu.LABELS["shs_gwa"], 60.0, 100.0, float(ref["shs_gwa"]), step=0.1)
            income = c1.selectbox(mu.LABELS["monthly_family_income"], mu.INCOME_BANDS,
                                  index=mu.INCOME_BANDS.index(ref["monthly_family_income"]))
            internet = c2.selectbox(mu.LABELS["internet_access"], ["Not sure / not provided"] + mu.INTERNET)
            part_time = c1.radio(mu.LABELS["works_part_time"], ["No", "Yes"], horizontal=True)
            scholarship = c2.radio(mu.LABELS["scholarship"], ["No", "Yes"], horizontal=True)

        with st.container(border=True):
            st.markdown(ui.section_title("This term's activity", "Measured so far this term."), unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            attendance = c1.number_input(mu.LABELS["attendance_rate"], 0.0, 100.0, float(ref["attendance_rate"]), step=0.5,
                                         help="Share of classes attended so far this term.")
            quiz = c2.number_input(mu.LABELS["avg_quiz_score"], 0.0, 100.0, float(ref["avg_quiz_score"]), step=0.5)
            logins = c1.number_input(mu.LABELS["lms_logins_per_week"], 0, 60, int(ref["lms_logins_per_week"]), step=1)

        with st.container(border=True):
            st.markdown(ui.section_title("Optional details", "Tick \"not known\" if you don't have the value."),
                        unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            study = c1.number_input(mu.LABELS["weekly_study_hours"], 0.0, 80.0, float(ref["weekly_study_hours"]), step=0.5)
            study_unknown = c1.checkbox("Study hours: not known")
            commute = c2.number_input(mu.LABELS["commute_minutes"], 0.0, 300.0, float(ref["commute_minutes"]), step=5.0)
            commute_unknown = c2.checkbox("Commute time: not known")

        submitted = st.form_submit_button("Check this student", type="primary", use_container_width=True)

    if not submitted:
        st.caption("Fields start at typical values. Change them to match the student, then press the button.")
        return

    raw = {
        "program": program, "year_level": year_level, "shs_strand": strand, "shs_gwa": gwa,
        "attendance_rate": attendance, "weekly_study_hours": None if study_unknown else study,
        "works_part_time": part_time, "commute_minutes": None if commute_unknown else commute,
        "internet_access": internet, "monthly_family_income": income, "lms_logins_per_week": logins,
        "avg_quiz_score": quiz, "scholarship": scholarship,
    }
    clean, errors, warnings = mu.validate_inputs(raw, meta)
    if errors:
        st.error("Please fix the following before checking:")
        for msg in errors:
            st.write(f"- {msg}")
        return
    for msg in warnings:
        st.warning(msg)

    try:
        result = mu.predict(pipe, meta, clean)
    except Exception:  # never show a raw stack trace to the user
        log.exception("prediction failed")
        st.error("Sorry, something went wrong while checking this student. Please check the values and try again.")
        return

    b = result.get("band")
    band_text = (f"In the training data, about {b['at_risk_rate']:.0%} of students with scores between "
                 f"{b['low']:.1f} and {b['high']:.1f} were actually at risk.") if b else None
    if result["flagged"]:
        sentence = (f"The risk score is at or above the alert level of {result['threshold']:.2f}, "
                    "so this student is flagged for a check-in.")
    else:
        sentence = f"The risk score is below the alert level of {result['threshold']:.2f}, so this student is not flagged."
    st.markdown(ui.result_card_html(result["score"], result["threshold"], result["flagged"], sentence, band_text),
                unsafe_allow_html=True)
    st.caption("Roughly half of flagged students turn out not to be at risk, so treat a flag as a prompt for a "
               "conversation, not a label.")

    st.markdown(ui.section_title("Why this score?",
                                 "Points of risk score each factor adds or removes compared with a typical student."),
                unsafe_allow_html=True)
    st.markdown(ui.factors_html(result["reasons"]), unsafe_allow_html=True)
    st.markdown("<div class='hint'>These explanations show what the model relies on. They do not prove what causes "
                "a student to be at risk.</div>", unsafe_allow_html=True)


# --------------------------------------------------------------------------- Batch page
def batch_page():
    st.markdown(ui.section_title("Check many students at once",
                                 "Upload a CSV file with one row per student. Nothing you upload is stored."),
                unsafe_allow_html=True)
    st.write("Download the template, fill in one row per student, then upload it. Each row is checked with the same "
             "rules as the single-student form, and rows with problems are skipped and listed so you can fix them.")
    st.download_button("Download the CSV template", mu.template_csv(meta), file_name="student_risk_template.csv",
                       mime="text/csv", key="dl_template")
    st.caption("Required columns: " + ", ".join(mu.REQUIRED) + ". Optional: " + ", ".join(mu.OPTIONAL) +
               ". A student_id column is kept in the results. Up to " + f"{mu.MAX_BATCH_ROWS:,}" + " students per file.")

    up = st.file_uploader("Upload a CSV file", type=["csv"], key="batch_upload")
    if up is None:
        return
    if up.size > 5 * 1024 * 1024:
        st.error("That file is larger than 5 MB. Please upload a smaller file.")
        return
    df = None
    for enc in ("utf-8-sig", "latin-1"):  # utf-8-sig also strips the hidden mark Excel adds to CSV files
        try:
            up.seek(0)
            df = pd.read_csv(up, encoding=enc)
            break
        except Exception:
            df = None
    if df is None:  # empty file, not really a CSV
        st.error("The file could not be read as a CSV. Check that it is a plain .csv file with a header row.")
        return

    try:
        with st.spinner("Scoring students..."):
            out = mu.predict_batch(pipe, meta, df)
    except Exception:
        log.exception("batch prediction failed")
        st.error("Sorry, something went wrong while scoring this file. Please check it against the template and try again.")
        return

    if out["error"]:
        st.error(out["error"])
    res, skipped = out["results"], out["skipped"]
    if out["ignored_columns"]:
        st.caption("Columns not used by the model: " + ", ".join(out["ignored_columns"]) + ".")
    if res is not None:
        flagged = int((res["Alert"] == "Flagged").sum())
        m1, m2, m3 = st.columns(3)
        m1.metric("Students scored", f"{len(res):,}")
        m2.metric("Flagged", f"{flagged:,}", help=f"Risk score at or above the alert level of {meta['threshold']:.2f}.")
        m3.metric("Rows skipped", f"{len(skipped):,}", help="Rows with a missing, invalid or out-of-range value.")
        st.markdown(ui.section_title("Results", "Highest risk scores first. A flag is a prompt for a conversation, "
                                                "not a label."), unsafe_allow_html=True)
        view = res.rename(columns={"At risk in similar band": "At risk in similar band (%)"})
        view["At risk in similar band (%)"] = (view["At risk in similar band (%)"] * 100).round(1)
        st.dataframe(
            view, use_container_width=True, hide_index=True,
            column_config={
                "Risk score": st.column_config.ProgressColumn("Risk score", min_value=0.0, max_value=1.0, format="%.2f"),
                "At risk in similar band (%)": st.column_config.NumberColumn(
                    "At risk in similar band (%)", format="%.0f%%",
                    help="Share of training students with a similar score who were actually at risk."),
            })
        st.download_button("Download the results (CSV)", view.to_csv(index=False).encode("utf-8"),
                           file_name="student_risk_results.csv", mime="text/csv", key="dl_results")
        bands = meta.get("score_bands", [])
        if bands:
            counts = [int(((res["Risk score"] >= b["low"]) & ((res["Risk score"] < b["high"]) | (b["high"] >= 1.0))).sum())
                      for b in bands]
            st.markdown(ui.section_title("How the scores are spread"), unsafe_allow_html=True)
            st.markdown(ui.hbars_html([(f"{b['low']:.1f} to {b['high']:.1f}", c, f"{c:,}") for b, c in zip(bands, counts)]),
                        unsafe_allow_html=True)
        if (res["Note"] != "").any():
            st.warning(f"{int((res['Note'] != '').sum())} row(s) have a value outside the range the model learned from, "
                       "so those scores are less reliable. They are marked in the Note column.")
    if len(skipped):
        st.markdown(ui.section_title("Rows that were skipped", "Fix these in your file and upload it again. "
                                                               "Row 1 is the first student under the header."),
                    unsafe_allow_html=True)
        st.dataframe(skipped, use_container_width=True, hide_index=True)


# --------------------------------------------------------------------------- About page
def about_page():
    ds, test = meta["dataset"], meta["test_metrics_chosen_threshold"]
    t1, t2, t3, t4 = st.tabs(["Overview", "Performance", "Reading the score", "Limitations"])

    with t1:
        st.markdown(ui.section_title("What it does"), unsafe_allow_html=True)
        st.write("It estimates whether a college student is **at risk academically** from attendance, quiz scores, "
                 "learning-system activity and background details. Attendance and quiz scores are measured during the "
                 "term, so the tool is meant for mid-term check-ins.")
        st.markdown(ui.section_title("Algorithm"), unsafe_allow_html=True)
        st.write(f"**{meta['algorithm']}.** Four tuned models were compared with 5-fold cross-validation: Logistic "
                 "Regression, Random Forest, Gradient Boosting and a voting combination. They scored the same within "
                 "noise, so the simplest, Logistic Regression, was chosen.")
        st.markdown(ui.section_title("Dataset"), unsafe_allow_html=True)
        st.write(f"{ds['name']}: {ds['rows']:,} students, of whom {ds['at_risk_share']:.1%} are labeled at risk. "
                 f"{ds['train_rows']:,} were used for training and tuning; {ds['test_rows']:,} were held back and used "
                 "once for the test results.")

    with t2:
        st.markdown(ui.section_title("Test performance",
                                     f"On held-out test students, at the alert level of {meta['threshold']:.2f}."),
                    unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Recall", f"{test['recall (at risk)']:.2f}", help="Share of truly at-risk students the model caught.")
        m2.metric("Precision", f"{test['precision (at risk)']:.2f}", help="Share of flagged students who really were at risk.")
        m3.metric("F1", f"{test['F1 (at risk)']:.2f}", help="Balance of precision and recall for the at-risk class.")
        m4.metric("ROC-AUC", f"{test['ROC-AUC']:.2f}", help="How well the score ranks at-risk above not-at-risk students (0.5 = chance, 1 = perfect).")
        st.write("In plain terms: the model catches most at-risk students, but about half of the students it flags are false alarms.")
        st.markdown(ui.section_title("What matters most to the model", "Drop in ROC-AUC when a feature is shuffled."),
                    unsafe_allow_html=True)
        imp = pd.Series(meta["permutation_importance"]).sort_values(ascending=False).head(8)
        items = [(mu.LABELS.get(k, k), float(v), f"{v:.3f}") for k, v in imp.items()]
        st.markdown(ui.hbars_html(items), unsafe_allow_html=True)

    with t3:
        st.markdown(ui.section_title("How to read the score"), unsafe_allow_html=True)
        st.write("The score runs from 0 to 1 and ranks students from least to most similar to at-risk students. It is "
                 "**not a probability**. The bars show how often students in each score band were actually at risk in the "
                 "training data (measured with cross-validation).")
        bands = meta["score_bands"]
        items = [(f"{b['low']:.1f} to {b['high']:.1f}  ({b['n']} students)", b["at_risk_rate"], f"{b['at_risk_rate']:.0%}")
                 for b in bands]
        st.markdown(ui.hbars_html(items, max_value=1.0), unsafe_allow_html=True)

    with t4:
        st.markdown(ui.section_title("Limitations"), unsafe_allow_html=True)
        st.markdown(
            "- The data is synthetic, so results say nothing about real students.\n"
            "- The model finds associations, not causes.\n"
            "- It was tested on 500 students (152 at risk), so the numbers carry uncertainty.\n"
            "- Students from lower-income households and those who work part time receive more false alarms.\n"
            "- It is a prompt for an adviser's judgment and should never decide anything on its own.\n"
            "- The app does not store any information you enter or upload."
        )
        st.caption(f"Trained {meta['trained_on']} with scikit-learn {meta['versions']['scikit-learn']}.")


tab_check, tab_batch, tab_about = st.tabs(["Check a student", "Batch (CSV)", "About the model"])
with tab_check:
    predict_page()
with tab_batch:
    batch_page()
with tab_about:
    about_page()