"""Student Academic Risk — Streamlit app (educational demo built on synthetic data)."""
import logging

import pandas as pd
import streamlit as st

import model_utils as mu

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("risk_app")

st.set_page_config(page_title="Student Academic Risk Check", page_icon="🎓", layout="centered")

DISCLAIMER = ("**Educational use only.** This tool was trained on a synthetic (computer-generated) dataset made for a course. "
              "Its results do not describe real students and must not be used for real academic decisions.")


@st.cache_resource(show_spinner="Loading the model...")
def get_artifacts():
    return mu.load_artifacts()


try:
    pipe, meta = get_artifacts()
except mu.ModelUnavailable as exc:
    st.error(f"The app cannot start: {exc}")
    st.stop()

page = st.sidebar.radio("Page", ["Check a student", "About the model"])
st.sidebar.info(DISCLAIMER)


# --------------------------------------------------------------------------- Predict page
def predict_page():
    st.title("Student Academic Risk Check")
    st.write("Enter a student's details for the current term. The model returns a **risk score** and the main reasons behind it, "
             "to help an adviser decide who to check in with first.")
    st.warning(DISCLAIMER)
    ref = meta["reference_values"]

    with st.form("student_form"):
        c1, c2 = st.columns(2)
        with c1:
            program = st.selectbox(mu.LABELS["program"], mu.PROGRAMS, index=mu.PROGRAMS.index(ref["program"]))
            year_level = st.number_input(mu.LABELS["year_level"], 1, 4, int(ref["year_level"]), step=1)
            strand = st.selectbox(mu.LABELS["shs_strand"], mu.STRANDS, index=mu.STRANDS.index(ref["shs_strand"]))
            gwa = st.number_input(mu.LABELS["shs_gwa"], 60.0, 100.0, float(ref["shs_gwa"]), step=0.1)
            income = st.selectbox(mu.LABELS["monthly_family_income"], mu.INCOME_BANDS, index=mu.INCOME_BANDS.index(ref["monthly_family_income"]))
            part_time = st.radio(mu.LABELS["works_part_time"], ["No", "Yes"], horizontal=True)
            scholarship = st.radio(mu.LABELS["scholarship"], ["No", "Yes"], horizontal=True)
        with c2:
            attendance = st.number_input(mu.LABELS["attendance_rate"], 0.0, 100.0, float(ref["attendance_rate"]), step=0.5,
                                         help="Share of classes attended so far this term.")
            quiz = st.number_input(mu.LABELS["avg_quiz_score"], 0.0, 100.0, float(ref["avg_quiz_score"]), step=0.5)
            logins = st.number_input(mu.LABELS["lms_logins_per_week"], 0, 60, int(ref["lms_logins_per_week"]), step=1)
            study_unknown = st.checkbox("Study hours: not known")
            study = st.number_input(mu.LABELS["weekly_study_hours"], 0.0, 80.0, float(ref["weekly_study_hours"]), step=0.5)
            commute_unknown = st.checkbox("Commute time: not known")
            commute = st.number_input(mu.LABELS["commute_minutes"], 0.0, 300.0, float(ref["commute_minutes"]), step=5.0)
            internet = st.selectbox(mu.LABELS["internet_access"], ["Not sure / not provided"] + mu.INTERNET)
        submitted = st.form_submit_button("Check this student", type="primary")

    if not submitted:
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

    st.subheader("Result")
    left, right = st.columns([1, 2])
    left.metric("Risk score", f"{result['score']:.2f}", help="Higher means more similar to students who ended up at risk. It is a score, not a probability.")
    if result["flagged"]:
        right.error("**Flagged: suggest a check-in.**")
    else:
        right.success("**Not flagged.**")
    st.write(mu.plain_language(result))
    st.progress(min(max(result["score"], 0.0), 1.0))
    st.caption(f"Alert level: {result['threshold']:.2f}. Roughly half of flagged students turn out not to be at risk, so treat a flag as a prompt for a conversation, not a label.")

    st.subheader("Why this score?")
    reasons = result["reasons"]
    if not reasons:
        st.write("No single factor moves this student's score noticeably away from a typical student's.")
    else:
        st.write("Each line shows how many points of risk score this factor adds or removes compared with a typical student.")
        for r in reasons:
            sign = "+" if r["effect_points"] > 0 else ""
            st.write(f"- **{r['label']}** = {r['value']} **{r['direction']}** the score by {sign}{r['effect_points']} points.")
        chart = pd.DataFrame({"points of risk score": [r["effect_points"] for r in reasons]}, index=[r["label"] for r in reasons])
        st.bar_chart(chart)
    st.caption("These explanations show what the model relies on. They do not prove what causes a student to be at risk.")


# --------------------------------------------------------------------------- About page
def about_page():
    st.title("About the model")
    st.warning(DISCLAIMER)
    ds, test = meta["dataset"], meta["test_metrics_chosen_threshold"]

    st.header("What it does")
    st.write("It estimates whether a college student is **at risk academically** from attendance, quiz scores, learning-system activity, "
             "and background details. Attendance and quiz scores are measured during the term, so the tool is meant for mid-term check-ins.")

    st.header("Algorithm")
    st.write(f"**{meta['algorithm']}.** Four tuned models were compared with 5-fold cross-validation: Logistic Regression, Random Forest, "
             "Gradient Boosting, and a voting combination. They scored the same within noise, so the simplest, Logistic Regression, was chosen.")

    st.header("Dataset")
    st.write(f"{ds['name']}: {ds['rows']:,} students, of whom {ds['at_risk_share']:.1%} are labeled at risk. "
             f"{ds['train_rows']:,} were used for training and tuning; {ds['test_rows']:,} were held back and used once for the test results below.")

    st.header("Test performance")
    st.write(f"On the held-out test students, at the alert level of {meta['threshold']:.2f}:")
    table = pd.DataFrame({"Result": [
        f"{test['recall (at risk)']:.3f}", f"{test['precision (at risk)']:.3f}", f"{test['F1 (at risk)']:.3f}",
        f"{test['accuracy']:.3f}", f"{test['F1 (macro)']:.3f}", f"{test['ROC-AUC']:.3f}"]},
        index=["Recall (share of at-risk students caught)", "Precision (share of flags that were right)", "F1, at-risk class",
               "Accuracy", "F1, macro average", "ROC-AUC"])
    st.table(table)
    st.write("In plain terms: the model catches most at-risk students, but about half of the students it flags are false alarms.")

    st.header("What matters most to the model")
    imp = pd.Series(meta["permutation_importance"]).sort_values(ascending=False).head(8)
    imp.index = [mu.LABELS.get(i, i) for i in imp.index]
    st.bar_chart(imp.rename("importance (drop in ROC-AUC)"))

    st.header("How to read the score")
    st.write("The score runs from 0 to 1 and ranks students from least to most similar to at-risk students. It is **not a probability**: "
             "the table shows how often students in each score band were actually at risk in the training data (measured with cross-validation).")
    bands = pd.DataFrame(meta["score_bands"])
    bands["Score band"] = bands.apply(lambda r: f"{r['low']:.1f} to {r['high']:.1f}", axis=1)
    bands["Actually at risk"] = bands["at_risk_rate"].map("{:.0%}".format)
    st.table(bands[["Score band", "Actually at risk", "n"]].rename(columns={"n": "Students"}).set_index("Score band"))

    st.header("Limitations")
    st.markdown(
        "- The data is synthetic, so results say nothing about real students.\n"
        "- The model finds associations, not causes.\n"
        "- It was tested on 500 students (152 at risk), so the numbers carry uncertainty.\n"
        "- Students from lower-income households and those who work part time receive more false alarms.\n"
        "- It is a prompt for an adviser's judgment and should never decide anything on its own.\n"
        "- The app does not store any information you enter."
    )
    st.caption(f"Trained {meta['trained_on']} with scikit-learn {meta['versions']['scikit-learn']}.")


if page == "Check a student":
    predict_page()
else:
    about_page()
