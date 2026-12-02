# Student Academic Risk Check

A machine-learning web app that flags college students who may be at academic risk, built for CS 105 final project.
It predicts `at_risk` (0/1) from attendance, quiz scores, learning-system activity and background details.

**Live app:** https://academic-risk-checker.streamlit.app &nbsp;·&nbsp; **Group:** Group One &nbsp;·&nbsp; BSIT - 4A (course code and section)_

> **Educational use only.** The model is trained on a synthetic dataset (`S1_student_academic_risk.csv`, provided by the instructor).
> Its results do not describe real students and must not be used for real academic decisions.

## What is in this repository

| Path | Purpose |
|---|---|
| `ml_final_project.ipynb` | Full workflow: profiling, leakage review, EDA, preprocessing, model comparison, tuning, evaluation, interpretation, fairness check, model saving |
| `app.py` | Streamlit app (pages: *Check a student*, *Batch (CSV)* and *About the model*) |
| `ui.py` | Page styling (CSS) and HTML builders for the result card and bars (no Streamlit code) |
| `icon.png` | Browser-tab icon used by the app |
| `sample_students.csv` | 30 example students for trying the *Batch (CSV)* page |
| `.streamlit/config.toml` | App theme (colors, light mode) |
| `model_utils.py` | Model loading, input validation, single and batch (CSV) prediction and explanation (no Streamlit code, so it can be tested alone) |
| `model/final_model.joblib` | Saved pipeline (preprocessing + Logistic Regression) |
| `model/model_metadata.json` | Threshold, test results, reference values and library versions used by the app |
| `data/S1_student_academic_risk.csv` | Dataset |
| `figures/` | Figures produced by the notebook (for the report) |
| `requirements.txt` | Pinned library versions (written by the notebook) |

## Run the notebook

**Google Colab:** upload `ml_final_project.ipynb` and `S1_student_academic_risk.csv`, then *Runtime → Run all*.
**Locally:** put the CSV in `data/`, install the requirements, and open the notebook in Jupyter.
Running it regenerates `model/`, `figures/` and `requirements.txt`. All random seeds are fixed (`SEED = 42`).

## Run the app locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Method in one paragraph

Stratified 80/20 train/test split (seed 42). All preprocessing is inside a scikit-learn `Pipeline` (median imputation with missing flags,
an `Unknown` category for blank `internet_access`, one-hot and ordinal encoding, scaling). Four models are compared with 5-fold
cross-validation and tuned with randomized search on F1 of the at-risk class; the simplest model within one standard deviation of the best
(Logistic Regression) is chosen. The decision threshold (0.45) is chosen from out-of-fold training predictions. The test set is used once.

## Team contributions

| Member | Role | Contribution | % |
|---|---|---|---|
| Miguel Josue | Project leader; notebook and proposal | Project coordination and problem framing; most of the notebook (profiling, leakage review, EDA, preprocessing pipeline, train/test split); project proposal. | 25%|
| Kenneth Celestra | Modeling and model selection | Baseline and candidate model training, stratified 5-fold cross-validation, class weighting, randomized-search tuning and final model selection. | 20%|
| John Lyxton Camarista | UI/UX design and validation | UI/UX design and user flow; specification of input-validation rules and error handling. | 20% |
| Jason Lloyd Mijares | Application development; technical report | Streamlit app implementation (form, validation, prediction, explanations, CSV batch upload); IMRaD technical report. | 20%|
| Gabriel Benedicto | Presentation and documentation | Presentation slides and supporting project documents. | 15% |

*P.S. Commit 0b8f2ef was made by Kenneth Celestra on his own computer. It appears under Josue Miguel's name and email because the repository folder was copied from Josue's machine, including its local git config, which overrides Kenneth's global settings. The contents of the commit are unchanged.*

## Data source

Instructor-provided synthetic dataset for the course (Western Visayas, Philippines context). Not for real-world inference.
