"""Streamlit demo for Spam classifier."""

import re
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_STATE = 42
DATA_PATH = Path(__file__).parent / "data" / "SpamAssasin.csv"


def parse_sender(value):
    value = str(value or "")
    match = re.search(
        r"(?:(.*?)\s*)?<([^<>]+@[^<>]+)>|([A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,})",
        value,
        re.I,
    )
    if not match:
        return "unknown", 0
    if match.group(2):
        display_name, address = (match.group(1) or "").strip().strip('"'), match.group(2)
    else:
        display_name, address = "", match.group(3)
    local_part, _, domain = address.lower().rpartition("@")
    display_tokens = set(re.findall(r"[a-z0-9]+", display_name.lower()))
    local_tokens = set(re.findall(r"[a-z0-9]+", local_part.lower()))
    mismatch = int(bool(display_tokens and local_tokens and not (display_tokens & local_tokens)))
    return domain or "unknown", mismatch


def build_features(frame):
    features = pd.DataFrame(index=frame.index)
    subject = frame["subject"].fillna("").astype(str)
    body = frame["body"].fillna("").astype(str)
    features["message"] = "Subject: " + subject + "\nBody: " + body
    sender_parts = frame["sender"].fillna("").map(parse_sender)
    features["sender_domain"] = sender_parts.map(lambda part: part[0])
    if "receiver" in frame:
        features["receiver_domain"] = frame["receiver"].fillna("").map(lambda value: parse_sender(value)[0])
    else:
        features["receiver_domain"] = "unknown"
    features["display_local_mismatch"] = sender_parts.map(lambda part: part[1])
    features["url_count"] = pd.to_numeric(frame.get("urls", 0), errors="coerce")
    if not isinstance(features["url_count"], pd.Series):
        features["url_count"] = 0
    features["url_count"] = features["url_count"].fillna(0).clip(lower=0)
    parsed_date = pd.to_datetime(frame.get("date", ""), errors="coerce", utc=True)
    if not isinstance(parsed_date, pd.Series):
        parsed_date = pd.Series(pd.NaT, index=frame.index)
    features["send_hour_utc"] = parsed_date.dt.hour.fillna(-1)
    features["send_weekday_utc"] = parsed_date.dt.dayofweek.fillna(-1)
    return features


def create_pipeline():
    features = ColumnTransformer(
        transformers=[
            ("text", TfidfVectorizer(
                lowercase=True, strip_accents="unicode", stop_words="english",
                min_df=2, sublinear_tf=True
            ), "message"),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), ["sender_domain", "receiver_domain"]),
            ("numeric", StandardScaler(), ["url_count", "display_local_mismatch", "send_hour_utc", "send_weekday_utc"]),
        ],
        remainder="drop",
    )
    return Pipeline([
        ("features", features),
        ("classifier", LogisticRegression(max_iter=1500, random_state=RANDOM_STATE)),
    ])


@st.cache_resource(show_spinner="Training the five-fold tuned model on first launch…")
def load_model_and_metrics():
    emails = pd.read_csv(DATA_PATH)
    features = build_features(emails)
    labels = emails["label"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.20, random_state=RANDOM_STATE, stratify=labels
    )
    search = GridSearchCV(
        create_pipeline(),
        {
            "features__text__max_features": [30_000, 100_000],
            "features__text__ngram_range": [(1, 1), (1, 2)],
            "classifier__C": [0.5, 2.0],
            "classifier__class_weight": [None, "balanced"],
        },
        scoring="average_precision", cv=5, n_jobs=-1, refit=True, return_train_score=True,
    )
    search.fit(X_train, y_train)
    probabilities = search.best_estimator_.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    metrics = {
        "test_accuracy": accuracy_score(y_test, predictions),
        "spam_precision": precision_score(y_test, predictions, zero_division=0),
        "spam_recall": recall_score(y_test, predictions, zero_division=0),
        "average_precision": average_precision_score(y_test, probabilities),
        "cv_average_precision": search.best_score_,
        "best_params": search.best_params_,
    }
    thresholds = []
    for threshold in [0.20, 0.35, 0.50, 0.65, 0.80]:
        predictions = (probabilities >= threshold).astype(int)
        thresholds.append({
            "threshold": threshold,
            "spam_precision": precision_score(y_test, predictions, zero_division=0),
            "spam_recall": recall_score(y_test, predictions, zero_division=0),
            "ham_false_positive_rate": (((predictions == 1) & (y_test.to_numpy() == 0)).sum() / (y_test == 0).sum()),
        })
    vectorizer = search.best_estimator_.named_steps["features"].named_transformers_["text"]
    text_slice = search.best_estimator_.named_steps["features"].output_indices_["text"]
    coefficients = search.best_estimator_.named_steps["classifier"].coef_[0][text_slice]
    terms = vectorizer.get_feature_names_out()
    strongest_spam = pd.DataFrame({"term": terms[coefficients.argsort()[-15:][::-1]], "coefficient": coefficients[coefficients.argsort()[-15:][::-1]]})
    strongest_ham = pd.DataFrame({"term": terms[coefficients.argsort()[:15]], "coefficient": coefficients[coefficients.argsort()[:15]]})
    cv_results = pd.DataFrame(search.cv_results_)
    return search.best_estimator_, metrics, cv_results, pd.DataFrame(thresholds), strongest_spam, strongest_ham


st.set_page_config(page_title="Spam Classification Demo", layout="centered")
st.title("Spam Classification Demo")
st.write(
    "Write a mock email and see how the tuned TF-IDF + metadata classifier scores it. "
)

with st.form("email_form"):
    sender = st.text_input("Sender", "Rewards Team <offers@example.net>")
    receiver = st.text_input("Receiver (optional)", "")
    sent_at = st.text_input("Sent date and time (optional)", "2026-11-14 09:30:00")
    subject = st.text_input("Subject", "You have won a prize")
    body = st.text_area(
        "Email body",
        "Claim your reward today by clicking the link and entering your details.",
        height=180,
    )
    urls = st.number_input("Number of URLs", min_value=0, max_value=100, value=1, step=1)
    threshold = st.slider("Spam decision threshold", 0.05, 0.95, 0.50, 0.05)
    submitted = st.form_submit_button("Test this email")

if submitted:
    model, metrics, _, _, _, _ = load_model_and_metrics()
    mock_email = pd.DataFrame([{
        "sender": sender,
        "receiver": receiver,
        "date": sent_at,
        "subject": subject,
        "body": body,
        "urls": int(urls),
    }])
    spam_probability = model.predict_proba(build_features(mock_email))[0, 1]
    st.subheader("Prediction")
    if spam_probability >= threshold:
        st.error(f"Likely spam - estimated spam score: {spam_probability:.1%}")
    else:
        st.success(f"Likely ham - estimated spam score: {spam_probability:.1%}")
    st.progress(float(spam_probability), text="Estimated spam score")
    st.caption(f"Threshold: {threshold:.0%}. Changing it changes the spam/ham decision.")

    with st.expander("Reference test-set results"):
        st.write("These are recomputed on the demo's first run, using the notebook's split and tuning grid.")
        st.metric("Test accuracy at threshold 0.50", f"{metrics['test_accuracy']:.3f}")
        col1, col2 = st.columns(2)
        col1.metric("Spam precision", f"{metrics['spam_precision']:.3f}")
        col2.metric("Spam recall", f"{metrics['spam_recall']:.3f}")
        st.metric("Spam average precision", f"{metrics['average_precision']:.3f}")
        st.caption(f"Best five-fold CV average precision: {metrics['cv_average_precision']:.3f}")
