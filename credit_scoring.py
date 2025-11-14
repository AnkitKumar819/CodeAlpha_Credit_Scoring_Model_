import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve
import matplotlib.pyplot as plt
import joblib
import io

st.set_page_config(page_title="Credit Scoring Demo", layout="wide")
st.title("Credit Scoring Model — demo")

st.markdown("This demo trains a simple classifier on a synthetic credit dataset (income, debts, payment history, etc.) and displays evaluation metrics and visualizations.")

@st.cache_data
def load_data(path):
    return pd.read_csv(path)

data_path = "credit_data.csv"
df = load_data(data_path)

if st.sidebar.checkbox("Show raw data"):
    st.dataframe(df.sample(200))

st.sidebar.header("Model & Training options")
classifier_name = st.sidebar.selectbox("Classifier", ["Random Forest", "Logistic Regression"])
test_size = st.sidebar.slider("Test set proportion", 0.1, 0.5, 0.2)
random_state = st.sidebar.number_input("Random state", min_value=0, max_value=9999, value=42)

all_features = [c for c in df.columns if c != "default"]
features = st.sidebar.multiselect("Features to use", all_features, default=all_features)

if len(features) == 0:
    st.sidebar.error("Choose at least one feature.")

if st.sidebar.button("Train model"):
    X = df[features]
    y = df["default"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    if classifier_name == "Random Forest":
        clf = RandomForestClassifier(n_estimators=200, random_state=random_state, n_jobs=-1)
    else:
        clf = LogisticRegression(max_iter=1000, random_state=random_state)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    probs = clf.predict_proba(X_test)[:,1] if hasattr(clf, "predict_proba") else clf.decision_function(X_test)
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds, zero_division=0)
    f1 = f1_score(y_test, preds, zero_division=0)
    roc_auc = roc_auc_score(y_test, probs)

    st.subheader("Evaluation metrics")
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Accuracy", f"{acc:.3f}")
    col2.metric("Precision", f"{prec:.3f}")
    col3.metric("Recall", f"{rec:.3f}")
    col4.metric("F1-score", f"{f1:.3f}")
    col5.metric("ROC AUC", f"{roc_auc:.3f}")

    st.subheader("Confusion matrix")
    cm = confusion_matrix(y_test, preds)
    fig, ax = plt.subplots(figsize=(4,3))
    im = ax.imshow(cm, interpolation='nearest')
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for (i, j), val in np.ndenumerate(cm):
        ax.text(j, i, int(val), ha='center', va='center', color="white")
    st.pyplot(fig)

    st.subheader("ROC curve")
    fpr, tpr, thresholds = roc_curve(y_test, probs)
    fig2, ax2 = plt.subplots(figsize=(6,4))
    ax2.plot(fpr, tpr, label=f"ROC AUC = {roc_auc:.3f}")
    ax2.plot([0,1],[0,1], linestyle='--')
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate")
    ax2.legend()
    st.pyplot(fig2)

    if hasattr(clf, "feature_importances_"):
        st.subheader("Feature importances")
        importances = pd.Series(clf.feature_importances_, index=features).sort_values(ascending=False)
        st.bar_chart(importances)
    else:
        st.info("Feature importance not available for this classifier.")

    # Save model for download
    buf = io.BytesIO()
    joblib.dump(clf, "trained_model.joblib")
    with open("trained_model.joblib", "rb") as f:
        st.download_button("Download trained model (.joblib)", data=f, file_name="trained_model.joblib")