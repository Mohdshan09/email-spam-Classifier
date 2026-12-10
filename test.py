import json
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np
import streamlit as st

from spam_features import inspect_signals

MODEL_PATH = Path("model.pkl")
VECTORIZER_PATH = Path("vectorizer.pkl")
METADATA_PATH = Path("artifacts/model_metadata.json")

SPAM_SAMPLE = (
    "URGENT! You have won a £1,000 cash prize! "
    "Claim now at http://bit.ly/claim-prize-2026 or text WIN to 87121. Valid 12 hours only!"
)
HAM_SAMPLE = (
    "Hey, are we still meeting at 5pm for coffee? "
    "Let me know if you want me to bring the project notes."
)


st.set_page_config(
    page_title="Email & SMS Spam Classifier",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        return None, None, {}
    with open(MODEL_PATH, "rb") as model_file:
        model = pickle.load(model_file)
    with open(VECTORIZER_PATH, "rb") as vectorizer_file:
        vectorizer = pickle.load(vectorizer_file)
    metadata = {}
    if METADATA_PATH.exists():
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return model, vectorizer, metadata


def get_top_tokens(vectorizer, model, text_vector, top_k: int = 6):
    """Extract top contributing word/char tokens from the LR estimator if available."""
    try:
        lr = model.named_estimators_.get("lr")
        if lr is None:
            return []
        feature_names = vectorizer.get_feature_names_out()
        coefs = lr.coef_[0]
        row = text_vector.toarray()[0]
        contributions = row * coefs
        nonzero_idx = np.where(row > 0)[0]
        if len(nonzero_idx) == 0:
            return []
        sorted_idx = nonzero_idx[np.argsort(np.abs(contributions[nonzero_idx]))[::-1]]
        results = []
        for idx in sorted_idx[:top_k]:
            name = str(feature_names[idx])
            if name.startswith("signals__"):
                continue
            clean_name = name.split("__", 1)[-1]
            score = float(contributions[idx])
            results.append((clean_name, score))
        return results
    except Exception:
        return []


def classify_message(text: str, vectorizer, model, threshold: float):
    vec = vectorizer.transform([text])
    if hasattr(model, "predict_proba"):
        spam_prob = float(model.predict_proba(vec)[0][1])
    else:
        pred = int(model.predict(vec)[0])
        spam_prob = 1.0 if pred == 1 else 0.0
    is_spam = spam_prob >= threshold
    tokens = get_top_tokens(vectorizer, model, vec)
    signals = inspect_signals(text)
    return {
        "is_spam": is_spam,
        "label": "Spam" if is_spam else "Not Spam",
        "spam_prob": spam_prob,
        "confidence": spam_prob if is_spam else (1.0 - spam_prob),
        "signals": signals,
        "tokens": tokens,
    }


def init_state():
    defaults = {
        "message_input": "",
        "history": [],
        "last_logged_key": None,
        "last_uploaded_id": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def set_sample(text: str):
    st.session_state["message_input"] = text


def clear_message():
    st.session_state["message_input"] = ""


def main():
    init_state()
    model, vectorizer, metadata = load_artifacts()

    st.title("🛡️ Email & SMS Spam Classifier")
    st.caption(
        "Live spam detection using a TF-IDF (word + character n-grams) & structural-signal ensemble. "
        "Type, paste, or drop a message file to update the status immediately."
    )

    if model is None or vectorizer is None:
        st.error("Model artifacts (`model.pkl` / `vectorizer.pkl`) were not found. Run `python train.py` first.")
        return

    # Sidebar: threshold control, model stats, session summary
    with st.sidebar:
        st.header("⚙️ Controls & Model Info")
        default_thresh = float(metadata.get("default_threshold", 0.50))
        threshold = st.slider(
            "Spam Decision Threshold",
            min_value=0.10,
            max_value=0.90,
            value=default_thresh,
            step=0.05,
            help="Messages with spam probability >= threshold are flagged as Spam.",
        )

        if metadata:
            st.divider()
            st.subheader("📊 Validation Metrics")
            m1, m2 = st.columns(2)
            m1.metric("Test F1", f"{metadata.get('test_f1_spam', 0):.3f}")
            m2.metric("Test Accuracy", f"{metadata.get('test_accuracy', 0):.3f}")
            m3, m4 = st.columns(2)
            m3.metric("Precision", f"{metadata.get('test_precision_spam', 0):.3f}")
            m4.metric("Recall", f"{metadata.get('test_recall_spam', 0):.3f}")
            st.caption(
                f"5-fold CV F1: {metadata.get('cv_f1_mean', 0):.3f} ± {metadata.get('cv_f1_std', 0):.3f} · "
                f"PR-AUC: {metadata.get('test_pr_auc', 0):.3f}"
            )

        st.divider()
        st.subheader("🧾 Session Summary")
        total = len(st.session_state["history"])
        spam_total = sum(1 for item in st.session_state["history"] if item["label"] == "Spam")
        s1, s2 = st.columns(2)
        s1.metric("Checked", total)
        s2.metric("Spam Flagged", spam_total)
        if total > 0 and st.button("Clear History", use_container_width=True):
            st.session_state["history"] = []
            st.session_state["last_logged_key"] = None
            st.rerun()

    # Main 2-column layout
    col_input, col_status = st.columns([1.2, 1.0], gap="large")

    with col_input:
        st.subheader("✉️ Message Input")

        uploaded_file = st.file_uploader(
            "Drop a message file (.txt or .eml) to classify",
            type=["txt", "eml"],
            help="Dropping a new file automatically loads its content and updates the classification status.",
        )
        if uploaded_file is not None:
            file_id = f"{uploaded_file.name}:{uploaded_file.size}"
            if file_id != st.session_state["last_uploaded_id"]:
                raw_bytes = uploaded_file.getvalue()
                decoded = raw_bytes.decode("utf-8", errors="replace")
                st.session_state["message_input"] = decoded
                st.session_state["last_uploaded_id"] = file_id

        st.text_area(
            "Enter or paste your message:",
            key="message_input",
            height=210,
            placeholder="Paste an email or SMS message here — status updates automatically...",
        )

        b1, b2, b3, b4 = st.columns(4)
        b1.button("Classify", type="primary", use_container_width=True)
        b2.button("Spam Sample", on_click=set_sample, args=(SPAM_SAMPLE,), use_container_width=True)
        b3.button("Ham Sample", on_click=set_sample, args=(HAM_SAMPLE,), use_container_width=True)
        b4.button("Clear", on_click=clear_message, use_container_width=True)

        current_text = st.session_state["message_input"]
        st.caption(f"Characters: {len(current_text)} · Words: {len(current_text.split())}")

    with col_status:
        st.subheader("📡 Live Classification Status")
        cleaned = current_text.strip()

        if not cleaned:
            st.info("Status: **Waiting for message** — enter text or drop a `.txt`/`.eml` file on the left.")
        else:
            result = classify_message(cleaned, vectorizer, model, threshold)

            # Log new or threshold-updated classification to session history
            log_key = (cleaned, round(threshold, 2))
            if st.session_state["last_logged_key"] != log_key:
                st.session_state["last_logged_key"] = log_key
                st.session_state["history"].insert(
                    0,
                    {
                        "time": datetime.now().strftime("%H:%M:%S"),
                        "label": result["label"],
                        "spam_prob": f"{result['spam_prob']:.1%}",
                        "preview": cleaned[:70] + ("..." if len(cleaned) > 70 else ""),
                    },
                )
                st.session_state["history"] = st.session_state["history"][:25]

            if result["is_spam"]:
                st.error(f"### 🚨 Status: SPAM DETECTED\nSpam probability: **{result['spam_prob']:.1%}** (threshold: {threshold:.0%})")
            else:
                st.success(f"### ✅ Status: NOT SPAM (HAM)\nSpam probability: **{result['spam_prob']:.1%}** (threshold: {threshold:.0%})")

            st.progress(min(max(result["spam_prob"], 0.0), 1.0), text=f"Spam Risk Score: {result['spam_prob']:.1%}")

            # Structural signals
            sig = result["signals"]
            st.markdown("**Detected Signals**")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("URLs", sig["urls"])
            c2.metric("Promo Words", sig["promo_keywords"])
            c3.metric("Digits", sig["digits"])
            c4.metric("Uppercase", f"{sig['uppercase_pct']}%")

            # Top contributing n-gram tokens
            if result["tokens"]:
                st.markdown("**Top Influential Patterns**")
                pills = []
                for tok, score in result["tokens"]:
                    direction = "↑ spam" if score > 0 else "↓ ham"
                    pills.append(f"`{tok}` ({direction})")
                st.markdown(" · ".join(pills))

    if st.session_state["history"]:
        st.divider()
        st.subheader("🕒 Recent Classifications")
        st.dataframe(st.session_state["history"], use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
