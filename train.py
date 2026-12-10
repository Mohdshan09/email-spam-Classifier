import json
import pickle
from pathlib import Path

import chardet
import numpy as np
import pandas as pd
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MaxAbsScaler

from spam_features import SpamSignalExtractor

SEED = 42
DATA_PATH = Path("data/raw/spam.csv")
MODEL_PATH = Path("model.pkl")
VECTORIZER_PATH = Path("vectorizer.pkl")
METADATA_PATH = Path("artifacts/model_metadata.json")


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    with open(path, "rb") as f:
        enc = chardet.detect(f.read())["encoding"] or "latin1"
    df = pd.read_csv(path, encoding=enc)
    drop_cols = [c for c in df.columns if c.startswith("Unnamed")]
    df = df.drop(columns=drop_cols).rename(columns={"v1": "target", "v2": "text"})
    df["target"] = (df["target"].astype(str).str.strip().str.lower() == "spam").astype(int)
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 0]
    df = df.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
    return df


def build_feature_union() -> FeatureUnion:
    return FeatureUnion([
        ("word_tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=12000,
            sublinear_tf=True,
            strip_accents="unicode",
        )),
        ("char_tfidf", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=3,
            max_features=20000,
            sublinear_tf=True,
        )),
        ("signals", Pipeline([
            ("extract", SpamSignalExtractor()),
            ("scale", MaxAbsScaler()),
        ])),
    ])


def build_classifier() -> VotingClassifier:
    return VotingClassifier(
        estimators=[
            ("lr", LogisticRegression(C=5.0, solver="liblinear", max_iter=1000, random_state=SEED)),
            ("cnb", ComplementNB(alpha=0.3)),
            ("mnb", MultinomialNB(alpha=0.2)),
        ],
        voting="soft",
        weights=[2, 1, 1],
    )


def main() -> None:
    df = load_dataset()
    texts = df["text"].tolist()
    labels = df["target"].to_numpy(dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=SEED, stratify=labels
    )

    pipeline = Pipeline([
        ("features", build_feature_union()),
        ("clf", build_classifier()),
    ])

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_f1 = cross_val_score(pipeline, X_train, y_train, cv=skf, scoring="f1")

    pipeline.fit(X_train, y_train)
    probs = pipeline.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()

    metrics = {
        "dataset_rows": int(len(df)),
        "spam_count": int(labels.sum()),
        "ham_count": int((1 - labels).sum()),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "cv_f1_mean": round(float(cv_f1.mean()), 4),
        "cv_f1_std": round(float(cv_f1.std()), 4),
        "test_accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "test_precision_spam": round(float(precision_score(y_test, preds)), 4),
        "test_recall_spam": round(float(recall_score(y_test, preds)), 4),
        "test_f1_spam": round(float(f1_score(y_test, preds)), 4),
        "test_fpr": round(float(fp / (fp + tn)), 4),
        "test_pr_auc": round(float(average_precision_score(y_test, probs)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "default_threshold": 0.50,
    }

    with open(VECTORIZER_PATH, "wb") as f:
        pickle.dump(pipeline.named_steps["features"], f)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipeline.named_steps["clf"], f)

    METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    METADATA_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("Training complete. Metrics:")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
