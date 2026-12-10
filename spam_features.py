import re
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin


class SpamSignalExtractor(BaseEstimator, TransformerMixin):
    """Extract structural and lexical spam signals from raw message text."""

    URL_RE = re.compile(
        r"(https?://|www\.|\b[\w\-]+\.(com|net|org|co\.uk|info|biz|io|ly|xyz|top)\b)",
        re.I,
    )
    PHONE_RE = re.compile(r"(\+?\d[\d\-\s]{6,}\d|\b\d{5,}\b)")
    CURRENCY_RE = re.compile(
        r"([$£€¥]|\b(usd|gbp|eur|rs|inr|cash|prize|free|win|won|claim|urgent|winner|offer|bonus|click)\b)",
        re.I,
    )

    FEATURE_NAMES = [
        "length_scaled",
        "digit_ratio",
        "digit_count_scaled",
        "uppercase_ratio",
        "exclamation_scaled",
        "url_hits_scaled",
        "phone_hits_scaled",
        "spam_keyword_hits_scaled",
    ]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for text in X:
            s = str(text)
            n = max(len(s), 1)
            digits = sum(c.isdigit() for c in s)
            uppers = sum(c.isupper() for c in s)
            exclaims = s.count("!")
            urls = len(self.URL_RE.findall(s))
            phones = len(self.PHONE_RE.findall(s))
            currencies = len(self.CURRENCY_RE.findall(s))
            rows.append([
                min(len(s) / 500.0, 2.0),
                digits / n,
                min(digits / 15.0, 2.0),
                uppers / n,
                min(exclaims / 5.0, 2.0),
                min(urls, 3) / 3.0,
                min(phones, 3) / 3.0,
                min(currencies, 5) / 5.0,
            ])
        return csr_matrix(np.array(rows, dtype=np.float64))

    def get_feature_names_out(self, input_features=None):
        return np.array(self.FEATURE_NAMES)


def inspect_signals(text: str) -> dict[str, int | float]:
    """Return human-readable signal counts for UI explanation."""
    s = str(text)
    n = max(len(s), 1)
    return {
        "chars": len(s),
        "words": len(s.split()),
        "digits": sum(c.isdigit() for c in s),
        "uppercase_pct": round(100.0 * sum(c.isupper() for c in s) / n, 1),
        "exclamations": s.count("!"),
        "urls": len(SpamSignalExtractor.URL_RE.findall(s)),
        "phones": len(SpamSignalExtractor.PHONE_RE.findall(s)),
        "promo_keywords": len(SpamSignalExtractor.CURRENCY_RE.findall(s)),
    }
