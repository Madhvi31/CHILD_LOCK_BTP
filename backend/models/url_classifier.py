"""
Lightweight phishing/malicious URL detector.

This module uses transparent lexical and domain features rather than a trained
model file. It is suitable for a BTP prototype and can later be replaced with
an XGBoost model trained on PhishTank/Kaggle malicious URL datasets.
"""

import math
import re
from urllib.parse import parse_qs, urlparse

from config import URL_PHISHING_THRESHOLD

SUSPICIOUS_KEYWORDS = {
    "account",
    "bank",
    "confirm",
    "free",
    "gift",
    "login",
    "otp",
    "password",
    "paypal",
    "prize",
    "secure",
    "signin",
    "update",
    "verify",
    "wallet",
    "win",
}

SHORTENER_DOMAINS = {
    "bit.ly",
    "cutt.ly",
    "goo.gl",
    "is.gd",
    "ow.ly",
    "rebrand.ly",
    "s.id",
    "t.co",
    "tinyurl.com",
}


def _entropy(value: str) -> float:
    if not value:
        return 0.0
    counts = {}
    for char in value:
        counts[char] = counts.get(char, 0) + 1
    total = len(value)
    return -sum((count / total) * math.log2(count / total) for count in counts.values())


class URLClassifier:
    def __init__(self, phishing_threshold: float = URL_PHISHING_THRESHOLD):
        self.phishing_threshold = phishing_threshold

    def initialize(self):
        """Kept for symmetry with ML model wrappers."""
        return None

    def classify(self, url: str) -> dict:
        parsed = urlparse(url if "://" in url else f"http://{url}")
        host = parsed.netloc.lower()
        path = parsed.path.lower()
        query = parsed.query.lower()
        full = f"{host}{path}{query}"

        score = 0.0
        reasons: list[str] = []

        if parsed.scheme != "https":
            score += 0.12
            reasons.append("non-HTTPS URL")

        if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}(:\d+)?", host):
            score += 0.22
            reasons.append("IP address used instead of domain")

        if "@" in url:
            score += 0.18
            reasons.append("'@' symbol in URL")

        if "-" in host:
            score += 0.08
            reasons.append("hyphenated domain")

        if host.count(".") >= 3:
            score += 0.10
            reasons.append("many subdomains")

        if len(url) > 100:
            score += 0.12
            reasons.append("very long URL")
        elif len(url) > 70:
            score += 0.06
            reasons.append("long URL")

        if host in SHORTENER_DOMAINS:
            score += 0.16
            reasons.append("URL shortener domain")

        keyword_hits = sorted(k for k in SUSPICIOUS_KEYWORDS if k in full)
        if keyword_hits:
            score += min(0.20, 0.04 * len(keyword_hits))
            reasons.append(f"suspicious keywords: {', '.join(keyword_hits[:4])}")

        if _entropy(host.replace(".", "")) > 3.7:
            score += 0.10
            reasons.append("high-entropy domain")

        query_params = parse_qs(parsed.query)
        if len(query_params) >= 5:
            score += 0.08
            reasons.append("many query parameters")

        if re.search(r"(xn--|%[0-9a-f]{2})", url.lower()):
            score += 0.10
            reasons.append("encoded or punycode characters")

        score = min(score, 1.0)
        action = "block" if score >= self.phishing_threshold else "allow"

        return {
            "is_safe": action == "allow",
            "phishing_score": round(score, 4),
            "action": action,
            "message": (
                f"Suspicious URL detected ({'; '.join(reasons)})"
                if reasons
                else "URL appears safe."
            ),
            "features": {
                "scheme": parsed.scheme,
                "host": host,
                "length": len(url),
                "subdomain_count": max(host.count(".") - 1, 0),
                "reasons": reasons,
            },
        }


url_classifier = URLClassifier()
