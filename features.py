"""Turn a URL into the lexical features used for training."""
from urllib.parse import urlsplit
import re

CHARS = {"dot": ".", "hyphen": "-", "underline": "_", "slash": "/", "questionmark": "?",
         "equal": "=", "at": "@", "and": "&", "percent": "%"}
PARTS = ["url", "domain", "directory", "file", "params"]
FEATURES = [f"qty_{c}_{p}" for p in PARTS for c in CHARS] + [
    "length_url", "domain_length", "directory_length", "file_length", "params_length",
    "qty_vowels_domain", "domain_in_ip", "email_in_url"]


def extract(url: str) -> dict:
    url = re.sub(r"^[a-zA-Z]+://", "", url.strip()).rstrip("/")
    s = urlsplit("//" + url)
    domain, path, query = s.netloc, s.path, s.query
    directory, _, file = path.rpartition("/")
    directory = directory + "/" if path else ""
    parts = {"url": url, "domain": domain, "directory": directory if path else None,
             "file": file if path else None, "params": query if query else None}
    f = {}
    for p, text in parts.items():
        for name, ch in CHARS.items():
            f[f"qty_{name}_{p}"] = -1 if text is None else text.count(ch)
    f["length_url"] = len(url)
    f["domain_length"] = len(domain)
    for p in ["directory", "file", "params"]:
        f[f"{p}_length"] = -1 if parts[p] is None else len(parts[p])
    f["qty_vowels_domain"] = sum(c in "aeiou" for c in domain.lower())
    f["domain_in_ip"] = int(bool(re.fullmatch(r"(\d{1,3}\.){3}\d{1,3}(:\d+)?", domain)))
    f["email_in_url"] = int(bool(re.search(r"[\w.+-]+@[\w-]+\.\w+", url)))
    return f
