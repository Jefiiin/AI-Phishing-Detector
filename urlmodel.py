"""Character n-gram URL model: features, scoring and explanation (no scikit-learn needed at prediction time except HashingVectorizer)."""
import re, numpy as np, joblib
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.utils import murmurhash3_32

NF = 2 ** 20
HV = HashingVectorizer(analyzer="char", ngram_range=(3, 5), n_features=NF,
                       alternate_sign=False, lowercase=False, norm=None)

def clean(u):
    """Drop scheme, leading www., trailing slash and HTML escapes so the model cannot lean on those shortcuts."""
    u = re.sub(r"^[a-zA-Z]+://", "", u.strip().replace("&amp;", "&")).rstrip("/").lower()
    return re.sub(r"^www\d*\.", "", u)

def grams(s):
    return [(i, s[i:i + n]) for n in (3, 4, 5) for i in range(len(s) - n + 1)]

def _tfidf(X, idf):
    X = X.tocsr().astype(np.float32); X.data = np.log(X.data) + 1.0
    X = X.multiply(idf).tocsr()
    nrm = np.sqrt(X.multiply(X).sum(axis=1)).A1; nrm[nrm == 0] = 1
    return X.multiply(1 / nrm[:, None]).tocsr()

class UrlModel:
    def __init__(self, coef, intercept, idf, t_warn, t_high):
        self.coef, self.b, self.idf, self.t_warn, self.t_high = coef, float(intercept), idf, t_warn, t_high

    def score(self, urls):
        X = _tfidf(HV.transform([clean(u) for u in urls]), self.idf)
        return 1 / (1 + np.exp(-(X @ self.coef + self.b)))

    def level(self, s):
        return "High" if s >= self.t_high else "Medium" if s >= self.t_warn else "Low"

    def explain(self, url):
        """Share each n-gram's contribution equally among the characters it covers."""
        s = clean(url)
        X = _tfidf(HV.transform([s]), self.idf)
        contrib = dict(zip(X.indices, X.data * self.coef[X.indices]))
        tf = {}
        for i, g in grams(s): tf[g] = tf.get(g, 0) + 1
        cs = np.zeros(len(s))
        per = {}
        for g in tf: per.setdefault(abs(murmurhash3_32(g, seed=0)) % NF, []).append(g)
        for idx, gl in per.items():
            tot = sum(tf[g] for g in gl)
            for g in gl:
                share = contrib.get(idx, 0.0) * tf[g] / tot / tf[g]   # per occurrence
                for i, gg in grams(s):
                    if gg == g: cs[i:i + len(g)] += share / len(g)
        return s, cs

def load(path="model.joblib"):
    d = joblib.load(path)
    return UrlModel(d["coef"], d["b"], d["idf"], d["t_warn"], d["t_high"])
