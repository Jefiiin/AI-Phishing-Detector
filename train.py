"""Download the three public datasets, pool them and train the URL model.  Run:  python train.py"""
import os, re, random, urllib.request
import numpy as np, pandas as pd, joblib, json
from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from urlmodel import HV, clean, _tfidf
from verdict import reg, host_of

SRC = {"B.csv": "https://raw.githubusercontent.com/faizann24/Using-machine-learning-to-detect-malicious-URLs/master/data/data.csv",
       "pdb.txt": "https://raw.githubusercontent.com/mitchellkrogza/Phishing.Database/master/phishing-links-ACTIVE.txt",
       # third-party GitHub mirror of the PhiUSIIL dataset (UCI id 967, CC BY 4.0)
       "phi.csv": "https://raw.githubusercontent.com/nikhi20-900/phishing-url-detection/HEAD/data/PhiUSIIL_Phishing_URL_Dataset.csv"}
for f, u in SRC.items():
    if not os.path.exists(f): print("downloading", f); urllib.request.urlretrieve(u, f)

B = pd.read_csv("B.csv", on_bad_lines="skip").dropna()
B = pd.DataFrame({"url": B.url.astype(str), "y": (B.label == "bad").astype(int), "src": np.where(B.label == "bad", "B_bad", "B_good")})
P = pd.read_csv("phi.csv", usecols=["URL", "label"])
P = pd.DataFrame({"url": P.URL, "y": 1 - P.label, "src": np.where(P.label == 1, "Phi_legit", "Phi_phish")})
lines = open("pdb.txt", errors="ignore").read().splitlines(); random.seed(11)
C = pd.DataFrame({"url": random.sample(lines, 140000), "y": 1, "src": "C_phish"})
D = pd.concat([B, P, C], ignore_index=True); D["c"] = D.url.map(clean); D = D[D.c.str.len() > 3].drop_duplicates("c")
D["rd"] = D.c.map(lambda c: reg(host_of(c))); D["has_path"] = D.c.str.contains(r"[/?#]")

# split by registered domain so no website appears in both train and test
a, te = next(GroupShuffleSplit(1, test_size=.2, random_state=42).split(D, groups=D.rd))
tr, va = next(GroupShuffleSplit(1, test_size=.125, random_state=1).split(D.iloc[a], groups=D.rd.iloc[a])); tr, va = a[tr], a[va]
Tr, Va, Te = D.iloc[tr], D.iloc[va], D.iloc[te]
deep = Tr[Tr.has_path]; sel = deep[np.random.RandomState(0).rand(len(deep)) < .5]      # domain-only copies remove the "has a path" shortcut
Trn = pd.concat([Tr, sel.assign(c=sel.c.map(lambda s: re.split(r"[/?#]", s, 1)[0]))])
Xtr = HV.transform(Trn.c); idf = TfidfTransformer(sublinear_tf=True).fit(Xtr).idf_.astype(np.float32)
Xtr, Xva, Xte = _tfidf(Xtr, idf), _tfidf(HV.transform(Va.c), idf), _tfidf(HV.transform(Te.c), idf)
sg = SGDClassifier(loss="log_loss", alpha=2e-7, class_weight="balanced", max_iter=15, tol=None, random_state=42).fit(Xtr, Trn.y)
coef, b = sg.coef_.ravel().astype(np.float32), float(sg.intercept_[0]); sig = lambda z: 1 / (1 + np.exp(-z))
sva, ste = sig(Xva @ coef + b), sig(Xte @ coef + b)
tw, th = float(np.quantile(sva[Va.y == 0], .95)), float(np.quantile(sva[Va.y == 0], .99))   # 5% and 1% false-alarm levels
joblib.dump(dict(coef=coef, b=b, idf=idf, t_warn=tw, t_high=th), "model.joblib", compress=3)
print("test AUC %.4f  PR-AUC %.4f" % (roc_auc_score(Te.y, ste), average_precision_score(Te.y, ste)))
