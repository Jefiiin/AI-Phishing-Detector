import json, joblib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, roc_curve)
from features import FEATURES, extract

raw = pd.read_csv("dataset_full.csv")
R = {"raw_rows": len(raw), "raw_cols": raw.shape[1], "missing": int(raw.isna().sum().sum()),
     "full_dups": int(raw.duplicated().sum())}
df = raw[FEATURES + ["phishing"]].drop_duplicates()
R["rows"] = len(df); R["n_feat"] = len(FEATURES)
R["classes"] = df.phishing.value_counts().to_dict()
R["no_path"] = df.groupby("phishing").directory_length.apply(lambda s: float((s == -1).mean())).to_dict()

key = ["length_url", "domain_length", "qty_dot_url", "qty_hyphen_url", "qty_slash_url", "directory_length"]
R["desc"], R["tests"] = {}, {}
for c in key:
    a, b = df[df.phishing == 0][c], df[df.phishing == 1][c]
    if c == "directory_length":
        a, b = a[a >= 0], b[b >= 0]
    u, p = stats.mannwhitneyu(a, b)
    R["desc"][c] = [float(a.mean()), float(a.median()), float(b.mean()), float(b.median())]
    R["tests"][c] = [float(u), float(p), float(abs(1 - 2 * u / (len(a) * len(b))))]
    q1, q3 = df[c].quantile([.25, .75]); i = q3 - q1
    R.setdefault("outliers", {})[c] = float(((df[c] < q1 - 1.5 * i) | (df[c] > q3 + 1.5 * i)).mean())
ct = pd.crosstab(df.directory_length >= 0, df.phishing)
chi = stats.chi2_contingency(ct)
R["chi"] = [float(chi.statistic), float(np.sqrt(chi.statistic / len(df)))]

plt.rcParams.update({"font.size": 11})
def save(n): plt.tight_layout(); plt.savefig(n, dpi=170); plt.close()
plt.figure(figsize=(6, 3.4))
v = [R["classes"][0], R["classes"][1]]
plt.bar(["Legitimate", "Phishing"], v, color=["#2a7ab9", "#d9534f"])
for i, x in enumerate(v): plt.text(i, x, f"{x:,}", ha="center", va="bottom")
plt.ylabel("URLs"); plt.ylim(0, max(v) * 1.12); save("f_class.png")
plt.figure(figsize=(6, 3.4))
for l, n, c in [(0, "Legitimate", "#2a7ab9"), (1, "Phishing", "#d9534f")]:
    plt.hist(df[df.phishing == l].length_url.clip(upper=200), bins=50, alpha=.6, label=n, color=c, density=True)
plt.xlabel("URL length (clipped at 200)"); plt.ylabel("Density"); plt.legend(); save("f_len.png")
cc = df[key + ["phishing"]].corr(method="spearman")
plt.figure(figsize=(6.4, 5)); plt.imshow(cc, cmap="coolwarm", vmin=-1, vmax=1)
plt.xticks(range(len(cc)), cc.columns, rotation=45, ha="right"); plt.yticks(range(len(cc)), cc.columns)
for i in range(len(cc)):
    for j in range(len(cc)): plt.text(j, i, f"{cc.iat[i,j]:.2f}", ha="center", va="center", fontsize=8)
plt.colorbar(); save("f_corr.png")

X, y = df[FEATURES], df.phishing
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)
R["train"], R["test"] = len(Xtr), len(Xte)
models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")),
    "Decision Tree": DecisionTreeClassifier(max_depth=15, min_samples_leaf=5, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, min_samples_leaf=3, max_depth=22, class_weight="balanced",
                                            random_state=42, n_jobs=-1)}
cv = StratifiedKFold(5, shuffle=True, random_state=42)
R["res"] = {}
plt.figure(figsize=(6, 4))
for n, m in models.items():
    s = cross_val_score(m, Xtr, ytr, cv=cv, scoring="f1")
    m.fit(Xtr, ytr); pr = m.predict(Xte); pb = m.predict_proba(Xte)[:, 1]
    R["res"][n] = [accuracy_score(yte, pr), precision_score(yte, pr), recall_score(yte, pr),
                   f1_score(yte, pr), roc_auc_score(yte, pb), float(s.mean()), float(s.std()),
                   recall_score(yte, pr, pos_label=0)]
    a, b, _ = roc_curve(yte, pb); plt.plot(a, b, label=f"{n} (AUC {R['res'][n][4]:.3f})")
plt.plot([0, 1], [0, 1], "k--", lw=1); plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
plt.legend(fontsize=9); save("f_roc.png")
rf = models["Random Forest"]
cm = confusion_matrix(yte, rf.predict(Xte)); R["cm"] = cm.tolist()
plt.figure(figsize=(4.4, 3.8)); plt.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2): plt.text(j, i, f"{cm[i,j]:,}", ha="center", va="center", color="white" if cm[i,j] > cm.max()/2 else "black")
plt.xticks([0, 1], ["Legitimate", "Phishing"]); plt.yticks([0, 1], ["Legitimate", "Phishing"])
plt.xlabel("Predicted"); plt.ylabel("Actual"); save("f_cm.png")
imp = pd.Series(rf.feature_importances_, FEATURES).nlargest(10)
R["imp"] = imp.to_dict()
plt.figure(figsize=(6, 3.8)); imp[::-1].plot.barh(color="#2a7ab9"); plt.xlabel("Importance"); save("f_imp.png")

urls = ["https://www.google.com", "https://www.ritchennai.org", "https://en.wikipedia.org/wiki/Phishing",
        "https://github.com/scikit-learn/scikit-learn",
        "http://192.168.10.5/secure/login.php?user=abc@example.com",
        "http://paypal.com.account-verify.example.net/signin/update.php?id=8812"]
pp = rf.predict_proba(pd.DataFrame([extract(u) for u in urls])[FEATURES])[:, 1]
R["samples"] = list(zip(urls, pp.tolist()))
joblib.dump(rf, "model.joblib", compress=3)
json.dump(R, open("results.json", "w"), indent=1)
print(json.dumps(R, indent=1))
