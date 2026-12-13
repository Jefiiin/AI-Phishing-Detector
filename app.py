import joblib, pandas as pd, streamlit as st
from features import FEATURES, extract

model = st.cache_resource(joblib.load)("model.joblib")
st.title("AI Phishing Detector")
url = st.text_input("Paste a URL to check")
if url:
    f = extract(url)
    p = model.predict_proba(pd.DataFrame([f])[FEATURES])[0, 1]
    st.metric("Phishing score", f"{p:.0%}")
    if p >= 0.7: st.error("Likely phishing. Do not open it or enter any details.")
    elif p >= 0.4: st.warning("Suspicious. Verify the sender and domain first.")
    else: st.success("No strong phishing signs in the URL text. This is not a guarantee.")
    st.json({k: f[k] for k in ["length_url", "domain_length", "qty_dot_domain", "qty_slash_url", "domain_in_ip"]})
