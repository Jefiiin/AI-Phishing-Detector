import html
import numpy as np
import streamlit as st
from verdict import Detector

st.set_page_config(page_title="AI Phishing Detector", page_icon="🛡️")

@st.cache_resource
def get_detector():
    return Detector()

COLORS = {"Low": "#1e8e3e", "Medium": "#e37400", "High": "#d93025"}
ADVICE = {"Low": "No strong warning signs in the link text. This is not a guarantee: only open links you expected.",
          "Medium": "Suspicious. Check the sender and the domain before you click.",
          "High": "Likely phishing. Do not open it or enter any details."}

def highlight(det, url):
    s, cs = det.m.explain(url)
    top = max(np.abs(cs).max(), 1e-9)
    out = []
    for ch, v in zip(s, cs):
        a = min(abs(v) / top, 1) * 0.75
        col = f"rgba(217,48,37,{a:.2f})" if v > 0 else f"rgba(30,142,62,{a:.2f})"
        out.append(f"<span style='background:{col}'>{html.escape(ch)}</span>")
    return "<div style='font-family:monospace;word-break:break-all;line-height:1.8'>" + "".join(out) + "</div>"

st.title("🛡️ AI Phishing Detector")
st.caption("Checks the text of a link (no page is opened). Student project: a screening aid, not a security product.")
url = st.text_input("Paste a URL to check", placeholder="https://example.com/login")
if url.strip():
    det = get_detector()
    r = det.check(url.strip())
    st.markdown(f"<h2 style='color:{COLORS[r['level']]};margin-bottom:0'>{r['level']} risk</h2>", unsafe_allow_html=True)
    st.write(ADVICE[r["level"]])
    trusted = r["reason"].endswith("popular-sites list")
    c1, c2 = st.columns(2)
    c1.metric("Model score" if not trusted else "Model score (not used)", f"{r['ml_score']:.0%}")
    c2.metric("Registered domain", r["domain"])
    st.subheader("Why?")
    if r["reason"].endswith("popular-sites list"):
        st.write("✔ " + r["reason"] + " (the model score is ignored for these).")
    for f in r["flags"]:
        st.write("⚠️ " + f)
    if not trusted:
        st.write("Which parts of the link pushed the score (red = towards phishing, green = towards safe):")
        st.markdown(highlight(det, url.strip()), unsafe_allow_html=True)
    with st.expander("How this works"):
        st.write("A logistic-regression model reads the link as character patterns (3 to 5 letters long). It was trained on about 770,000 links from three public datasets. "
                 "Extra rules handle popular websites, brand names used on the wrong domain, IP-number links and @ tricks.")
