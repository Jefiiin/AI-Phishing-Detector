"""Hybrid verdict: ML score + popular-domain list + brand-impersonation rules."""
import json, re, os
from urlmodel import load, clean
SLD = {"co", "com", "org", "net", "gov", "edu", "ac", "or", "ne", "go"}
def reg(h):
    l = h.split(".")
    return ".".join(l[-3:]) if len(l) >= 3 and l[-2] in SLD and len(l[-1]) == 2 else ".".join(l[-2:])
def host_of(c): return re.split(r"[/?#]", c, 1)[0].split("@")[-1].split(":")[0]

# sites where anyone can publish pages: never trusted just because the domain is popular
UGC = {"blogspot.com", "wordpress.com", "weebly.com", "wixsite.com", "github.io", "googleusercontent.com", "sites.google.com", "docs.google.com",
       "drive.google.com", "forms.gle", "firebaseapp.com", "web.app", "herokuapp.com", "netlify.app", "vercel.app", "pages.dev", "workers.dev",
       "000webhostapp.com", "repl.co", "t.me", "wa.me", "bit.ly", "tinyurl.com", "medium.com", "files.wordpress.com", "bp.blogspot.com", "youtu.be", "goo.gl"}
_here = os.path.dirname(os.path.abspath(__file__))
TOP = {reg(re.sub(r"^www\.", "", d["rootDomain"])) for d in json.load(open(os.path.join(_here, "top_sites.json")))} - UGC
EXTRA = {"hdfcbank.com", "icicibank.com", "sbi.co.in", "irctc.co.in", "paytm.com", "phonepe.com", "flipkart.com", "axisbank.com", "onlinesbi.sbi",
         "incometax.gov.in", "microsoftonline.com", "office.com", "office365.com", "outlook.com", "gmail.com", "icloud.com", "amazon.in", "google.co.in",
         "live.com", "paypal.com", "netflix.com", "dropbox.com", "ebay.com", "spotify.com", "discord.com", "steampowered.com", "steamcommunity.com", "telegram.org"}
HOSTING = {"amazonaws.com", "googleapis.com", "secureserver.net", "mystrikingly.com", "t.co", "azurewebsites.net", "cloudfront.net", "ipfs.io"}
TOP = (TOP | EXTRA) - HOSTING
# brands that attackers imitate most often (curated; matched as whole words, or as substrings when 6+ letters)
BRANDS = ["google", "gmail", "microsoft", "office365", "outlook", "apple", "icloud", "amazon", "paypal", "netflix", "facebook", "instagram", "whatsapp",
          "linkedin", "twitter", "dropbox", "adobe", "docusign", "ebay", "walmart", "chase", "wellsfargo", "bankofamerica", "citibank", "hdfcbank",
          "icicibank", "axisbank", "sbi", "irctc", "paytm", "phonepe", "flipkart", "dhl", "fedex", "usps", "steam", "discord", "spotify", "telegram",
          "yahoo", "coinbase", "binance", "metamask", "aadhaar", "incometax"]
_leet = str.maketrans("013458", "oleass")
def brand_hits(host):
    h = host.translate(_leet); toks = set(re.split(r"[^a-z0-9]+", h))
    return [b for b in BRANDS if b in toks or (len(b) >= 6 and b in h)]

class Detector:
    def __init__(self, path=None):
        self.m = load(path or os.path.join(_here, "model.joblib"))
    def flags(self, url):
        c = clean(url); h = host_of(c); r = reg(h); lab = h.split(".")[:-1]
        out = []
        if re.fullmatch(r"(\d{1,3}\.){3}\d{1,3}", h): out.append("Address is a bare IP number instead of a name")
        if "@" in re.split(r"[/?#]", c, 1)[0]: out.append("Contains @ before the host (hides the real destination)")
        if "xn--" in h: out.append("Punycode domain (can imitate look-alike letters)")
        if len(h.split(".")) >= 5: out.append("Unusually many subdomains")
        brand = brand_hits(h) if r not in TOP else []
        if brand: out.append(f"Uses the brand name '{brand[0]}' but the real domain is {r}")
        return out, r
    def trusted(self, url):
        c = clean(url); h = host_of(c); r = reg(h)
        return r in TOP and not any(h == u or h.endswith("." + u) for u in UGC)
    def check(self, url, s=None):
        s = float(self.m.score([url])[0]) if s is None else float(s); f, r = self.flags(url)
        if self.trusted(url) and not f:
            return dict(score=s, level="Low", reason=f"{r} is on the popular-sites list", flags=f, domain=r, ml_score=s)
        lvl = self.m.level(s)
        hard = [x for x in f if x.startswith(("Uses the brand", "Address is a bare", "Contains @"))]
        if hard: lvl = "High"
        elif f and lvl == "Low": lvl = "Medium"
        return dict(score=s, level=lvl, reason="; ".join(f) if f else "URL text pattern", flags=f, domain=r, ml_score=s)
