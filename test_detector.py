import pytest
from verdict import Detector, reg, brand_hits
d = Detector()

def test_registered_domain():
    assert reg("accounts.google.com") == "google.com" and reg("www.bbc.co.uk") == "bbc.co.uk"

def test_brand_on_wrong_domain_is_high():
    assert d.check("http://paypal.com.account-verify.example.net/signin")["level"] == "High"
    assert brand_hits("faceb00k-login.example.ml") == ["facebook"]

def test_ip_and_at_tricks_are_high():
    assert d.check("http://192.168.10.5/secure/login.php")["level"] == "High"
    assert d.check("http://mybank.com@evil.example.ru/login")["level"] == "High"

def test_popular_site_is_low_even_on_login_page():
    assert d.check("https://www.paypal.com/signin")["level"] == "Low"

def test_user_content_hosts_are_not_blindly_trusted():
    assert not d.trusted("https://drive.google.com/file/d/abc/view")

def test_explanation_adds_up():
    import numpy as np
    from urlmodel import HV, _tfidf
    s, cs = d.m.explain("https://github.com/scikit-learn/scikit-learn")
    z = float((_tfidf(HV.transform([s]), d.m.idf) @ d.m.coef)[0])
    assert abs(cs.sum() - z) < 1e-3
