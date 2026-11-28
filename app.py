1
2
3
4
5
6
7
8
9
10
11
12
13
14
15
16
17
18
19
20
21
22
23
24
25
26
27
28
29
30
31
32
33
34
35
36
37
38
39
40
41
42
43
44
45
46
47
48
49
50
51
52
53
54
55
56
57
58
59
60
61
62
63
64
65
66
67
68
69
70
71
72
73
74
75
76
77
78
79
80
81
82
83
84
85
86
87
88
89
90
91
92
93
94
95
96
import os
import warnings
from datetime import date

import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
import yfinance as yf
from sklearn.compose import TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:  # Holt-Winters (ETS) time-series model
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
except ImportError:
    ExponentialSmoothing = None

try:  # SARIMA model
    from statsmodels.tsa.statespace.sarimax import SARIMAX
except ImportError:
    SARIMAX = None

st.set_page_config(page_title="MRK Equity Research", page_icon="📊", layout="wide")

# ----------------------------- Configuration -----------------------------
SEC_CONTACT_EMAIL = os.getenv("SEC_CONTACT_EMAIL", "replace-with-your-email@example.com")
SEC_HEADERS = {
    "User-Agent": f"MRK Equity Research Student contact: {SEC_CONTACT_EMAIL}"
}
SEC_CIK = "0000310158"
FRED_DEFAULT_SERIES = {
    "10-Year Treasury": "DGS10",
    "Effective Fed Funds Rate": "FEDFUNDS",
    "CPI": "CPIAUCSL",
}
PEERS = ["PFE", "ABBV", "BMY"]
PEER_NAMES = {"MRK": "Merck & Co.", "PFE": "Pfizer", "ABBV": "AbbVie", "BMY": "Bristol-Myers Squibb"}
TICKER = "MRK"
PRICE_YEARS = 10  # price-history window; all price labels below use this value
TRAIN_WINDOW = 32  # quarters (~8 years) used to fit each model; older data reflects a different Merck

st.title("Merck & Co. (MRK) | Equity Research & Valuation")
st.caption("Educational research tool. Not investment advice. Market and filing data may be delayed or revised. Yahoo market snapshots are current, not historical as of the selected valuation date.")

with st.sidebar:
    st.header("Data & assumptions")
    st.markdown("**Data sources**")
    st.write("Yahoo Finance · SEC EDGAR · FRED")
    if "replace-with-your-email" in SEC_CONTACT_EMAIL:
        st.warning("SEC requires a valid contact email in its User-Agent. Set SEC_CONTACT_EMAIL before running, or SEC requests may be rejected.")
    if st.button("Clear cached data / retry"):
        st.cache_data.clear()
        st.rerun()
    fred_key = st.text_input("FRED API key (optional)", type="password",
                             help="Get a key from fred.stlouisfed.org. Without it, enter the risk-free rate manually.")
    st.markdown("---")
    as_of = st.date_input("Forecast anchor date", value=date.today())
    st.markdown("---")
    st.subheader("DCF assumptions")
    forecast_years = st.slider("Forecast horizon (years)", 5, 10, 5)
    risk_free_manual = st.number_input("Risk-free rate (%)", min_value=0.0, max_value=15.0, value=4.2, step=0.1)
    equity_risk_premium = st.number_input("Equity risk premium (%)", min_value=0.0, max_value=15.0, value=5.0, step=0.1)
    cost_of_debt = st.number_input("Pre-tax cost of debt (%)", min_value=0.0, max_value=20.0, value=4.5, step=0.1)
    tax_rate = st.slider("Marginal tax rate (%)", 0, 40, 15)
    terminal_growth = st.number_input("Terminal growth rate (%)", min_value=0.0, max_value=6.0, value=2.5, step=0.1)
    st.markdown("---")
    st.subheader("Patent-cliff assumptions")
    keytruda_revenue = st.number_input(
        "Latest annual Keytruda revenue ($bn)", min_value=0.0, value=29.5, step=0.5,
        help="Replace this illustrative starting value with the latest reported figure from Merck's annual report.")
    non_keytruda_growth = st.number_input("Non-Keytruda annual revenue growth (%)", min_value=-10.0, max_value=20.0, value=5.0, step=0.5)
    pre_cliff_growth = st.number_input("Keytruda growth before erosion (%)", min_value=-20.0, max_value=30.0, value=5.0, step=0.5)
    erosion = st.number_input("Annual Keytruda erosion after cliff begins (%)", min_value=0.0, max_value=80.0, value=25.0, step=1.0)
    cliff_start_year = st.number_input("First erosion year", min_value=2026, max_value=2035, value=2029, step=1)
    st.caption("Patent timing and biosimilar entry are uncertain. Treat the erosion rate and start year as scenarios, not facts.")


# ----------------------------- Generic helpers -----------------------------
def _num(x):
    """Convert to float or NaN."""
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def _first_valid(*vals):
    for v in vals:
        v = _num(v)
        if pd.notna(v) and v != 0:
