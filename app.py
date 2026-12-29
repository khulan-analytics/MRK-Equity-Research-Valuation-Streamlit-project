import warnings
from contextlib import contextmanager
from datetime import date

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf
from scipy import stats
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
DEFAULT_SEC_EMAIL = "student.project@example.com"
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
NN_NAME = "Neural Network (experimental)"
NAIVE_NAME = "Naive (last quarter)"

SCENARIO_NARRATIVES = {
    "Bull": "Slower biosimilar penetration and stronger replacement-product growth. Keytruda erodes more slowly, "
            "the rest of the portfolio grows faster, and new launches ramp above the base case.",
    "Base": "Moderate erosion after the cliff begins and continued growth in the rest of the portfolio. "
            "New launches ramp as entered in the sidebar.",
    "Bear": "Faster biosimilar penetration and weaker replacement-product growth. Keytruda erodes faster, "
            "the rest of the portfolio grows more slowly, and new launches under-deliver.",
}
# (erosion multiplier, change in non-Keytruda growth in percentage points, pipeline multiplier)
SCENARIO_DEFAULTS = {"Bull": (0.6, 1.0, 1.5), "Base": (1.0, 0.0, 1.0), "Bear": (1.5, -2.0, 0.5)}

# Named Merck pipeline assets.
# Financial assumptions remain illustrative placeholders: replace with sourced estimates.
# Money in $bn. pos = probability of technical and regulatory success.
LAUNCH_DEFAULT_PRODUCTS = pd.DataFrame([
    {
        "name": "MK-1406 (formerly CD388; influenza prevention)",
        "launch_year": 2029,
        "peak": 3.0,
        "years_to_peak": 6,
        "pos": 0.60,
        "margin": 0.50,
        "dev_cost": 0.40,
        "source": "Merck acquired Cidara Jan 7, 2026; Phase 3. Financial assumptions illustrative."
    },
    {
        "name": "MK-4208 (formerly TERN-701; CML)",
        "launch_year": 2030,
        "peak": 4.0,
        "years_to_peak": 6,
        "pos": 0.45,
        "margin": 0.55,
        "dev_cost": 0.50,
        "source": "Merck acquired Terns May 5, 2026; Phase 1/2. Financial assumptions illustrative."
    },
])
# Scenario levers: probability multiplier, peak-sales multiplier, launch delay in years
LAUNCH_SCENARIOS = {"Bull": (1.15, 1.30, 0), "Base": (1.00, 1.00, 0), "Bear": (0.70, 0.60, 1)}
SRC_NAMED, SRC_GENERIC, SRC_BOTH = ("Named launch assets only", "Generic pipeline assumption only",
                                    "Generic + named launch assets")

# Keytruda loss-of-exclusivity dates by region. These are widely reported figures, NOT verified against a filing.
# Check each row against Merck's latest 10-K (patent / market exclusivity disclosures), record the source, and tick
# "verified" only when you have done so. The table is a checklist; the model uses the sidebar's first erosion year
# (US) and the ex-US delay.
EXCLUSIVITY_DEFAULTS = pd.DataFrame([
    {"region": "United States", "year": 2028.0, "source": "Widely reported; not verified - cite the 10-K page", "verified": False},
    {"region": "China", "year": 2028.0, "source": "Widely reported; not verified - check local rights", "verified": False},
    {"region": "European Union", "year": 2031.0, "source": "Widely reported; not verified - check country-specific rights", "verified": False},
    {"region": "Japan", "year": 2032.0, "source": "Widely reported; not verified - cite the 10-K page", "verified": False},
])

import streamlit as st

st.set_page_config(
    page_title="MSBA | Equity Research & FP&A",
    layout="wide"
)

st.title("MSBA Student | University at Buffalo")
st.caption("Equity Research & Valuation | FP&A | Financial Modeling")

with st.sidebar:
    st.header("Data & assumptions")
    st.markdown("**Data sources**")
    st.write("Yahoo Finance · SEC EDGAR · FRED")
    if st.button("Clear cached data / retry"):
        st.cache_data.clear()
        st.rerun()
    fred_key = st.text_input("FRED API key (optional)", type="password",
                             help="Get a key from fred.stlouisfed.org. Without it, enter the risk-free rate manually.")
    sec_email = st.text_input("Your email for SEC requests", value="", placeholder="you@university.edu",
                              help="The SEC asks every automated client to identify itself. A placeholder address may be blocked.")
    st.markdown("---")
    as_of = st.date_input("Valuation date", value=date.today(),
                          help="The DCF discounts cash flows to this date. Only the part of each fiscal year after this date is counted.")
    st.markdown("---")
    st.subheader("DCF assumptions")
    forecast_years = st.slider("Forecast horizon (years after last reported fiscal year)", 5, 10, 10,
                               help="A longer horizon helps only if the business stabilizes by the end. Check the final-year revenue "
                                    "growth shown in the DCF tab: if revenue is still shrinking, positive terminal growth is not defensible.")
    risk_free_manual = st.number_input("Risk-free rate (%)", min_value=0.0, max_value=15.0, value=4.2, step=0.1)
    equity_risk_premium = st.number_input("Equity risk premium (%)", min_value=0.0, max_value=15.0, value=5.0, step=0.1)
    cost_of_debt = st.number_input("Pre-tax cost of debt (%)", min_value=0.0, max_value=20.0, value=4.5, step=0.1)
    tax_rate = st.slider("Marginal tax rate (%)", 0, 40, 15,
                         help="A judgment call. Merck's effective rate is distorted by non-deductible acquired-R&D charges and "
                              "foreign mix. See the tax-rate sensitivity table in the DCF tab.")
    terminal_growth = st.number_input("Terminal growth rate (%)", min_value=0.0, max_value=6.0, value=2.5, step=0.1)
    cap_terminal = st.checkbox("Cap terminal growth at final-year revenue growth if still shrinking", value=True,
                               help="If revenue is still declining in the last forecast year, the terminal growth rate is lowered to "
                                    "that growth rate (it can go negative) instead of applying positive growth to a shrinking business.")
    mid_year = st.checkbox("Mid-year discounting", value=True,
                           help="Assumes cash flows arrive evenly through each year instead of on December 31.")
    normalize_tv = st.checkbox("Normalize terminal-year cash flow", value=True,
                               help="Rebuilds the first terminal-year cash flow at the terminal growth rate with CapEx at least equal to "
                                    "D&A and working capital tied to growth (never a perpetual cash release), instead of growing the "
                                    "last forecast year's FCFF.")
    st.markdown("---")
    st.subheader("Patent-cliff assumptions")
    keytruda_revenue = st.number_input(
        "Keytruda annual revenue ($bn)", min_value=0.0, value=29.5, step=0.5,
        help="Replace this illustrative starting value with the reported figure from Merck's annual report.")
    keytruda_fy = st.number_input(
        "Fiscal year of the Keytruda revenue above", min_value=2015, max_value=2035, value=2024, step=1,
        help="Must match the fiscal year of the total revenue taken from SEC filings, or the revenue split is distorted.")
    roll_forward = st.checkbox(
        "Roll Keytruda revenue forward to the SEC base year", value=False,
        help="If the Keytruda input is from an earlier fiscal year than the latest SEC year, grow it forward at the pre-erosion "
             "Keytruda growth rate. This is a stopgap: entering the reported figure for the SEC base year is better.")
    non_keytruda_growth = st.number_input("Existing non-Keytruda annual growth (%)", min_value=-10.0, max_value=20.0, value=3.0, step=0.5,
                                          help="Growth of the existing portfolio. Keep this modest if you also add pipeline revenue below, "
                                               "to avoid counting new launches twice.")
    pre_cliff_growth = st.number_input("Keytruda growth before erosion (%)", min_value=-20.0, max_value=30.0, value=5.0, step=0.5)
    erosion = st.number_input("Annual Keytruda erosion after cliff begins (%)", min_value=0.0, max_value=80.0, value=25.0, step=1.0)
    cliff_start_year = st.number_input("First erosion year (US)", min_value=2026, max_value=2035, value=2029, step=1,
                                       help="First year of US Keytruda erosion. Ex-US erosion starts later (see below).")
    us_share_pct = st.number_input(
        "US share of Keytruda revenue (%)", min_value=0.0, max_value=100.0, value=55.0, step=1.0,
        help="PLACEHOLDER. Take the US share of Keytruda sales from Merck's 10-K or earnings release for the base year.")
    exus_delay = st.number_input(
        "Ex-US erosion starts this many years after the US", min_value=0, max_value=8, value=2, step=1,
        help="Reported ex-US exclusivity runs later than the US (EU and Japan, per the exclusivity table), so ex-US erosion starts "
             "later. One blended delay is used for all ex-US regions, and China (reported 2028) is not modelled separately. "
             "Set to 0 to erode all regions from the same year.")
    mature_kt_growth = st.number_input(
        "No-cliff counterfactual: Keytruda growth from the first erosion year (%)", min_value=-20.0, max_value=30.0,
        value=3.0, step=0.5,
        help="Used only for the 'what if there were no cliff' comparison. Keytruda keeps growing at this stated mature rate "
             "(set it equal to the pre-cliff rate above if you prefer). Zero erosion would mean flat sales, not continued growth.")
    st.markdown("**Replacement revenue (new launches & pipeline)**")
    rev_source = st.selectbox(
        "Replacement-revenue source", [SRC_NAMED, SRC_GENERIC, SRC_BOTH], index=0,
        help="Named launch assets are risk-adjusted by probability of success (edit them in the Patent cliff tab). "
             "The generic assumption below is an unsourced growth curve. Choosing both can double count, so lower the generic "
             "figure to represent only pipeline beyond the named assets.")
    pipeline_y1 = st.number_input("Generic pipeline revenue in year 1 ($bn)", min_value=0.0, value=2.0, step=0.5,
                                  help="Illustrative. Used only when the source above includes the generic assumption.")
    pipeline_growth = st.number_input("Generic pipeline revenue growth per year (%)", min_value=-20.0, max_value=100.0, value=35.0, step=5.0)
    with st.expander("Scenario multipliers (Bull / Base / Bear)"):
        st.caption("Each scenario adjusts the base assumptions above. These are narratives, not predictions.")
        scn_params = {}
        for _name, (_em, _ga, _pm) in SCENARIO_DEFAULTS.items():
            st.markdown(f"**{_name}**")
            _c1, _c2, _c3 = st.columns(3)
            scn_params[_name] = {
                "erosion_mult": _c1.number_input("Erosion x", min_value=0.0, max_value=3.0, value=_em, step=0.1, key=f"scn_em_{_name}"),
                "growth_adj": _c2.number_input("Growth +/- pts", min_value=-10.0, max_value=10.0, value=_ga, step=0.5, key=f"scn_ga_{_name}"),
                "pipeline_mult": _c3.number_input("Generic pipeline x", min_value=0.0, max_value=3.0, value=_pm, step=0.1, key=f"scn_pm_{_name}"),
            }
    st.caption("Patent timing and biosimilar entry are uncertain. Treat the erosion rate and start year as scenarios, not facts.")


# ----------------------------- Generic helpers -----------------------------
@contextmanager
def guarded(name):
    """Keep one failing tab from taking down the whole app; show the traceback instead."""
    try:
        yield
    except Exception as e:  # Streamlit's rerun/stop signals are BaseExceptions and pass through
        st.error(f"The '{name}' tab hit an error: {type(e).__name__}: {e}")
        st.exception(e)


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
            return v
    return np.nan


def fmt_bn(x):
    return "—" if pd.isna(x) else f"${x:,.2f}B"


def esc(text):
    """Escape dollar signs so Streamlit markdown does not turn '$...$' into LaTeX."""
    return str(text).replace("$", "\\$")


def safe_latest(series, default=np.nan):
    s = pd.to_numeric(series, errors="coerce").dropna()
    return float(s.iloc[-1]) if len(s) else default


def latest_row(df, cols):
    """Latest fiscal year where ALL requested columns have data (keeps years consistent)."""
    if df is None or df.empty:
        return None
    cols = [c for c in cols if c in df.columns]
    if not cols:
        return None
    sub = df.dropna(subset=cols)
    return sub.iloc[-1] if not sub.empty else None


def show_df(df, fmt="{:,.2f}"):
    """Display a dataframe with missing values shown as an em dash."""
    if df is None or df.empty:
        st.info("No data available.")
        return

    def _fmt(v):
        if pd.isna(v):
            return "—"
        try:
            return fmt.format(v)
        except (ValueError, TypeError):
            return str(v)

    st.dataframe(df.style.format(_fmt))


def styled(df, fmt):
    """Styler that ignores format keys for missing columns and resets the index."""
    df = df.reset_index(drop=True)
    return df.style.format({k: v for k, v in fmt.items() if k in df.columns}, na_rep="—")


# ----------------------------- Yahoo Finance -----------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def yahoo_history(symbol, period="5y"):
    # Raises on failure -> failures are NOT cached.
    df = yf.Ticker(symbol).history(period=period, auto_adjust=True, actions=True)
    if df is None or df.empty:
        raise RuntimeError(f"Yahoo returned no price history for {symbol}")
    return df


@st.cache_data(ttl=3600, show_spinner=False)
def yahoo_statements(symbol):
    t = yf.Ticker(symbol)
    return {"income": t.financials, "balance": t.balance_sheet, "cashflow": t.cashflow}


@st.cache_data(ttl=3600, show_spinner=False)
def _yahoo_snapshot_cached(symbol):
    """
    Build a market snapshot from several Yahoo endpoints with fallbacks.
    Raises if nothing useful is found, so a failed lookup is never cached.
    """
    t = yf.Ticker(symbol)

    try:
        info = t.get_info() or {}
    except Exception:
        info = {}

    def fi(key):
        try:
            return _num(t.fast_info[key])
        except Exception:
            return np.nan

    last_price = _first_valid(fi("last_price"), info.get("currentPrice"), info.get("regularMarketPrice"))
    shares = _first_valid(info.get("sharesOutstanding"), fi("shares"))
    market_cap = _first_valid(info.get("marketCap"), fi("market_cap"),
                              last_price * shares if pd.notna(last_price) and pd.notna(shares) else np.nan)

    # Dividend yield from trailing-12-month dividends (avoids unit ambiguity of 'dividendYield')
    div_yield_pct = np.nan
    try:
        divs = t.dividends
        if divs is not None and len(divs):
            idx = pd.DatetimeIndex(divs.index)
            if idx.tz is not None:
                idx = idx.tz_localize(None)
            divs = pd.Series(divs.values, index=idx)
            ttm = divs[divs.index >= (pd.Timestamp.today() - pd.Timedelta(days=365))].sum()
            if pd.notna(last_price) and last_price > 0 and ttm > 0:
                div_yield_pct = ttm / last_price * 100
    except Exception:
        pass
    if pd.isna(div_yield_pct):
        dy = _num(info.get("dividendYield"))
        if pd.notna(dy):
            # Newer yfinance returns percent already (e.g. 3.2); older returned a fraction (0.032).
            div_yield_pct = dy if dy >= 0.2 else dy * 100

    # Debt and cash from balance sheet if missing in info
    total_debt = _num(info.get("totalDebt"))
    total_cash = _num(info.get("totalCash"))
    if pd.isna(total_debt) or pd.isna(total_cash):
        try:
            bs = t.balance_sheet
            if bs is not None and not bs.empty:
                latest = bs.iloc[:, 0]
                if pd.isna(total_debt):
                    total_debt = _first_valid(latest.get("Total Debt"))
                if pd.isna(total_cash):
                    total_cash = _first_valid(
                        latest.get("Cash Cash Equivalents And Short Term Investments"),
                        latest.get("Cash And Cash Equivalents"))
        except Exception:
            pass

    snap = {
        "name": info.get("longName") or info.get("shortName") or symbol,
        "short_name": info.get("shortName") or symbol,
        "last_price": last_price,
        "market_cap": market_cap,
        "shares": shares,
        "beta": _num(info.get("beta")),
        "dividend_yield_pct": div_yield_pct,
        "total_debt": total_debt,
        "total_cash": total_cash,
        "trailing_pe": _num(info.get("trailingPE")),
        "forward_pe": _num(info.get("forwardPE")),
        "price_to_sales": _num(info.get("priceToSalesTrailing12Months")),
    }
    if pd.isna(snap["market_cap"]) and pd.isna(snap["last_price"]):
        raise RuntimeError(f"Yahoo returned no usable data for {symbol} (possible rate limit)")
    return snap


def yahoo_snapshot(symbol):
    """Returns (snapshot_dict, error_message_or_None)."""
    try:
        return _yahoo_snapshot_cached(symbol), None
    except Exception as e:
        return {}, f"{symbol}: {e}"


def _strip_tz(s):
    """Return a copy of a price series with a timezone-naive, normalized date index."""
    idx = pd.DatetimeIndex(s.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return pd.Series(s.values, index=idx.normalize())


def annualize_beta(stock, benchmark="^GSPC"):
    """5-year regression beta of DAILY returns vs the S&P 500."""
    try:
        a = _strip_tz(yahoo_history(stock, "5y")["Close"]).pct_change().dropna()
        b = _strip_tz(yahoo_history(benchmark, "5y")["Close"]).pct_change().dropna()
    except Exception:
        return np.nan
    joined = pd.concat([a.rename("stock"), b.rename("market")], axis=1).dropna()
    if len(joined) < 30:
        return np.nan
    var = joined["market"].var()
    return float(joined["stock"].cov(joined["market"]) / var) if var else np.nan


def monthly_beta(stock, benchmark="^GSPC"):
    """5-year regression beta of MONTHLY returns vs the S&P 500 (comparable to Yahoo's quoted beta)."""
    try:
        a = _strip_tz(yahoo_history(stock, "5y")["Close"])
        b = _strip_tz(yahoo_history(benchmark, "5y")["Close"])
    except Exception:
        return np.nan
    monthly = []
    for s in (a, b):
        try:
            m = s.resample("ME").last()
        except ValueError:  # pandas < 2.2 uses "M"
            m = s.resample("M").last()
        monthly.append(m.pct_change())
    joined = pd.concat(monthly, axis=1, keys=["stock", "market"]).dropna()
    if len(joined) < 24:
        return np.nan
    var = joined["market"].var()
    return float(joined["stock"].cov(joined["market"]) / var) if var else np.nan


@st.cache_data(ttl=3600, show_spinner=False)
def peer_betas(symbols):
    """Daily-return 5y betas for a tuple of peer tickers."""
    return {s: annualize_beta(s) for s in symbols}


def blume(b):
    """Blume-adjusted beta: pulls a raw beta toward the market average of 1.0."""
    return 0.67 * b + 0.33 if pd.notna(b) else np.nan


@st.cache_data(ttl=3600, show_spinner=False)
def _fundamentals_fallback(symbol, price, market_cap):
    """Compute P/E and P/S from quarterly statements when Yahoo 'info' is empty.
    Raises if nothing could be computed, so a failed lookup is never cached."""
    t = yf.Ticker(symbol)
    out = {"trailing_pe": np.nan, "price_to_sales": np.nan, "forward_pe": np.nan}

    def ttm(df, names):
        try:
            if df is None or df.empty:
                return np.nan
            for n in names:
                if n in df.index:
                    vals = pd.to_numeric(df.loc[n].iloc[:4], errors="coerce").dropna()
                    if len(vals) == 4:
                        return float(vals.sum())
        except Exception:
            pass
        return np.nan

    try:
        q = t.quarterly_income_stmt
    except Exception:
        q = None

    eps = ttm(q, ["Diluted EPS", "Basic EPS"])
    if pd.notna(price) and pd.notna(eps) and eps > 0:
        out["trailing_pe"] = price / eps

    rev = ttm(q, ["Total Revenue", "Operating Revenue"])
    if pd.notna(market_cap) and pd.notna(rev) and rev > 0:
        out["price_to_sales"] = market_cap / rev

    # Forward EPS: try several Yahoo sources, in order
    def _from_table(getter, col):
        try:
            tbl = getter()
            if tbl is not None and "+1y" in tbl.index:
                v = pd.to_numeric(tbl.loc["+1y", col], errors="coerce")
                if pd.notna(v) and v > 0:
                    return float(v)
        except Exception:
            pass
        return np.nan

    feps = _from_table(lambda: t.earnings_estimate, "avg")
    if pd.isna(feps):
        feps = _from_table(lambda: t.eps_trend, "current")
    if pd.isna(feps):
        try:
            v = pd.to_numeric(t.get_info().get("forwardEps"), errors="coerce")
            feps = float(v) if pd.notna(v) and v > 0 else np.nan
        except Exception:
            pass

    if pd.notna(price) and pd.notna(feps) and feps > 0:
        out["forward_pe"] = price / feps

    if all(pd.isna(v) for v in out.values()):
        raise RuntimeError(f"No fundamentals found for {symbol}")
    return out


def fundamentals_fallback(symbol, price, market_cap):
    try:
        return _fundamentals_fallback(symbol, price, market_cap)
    except Exception:
        return {"trailing_pe": np.nan, "price_to_sales": np.nan, "forward_pe": np.nan}


# ----------------------------- FRED -----------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def fred_series(series_id, api_key):
    if not api_key:
        return pd.DataFrame()
    url = "https://api.stlouisfed.org/fred/series/observations"
    params = {"series_id": series_id, "api_key": api_key, "file_type": "json"}
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    obs = r.json().get("observations", [])
    df = pd.DataFrame(obs)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.dropna(subset=["value"]).set_index("date")[["value"]]


# ----------------------------- SEC EDGAR -----------------------------
@st.cache_data(ttl=86400, show_spinner=False)
def sec_companyfacts(cik, contact_email):
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik.zfill(10)}.json"
    headers = {"User-Agent": f"MRK-Equity-Research-Student {contact_email or DEFAULT_SEC_EMAIL}"}
    r = requests.get(url, headers=headers, timeout=30)
    r.raise_for_status()
    return r.json()


def _empty_fact_frame():
    return pd.DataFrame({"value": pd.Series(dtype=float), "filed": pd.Series(dtype=object),
                         "tag": pd.Series(dtype=object)}, index=pd.DatetimeIndex([]))


def _sec_fact_frame(companyfacts, tag):
    """Annual (10-K, FY) observations for one XBRL tag: value, filing date and tag, indexed by period end."""
    facts = companyfacts.get("facts", {}).get("us-gaap", {})
    if tag not in facts:
        return _empty_fact_frame()
    units = facts[tag].get("units", {})
    unit = "USD" if "USD" in units else next(iter(units), None)
    if unit is None:
        return _empty_fact_frame()
    rows = []
    for x in units[unit]:
        if x.get("form") != "10-K" or x.get("fp") != "FY" or not x.get("end"):
            continue
        if "start" in x:  # duration facts: keep ~annual periods only
            days = (pd.to_datetime(x["end"]) - pd.to_datetime(x["start"])).days
            if not 300 <= days <= 400:
                continue
        rows.append({"date": pd.to_datetime(x["end"]), "value": float(x["val"]), "filed": x.get("filed", "")})
    if not rows:
        return _empty_fact_frame()
    df = (pd.DataFrame(rows).sort_values(["date", "filed"]).drop_duplicates("date", keep="last")
          .set_index("date"))
    df["tag"] = tag
    return df[["value", "filed", "tag"]]


def sec_fact_frame_multi(companyfacts, tag_candidates):
    """Combine ALL candidate tags. Earlier tags take priority; later tags fill gaps."""
    frames = [f for f in (_sec_fact_frame(companyfacts, t) for t in tag_candidates) if not f.empty]
    if not frames:
        return _empty_fact_frame()
    out = pd.concat(frames)
    return out[~out.index.duplicated(keep="first")].sort_index()


def clean_sec(df, core=("Revenue", "Net income")):
    """Drop empty years/columns. Never fabricates values."""
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    df = df.dropna(how="all")                  # fully empty years
    df = df.dropna(axis=1, how="all")          # metrics with no data at all
    core = [c for c in core if c in df.columns]
    if core:
        strict = df.dropna(subset=core, how="all")   # keep a year if ANY core metric exists
        if not strict.empty:
            df = strict
    return df


PROXY_LABEL = "Calculated proxy (pre-tax income + interest expense - interest income)"


def get_sec_financials(contact_email):
    """Returns (annual financials in USD, data-quality table describing where each key value came from)."""
    cf = sec_companyfacts(SEC_CIK, contact_email)
    definitions = {
        "Revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues",
                    "SalesRevenueNet", "SalesRevenueGoodsNet"],
        "Operating income": ["OperatingIncomeLoss"],
        "Net income": ["NetIncomeLoss", "ProfitLoss"],
        "Operating cash flow": ["NetCashProvidedByUsedInOperatingActivities",
                                "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
        "Capital expenditures": ["PaymentsToAcquirePropertyPlantAndEquipment",
                                 "PaymentsToAcquireProductiveAssets"],
        "D&A": ["DepreciationDepletionAndAmortization", "DepreciationAndAmortization",
                "DepreciationDepletionAndAmortizationPropertyPlantAndEquipment"],
        "R&D expense": ["ResearchAndDevelopmentExpense",
                        "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"],
        "Total assets": ["Assets"],
        "Long-term debt": ["LongTermDebtNoncurrent", "LongTermDebt"],
        "Cash": ["CashAndCashEquivalentsAtCarryingValue"],
        # Informational: acquired IPR&D charges, if Merck tags them. Used only to help you size a manual add-back.
        "Acquired IPR&D (tagged)": ["ResearchAndDevelopmentInProcess"],
        # Helper rows used only to derive an EBIT proxy; dropped below
        "Pretax income": ["IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
                          "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments"],
        "Interest expense": ["InterestExpense", "InterestExpenseDebt", "InterestExpenseNonoperating"],
        "Interest income": ["InvestmentIncomeInterest", "InvestmentIncomeInterestAndDividend", "InterestIncomeOther"],
    }
    frames = {label: sec_fact_frame_multi(cf, tags) for label, tags in definitions.items()}
    df = pd.concat({label: f["value"].astype(float) for label, f in frames.items()}, axis=1).sort_index()
    idx = df.index

    # Merck doesn't report an operating income line, so use an EBIT proxy:
    # pre-tax income + interest expense - interest income. This is still not true EBIT: pre-tax income also contains
    # other (income) expense items. A missing interest value is treated as zero in this proxy only.
    oi_direct = df["Operating income"]
    ebit_proxy = df["Pretax income"] + df["Interest expense"].fillna(0) - df["Interest income"].fillna(0)
    df["Operating income"] = oi_direct.fillna(ebit_proxy)

    source = pd.Series(
        np.select([oi_direct.notna().to_numpy(), df["Pretax income"].notna().to_numpy()],
                  ["SEC XBRL (reported)", PROXY_LABEL], default="Missing"),
        index=idx)
    oi_filed = frames["Operating income"]["filed"].reindex(idx)
    oi_filed = oi_filed.where(oi_direct.notna(), frames["Pretax income"]["filed"].reindex(idx))
    quality = pd.DataFrame({
        "Revenue XBRL tag": frames["Revenue"]["tag"].reindex(idx),
        "Revenue filed": frames["Revenue"]["filed"].reindex(idx),
        "Operating income source": source,
        "Operating income XBRL tag": frames["Operating income"]["tag"].reindex(idx),
        "Operating income filed": oi_filed,
        "Interest expense reported": df["Interest expense"].notna().map({True: "Yes", False: "No (treated as 0)"}),
        "Interest income reported": df["Interest income"].notna().map({True: "Yes", False: "No (treated as 0)"}),
    }, index=idx)

    df = df.drop(columns=["Pretax income", "Interest expense", "Interest income"])
    df = clean_sec(df)
    return df, quality.reindex(df.index)


def sec_quarterly_series(companyfacts, tag_candidates):
    """
    Single-quarter values for an income-statement tag.
    Q1-Q3 come from ~90-day facts in 10-Qs; Q4 = full-year (10-K) minus the 9-month year-to-date fact.
    Earlier tags in tag_candidates take priority.
    """
    facts = companyfacts.get("facts", {}).get("us-gaap", {})
    frames = []
    for prio, tag in enumerate(tag_candidates):
        units = facts.get(tag, {}).get("units", {})
        if "USD" not in units:
            continue
        rows = []
        for x in units["USD"]:
            if x.get("form") not in ("10-K", "10-Q") or "start" not in x or not x.get("end"):
                continue
            start, end = pd.to_datetime(x["start"]), pd.to_datetime(x["end"])
            rows.append({"start": start, "end": end, "days": (end - start).days,
                         "val": float(x["val"]), "filed": x.get("filed", ""), "prio": prio})
        if rows:
            frames.append(pd.DataFrame(rows))
    if not frames:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))

    df = pd.concat(frames, ignore_index=True)
    df = (df.sort_values(["start", "end", "prio", "filed"], ascending=[True, True, True, False])
            .drop_duplicates(["start", "end"], keep="first"))

    quarters = df[df["days"].between(80, 100)].set_index("end")["val"]
    quarters = quarters[~quarters.index.duplicated(keep="first")]

    nine_month = df[df["days"].between(260, 290)]
    q4 = {}
    for _, fy in df[df["days"].between(350, 380)].iterrows():
        match = nine_month[nine_month["start"] == fy["start"]]
        if not match.empty:
            q4[fy["end"]] = fy["val"] - match.iloc[0]["val"]

    q4_series = pd.Series(q4, dtype=float) if q4 else pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    s = pd.concat([quarters, q4_series]).sort_index()
    return s[~s.index.duplicated(keep="first")]


def get_sec_quarterly_financials(contact_email):
    cf = sec_companyfacts(SEC_CIK, contact_email)
    definitions = {
        "Revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues",
                    "SalesRevenueNet", "SalesRevenueGoodsNet"],
        "Net income": ["NetIncomeLoss", "ProfitLoss"],
        "R&D expense": ["ResearchAndDevelopmentExpense",
                        "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"],
    }
    out = {label: sec_quarterly_series(cf, tags) for label, tags in definitions.items()}
    df = pd.concat(out, axis=1).sort_index()
    return df.dropna(how="all")


# ----------------------------- Revenue forecast (Naive, Seasonal YoY, Holt-Winters, SARIMA, Neural Network) -----------------------------
def build_ml_dataset(qdf):
    """
    Scale-free features known at quarter t. The target is next quarter's revenue, modelled as
    log(revenue[t+1] / revenue[t-3]): growth over the same quarter one year earlier.
    """
    df = qdf.sort_index().dropna(subset=["Revenue"]).copy()

    # Use only the latest unbroken run of quarters (lags are positional)
    if len(df) >= 2:
        gaps = df.index.to_series().diff().dt.days
        breaks = gaps[gaps > 120].index
        if len(breaks):
            df = df.loc[breaks[-1]:]

    rev = df["Revenue"]
    feat = pd.DataFrame(index=df.index)
    feat["QoQ growth"] = rev.pct_change(1)
    feat["YoY growth"] = rev.pct_change(4)
    feat["YoY growth (prior quarter)"] = feat["YoY growth"].shift(1)
    if "R&D expense" in df:
        feat["R&D / revenue"] = df["R&D expense"] / rev
    if "Net income" in df:
        feat["Net margin"] = df["Net income"] / rev
    target_quarter = pd.DatetimeIndex(df.index + pd.offsets.QuarterEnd(1)).quarter
    for q in (2, 3, 4):
        feat[f"Target is Q{q}"] = (np.asarray(target_quarter) == q).astype(float)
    feat = feat.replace([np.inf, -np.inf], np.nan)

    # last = revenue now; base = revenue in the same quarter as the target, one year earlier (t-3)
    aux = pd.DataFrame({"last": rev, "base": rev.shift(3), "yoy": feat["YoY growth"]})
    keep = feat["YoY growth (prior quarter)"].notna() & aux["base"].notna()
    feat, aux = feat[keep], aux[keep]
    if feat.empty:
        raise ValueError("Not enough consecutive quarterly observations to build lagged features.")

    next_dates = pd.Series(df.index, index=df.index).shift(-1).reindex(feat.index)
    y_all = rev.shift(-1).reindex(feat.index)
    has_target = y_all.notna() & next_dates.notna()

    latest_features, latest_aux = feat.iloc[[-1]], aux.iloc[[-1]]
    X, y, aux_t = feat[has_target].copy(), y_all[has_target].copy(), aux[has_target].copy()
    new_index = pd.DatetimeIndex(next_dates[has_target])  # index = target quarter end
    X.index, y.index, aux_t.index = new_index, new_index, new_index
    return X, y, aux_t, latest_features, latest_aux


def _make_nn():
    """Small neural net; the log-growth target is standardized so the MLP behaves."""
    return TransformedTargetRegressor(
        regressor=Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", MLPRegressor(hidden_layer_sizes=(4,), activation="relu", alpha=1.0,
                                   learning_rate_init=0.005, max_iter=5000,
                                   early_stopping=False, random_state=42)),
        ]),
        transformer=StandardScaler(),
    )


def _score(name, kind, actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    err = actual - predicted
    return {
        "Model": name,
        "Type": kind,
        "RMSE ($bn)": float(np.sqrt(np.mean(err ** 2))) / 1e9,
        "MAE ($bn)": float(np.mean(np.abs(err))) / 1e9,
        "MAPE (%)": float(np.mean(np.abs(err) / actual)) * 100,
        "R-squared": float(r2_score(actual, predicted)) if len(actual) >= 2 else np.nan,
    }


def _holt_forecast(history):
    """Holt-Winters (damped trend, multiplicative seasonality) one-step forecast; NaN if unavailable."""
    if ExponentialSmoothing is None or len(history) < 12:
        return np.nan
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = ExponentialSmoothing(np.asarray(history, dtype=float), trend="add", damped_trend=True,
                                       seasonal="mul", seasonal_periods=4,
                                       initialization_method="estimated").fit()
            return float(np.asarray(fit.forecast(1))[-1])
    except Exception:
        return np.nan


def _sarima_forecast(history, order=(0, 1, 1), seasonal_order=(0, 1, 1, 4)):
    """One-step SARIMA forecast fitted on log revenue; NaN if statsmodels is missing or the fit fails."""
    if SARIMAX is None or len(history) < 16:
        return np.nan
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = SARIMAX(np.log(np.asarray(history, dtype=float)), order=order,
                          seasonal_order=seasonal_order, enforce_stationarity=False,
                          enforce_invertibility=False).fit(disp=False)
            return float(np.exp(np.asarray(fit.forecast(1))[-1]))
    except Exception:
        return np.nan


@st.cache_data(ttl=86400, show_spinner=False)
def run_ml_forecast(quarterly_df):
    X, y, aux, latest_features, latest_aux = build_ml_dataset(quarterly_df)

    if len(X) < 20:
        raise ValueError(
            f"Only {len(X)} usable quarterly observations are available. "
            "At least 20 are required for this exploratory model comparison; "
            "fewer observations may produce unstable results."
        )

    # Evaluate on the latest 20% of quarters (at least four).
    test_size = max(4, int(np.ceil(len(X) * 0.20)))
    split = len(X) - test_size
    if split < 12:
        raise ValueError("Not enough training observations after the chronological split.")

    y_test, aux_test = y.iloc[split:], aux.iloc[split:]
    g_all = np.log(y / aux["base"])                       # target: log growth vs same quarter last year
    revenue_history = np.r_[aux["last"].values, latest_aux["last"].values]  # revenue at each feature quarter

    ts_funcs = {
        "Holt-Winters (Holt)": _holt_forecast,
        "SARIMA(0,1,1)(0,1,1,4)": _sarima_forecast,
    }

    # Walk-forward: for every held-out quarter, refit on the most recent TRAIN_WINDOW quarters known then.
    nn_preds = []
    ts_preds = {name: [] for name in ts_funcs}
    for i in range(split, len(X)):
        lo = max(0, i - TRAIN_WINDOW)
        try:
            nn = _make_nn().fit(X.iloc[lo:i], g_all.iloc[lo:i])
            nn_preds.append(float(aux["base"].iloc[i]) * float(np.exp(nn.predict(X.iloc[[i]])[0])))
        except Exception:
            nn_preds.append(np.nan)
        history = revenue_history[max(0, i + 1 - TRAIN_WINDOW - 4): i + 1]
        for name, fn in ts_funcs.items():
            ts_preds[name].append(fn(history))

    metric_rows, prediction_rows = [], []

    def log_predictions(name, kind, predicted):
        metric_rows.append(_score(name, kind, y_test.values, predicted))
        for period_end, actual, estimate in zip(y_test.index, y_test, predicted):
            prediction_rows.append({
                "Model": name,
                "Target quarter end": period_end.date(),
                "Actual revenue ($bn)": actual / 1e9,
                "Predicted revenue ($bn)": float(estimate) / 1e9,
            })

    # Baselines: naive (last quarter carried forward) and seasonal YoY (same quarter last year x latest YoY growth)
    log_predictions(NAIVE_NAME, "Baseline", aux_test["last"].values)
    log_predictions("Seasonal YoY", "Baseline", (aux_test["base"] * (1 + aux_test["yoy"])).values)
    if not np.isnan(nn_preds).any():
        log_predictions(NN_NAME, "ML (experimental)", nn_preds)
    for name, predicted in ts_preds.items():
        if not np.isnan(predicted).any():       # skip a model that is unavailable or failed to fit
            log_predictions(name, "Time series", predicted)

    # Next quarter: refit on the most recent TRAIN_WINDOW labeled quarters.
    base_now = float(latest_aux["base"].iloc[0])
    next_quarter = {
        NAIVE_NAME: float(latest_aux["last"].iloc[0]) / 1e9,
        "Seasonal YoY": base_now * (1 + float(latest_aux["yoy"].iloc[0])) / 1e9,
    }
    try:
        nn = _make_nn().fit(X.iloc[-TRAIN_WINDOW:], g_all.iloc[-TRAIN_WINDOW:])
        next_quarter[NN_NAME] = base_now * float(np.exp(nn.predict(latest_features)[0])) / 1e9
    except Exception:
        pass
    for name, fn in ts_funcs.items():
        value = fn(revenue_history[-(TRAIN_WINDOW + 4):])
        if not np.isnan(value):
            next_quarter[name] = value / 1e9

    metrics_df = pd.DataFrame(metric_rows).sort_values("RMSE ($bn)").reset_index(drop=True)
    seasonal_rmse = metrics_df.loc[metrics_df["Model"] == "Seasonal YoY", "RMSE ($bn)"]
    if len(seasonal_rmse) and seasonal_rmse.iloc[0] > 0:
        metrics_df["RMSE vs Seasonal YoY (x)"] = metrics_df["RMSE ($bn)"] / seasonal_rmse.iloc[0]
    predictions_df = pd.DataFrame(prediction_rows)
    next_quarter_df = pd.DataFrame({
        "Model": list(next_quarter.keys()),
        "Next-quarter revenue forecast ($bn)": list(next_quarter.values()),
    })
    info = {
        "test_start": y_test.index[0].date(),
        "test_end": y_test.index[-1].date(),
        "n_test": len(y_test),
        "n_total": len(X),
        "train_window": TRAIN_WINDOW,
    }
    return metrics_df, predictions_df, next_quarter_df, info


# ----------------------------- Risk-adjusted launch model (named pipeline assets) -----------------------------
def ramp(years_since_launch, years_to_peak):
    """S-curve from 0 to 1 (smoothstep); zero before launch. Peak is reached in the year_to_peak-th year of sales."""
    if years_since_launch < 0:
        return 0.0
    x = min(1.0, (years_since_launch + 1) / max(1.0, float(years_to_peak)))
    return 3 * x ** 2 - 2 * x ** 3


def products_from_df(df):
    """Clean the editable products table into a list of dicts; rows with missing or invalid values are skipped."""
    products = []
    if df is None:
        return products
    for _, r in df.iterrows():
        name = str(r.get("name") or "").strip()
        if not name or name.lower() == "nan":
            continue
        try:
            products.append({
                "name": name,
                "launch_year": int(r["launch_year"]),
                "peak": max(0.0, float(r["peak"])),
                "years_to_peak": max(1, int(r["years_to_peak"])),
                "pos": min(1.0, max(0.0, float(r["pos"]))),
                "margin": min(1.0, float(r["margin"])),
                "dev_cost": max(0.0, float(r["dev_cost"])),
            })
        except (TypeError, ValueError):
            continue
    return products


LAUNCH_COLUMNS = ["Scenario", "Year", "Product", "Unrisked revenue", "Risk-adjusted revenue",
                  "Development cost", "Risk-adjusted EBIT"]


def build_launch_revenue(products, years, base_year, scenario="Base", scenarios=None):
    """
    Probability-weighted launch revenue and EBIT by product and year ($bn).
    Revenue is multiplied by the probability of success. Development spend before launch is NOT risk-weighted,
    because it is spent whether or not the drug succeeds.
    """
    scenarios = scenarios or LAUNCH_SCENARIOS
    pos_m, peak_m, delay = scenarios[scenario]
    rows = []
    for p in products:
        pos = min(1.0, p["pos"] * pos_m)
        launch = p["launch_year"] + int(delay)
        for i in range(1, years + 1):
            yr = base_year + i
            unrisked = p["peak"] * peak_m * ramp(yr - launch, p["years_to_peak"])
            risked = pos * unrisked
            dev = p["dev_cost"] if yr < launch else 0.0
            rows.append({"Scenario": scenario, "Year": yr, "Product": p["name"],
                         "Unrisked revenue": unrisked, "Risk-adjusted revenue": risked,
                         "Development cost": dev, "Risk-adjusted EBIT": risked * p["margin"] - dev})
    return pd.DataFrame(rows, columns=LAUNCH_COLUMNS)


def realized_launch(products, years, base_year, success, peak_mult, delay):
    """
    ONE simulated outcome for the named launch assets ($bn), used by the Monte Carlo.
    success[k] is True/False (the drug either reaches the market or it does not), peak_mult[k] scales peak sales and
    delay[k] is extra launch delay in years. A failed asset earns no revenue. Development cost is still spent each year
    up to the (delayed) launch year, which is conservative because a real failure would usually stop spending earlier.
    Same output columns as build_launch_revenue, so build_path can consume it.
    """
    rows = []
    for k, p in enumerate(products):
        launch = p["launch_year"] + int(delay[k])
        for i in range(1, years + 1):
            yr = base_year + i
            unrisked = p["peak"] * float(peak_mult[k]) * ramp(yr - launch, p["years_to_peak"])
            rev = unrisked if bool(success[k]) else 0.0
            dev = p["dev_cost"] if yr < launch else 0.0
            rows.append({"Scenario": "Monte Carlo", "Year": yr, "Product": p["name"],
                         "Unrisked revenue": unrisked, "Risk-adjusted revenue": rev,
                         "Development cost": dev, "Risk-adjusted EBIT": rev * p["margin"] - dev})
    return pd.DataFrame(rows, columns=LAUNCH_COLUMNS)


# ----------------------------- Scenario + DCF model -----------------------------
def _step_keytruda(kt, yr, cliff_year, a, erosion_rate, no_cliff):
    """One year of Keytruda revenue for one region: pre-cliff growth, then erosion (or mature growth in the counterfactual)."""
    if yr < cliff_year:
        return kt * (1 + a["pre_growth"])
    if no_cliff:
        return kt * (1 + a.get("mature_growth", a["pre_growth"]))
    return kt * (1 - erosion_rate)


def build_path(total_revenue, keytruda_rev, years, base_year, a, scenario, sp, launch=None, use_generic=True,
               no_cliff=False):
    """
    Revenue path for one scenario ($bn). Splits revenue into Keytruda, the existing non-Keytruda portfolio,
    a generic pipeline curve and named launch assets. `a` holds base assumptions (fractions); `sp` the scenario
    multipliers; `launch` is the output of build_launch_revenue for this scenario (or None).
    Keytruda is split into a US part (erosion starts at a["cliff_year"]) and an ex-US part (erosion starts
    a["exus_delay"] years later). Both parts use the same annual erosion rate.
    no_cliff=True is the counterfactual: from its cliff year each Keytruda part keeps GROWING at a["mature_growth"]
    (falling back to the pre-cliff rate) instead of eroding. Every other input (other-growth, pipeline) is untouched,
    so only Keytruda changes.
    """
    s = sp[scenario]
    erosion_rate = 0.0 if no_cliff else min(0.85, max(0.0, a["erosion"] * s["erosion_mult"]))
    other_growth = a["non_key_growth"] + s["growth_adj"] / 100
    kt_total = min(float(keytruda_rev), float(total_revenue))
    us_share = min(1.0, max(0.0, float(a.get("us_share", 1.0))))
    kt_us, kt_ex = kt_total * us_share, kt_total * (1.0 - us_share)
    us_cliff = int(a["cliff_year"])
    ex_cliff = us_cliff + int(a.get("exus_delay", 0))
    other = max(0.0, total_revenue - kt_total)
    if launch is not None and not launch.empty:
        by_year = launch.groupby("Year")[["Risk-adjusted revenue", "Risk-adjusted EBIT"]].sum()
    else:
        by_year = pd.DataFrame({"Risk-adjusted revenue": pd.Series(dtype=float),
                                "Risk-adjusted EBIT": pd.Series(dtype=float)})
    rows = []
    for i in range(1, years + 1):
        yr = base_year + i
        other *= (1 + other_growth)
        kt_us = _step_keytruda(kt_us, yr, us_cliff, a, erosion_rate, no_cliff)
        kt_ex = _step_keytruda(kt_ex, yr, ex_cliff, a, erosion_rate, no_cliff)
        kt = kt_us + kt_ex
        generic = a["pipe_y1"] * (1 + a["pipe_growth"]) ** (i - 1) * s["pipeline_mult"] if use_generic else 0.0
        named = float(by_year["Risk-adjusted revenue"].get(yr, 0.0))
        named_ebit = float(by_year["Risk-adjusted EBIT"].get(yr, 0.0))
        rows.append({"Scenario": scenario, "Year": yr, "Keytruda": kt,
                     "Keytruda (US)": kt_us, "Keytruda (ex-US)": kt_ex,
                     "Existing non-Keytruda": other, "Generic pipeline": generic, "Named launch assets": named,
                     "Pipeline / new launches": generic + named,
                     "Total revenue": kt + other + generic + named,
                     "Launch EBIT": named_ebit, "Keytruda erosion": erosion_rate})
    return pd.DataFrame(rows)


def run_dcf(path, starting_revenue, kt_margin, other_margin, tax, da_pct, capex_pct, nwc_pct):
    """
    FCFF by year (vectorized). EBIT = Keytruda x Keytruda margin + (existing + generic pipeline) x other-products margin
    + named-launch-asset EBIT (already net of development cost). Change in NWC = (revenue this year - revenue last year)
    x NWC percentage, so it responds to revenue growth and releases cash when revenue shrinks. All percentages are fractions.
    """
    p = path.sort_values("Year")
    years = p["Year"].astype(int).to_numpy()
    rev = p["Total revenue"].to_numpy(dtype=float)
    kt = p["Keytruda"].to_numpy(dtype=float)
    other_base = (p["Existing non-Keytruda"] + p["Generic pipeline"]).to_numpy(dtype=float)
    named_ebit = p["Launch EBIT"].to_numpy(dtype=float)

    ebit = kt * kt_margin + other_base * other_margin + named_ebit
    nopat = ebit * (1 - tax)
    da = rev * da_pct
    capex = rev * capex_pct
    prev = np.r_[float(starting_revenue), rev[:-1]]
    delta_nwc = (rev - prev) * nwc_pct
    margin = np.divide(ebit, rev, out=np.full_like(ebit, np.nan), where=rev != 0)
    return pd.DataFrame({
        "Year": years, "Revenue": rev, "Keytruda revenue": kt, "Named-asset EBIT": named_ebit,
        "EBIT": ebit, "EBIT margin": margin, "NOPAT": nopat, "D&A": da,
        "CapEx": capex, "Change in NWC": delta_nwc, "FCFF": nopat + da - capex - delta_nwc,
    })


def cash_flow_timing(years, valuation_date, mid_year):
    """
    Discount timing for each forecast fiscal year (fiscal year ends December 31).
    Only the part of a year after the valuation date is counted; years that ended before it are dropped (weight 0)
    because that cash is already in the balance sheet.
    """
    val = pd.Timestamp(valuation_date)
    rows = []
    for yr in years:
        t_end = (pd.Timestamp(int(yr), 12, 31) - val).days / 365.25
        share = min(1.0, max(0.0, t_end))
        period = t_end - share / 2 if mid_year else t_end
        rows.append({"Year": int(yr), "Share of year included": share, "Years to year-end": t_end,
                     "Discount period": period})
    return pd.DataFrame(rows)


def terminal_fcff(last, g, tax, da_pct, capex_pct, nwc_pct, normalize):
    """
    First cash flow after the forecast. Normalized: revenue grows at g, the final-year blended margin is kept,
    CapEx is at least D&A, and working-capital investment is tied to growth at g (not to the final-year swing).
    Working-capital investment is floored at zero so a shrinking terminal state never books a perpetual cash release.
    """
    if not normalize:
        return float(last["FCFF"]) * (1 + g)
    rev_n = float(last["Revenue"])
    rev_next = rev_n * (1 + g)
    nopat = rev_next * float(last["EBIT margin"]) * (1 - tax)
    da = rev_next * da_pct
    capex = rev_next * max(capex_pct, da_pct)
    delta_nwc = max(0.0, (rev_next - rev_n) * nwc_pct)
    return nopat + da - capex - delta_nwc


def discount_fcff(fcff, wacc, g, debt, cash, shares_bn, timing, tv_cash_flow, tv_time, extra_claims=0.0):
    """Gordon-growth DCF discounted to the valuation date. Returns NaNs when WACC <= g or the horizon is already past."""
    out = {"pv_fcff": np.nan, "tv": np.nan, "pv_tv": np.nan, "ev": np.nan, "eq": np.nan, "per_share": np.nan,
           "tv_pct": np.nan, "tv_ebitda": np.nan}
    fcff = np.asarray(fcff, dtype=float)
    if (not np.isfinite(wacc) or wacc <= g or len(fcff) == 0 or not np.isfinite(tv_cash_flow)
            or timing["Years to year-end"].iloc[-1] <= 0):
        return out
    share = timing["Share of year included"].to_numpy(dtype=float)
    period = timing["Discount period"].to_numpy(dtype=float)
    out["pv_fcff"] = float((fcff * share * (1 + wacc) ** -period).sum())
    out["tv"] = float(tv_cash_flow / (wacc - g))
    out["pv_tv"] = out["tv"] * float((1 + wacc) ** -max(0.0, tv_time))
    out["ev"] = out["pv_fcff"] + out["pv_tv"]
    out["eq"] = out["ev"] - debt + cash - extra_claims
    out["tv_pct"] = out["pv_tv"] / out["ev"] if out["ev"] else np.nan
    if pd.notna(shares_bn) and shares_bn > 0:
        out["per_share"] = out["eq"] / shares_bn
    return out


# ----------------------------- Data loading (each source isolated) -----------------------------
load_errors = []

with st.spinner("Loading MRK market and filing data..."):
    try:
        prices = yahoo_history(TICKER, f"{PRICE_YEARS}y")
    except Exception as e:
        prices = pd.DataFrame()
        load_errors.append(f"Yahoo price history: {e}")

    snap, snap_err = yahoo_snapshot(TICKER)
    if snap_err:
        load_errors.append(f"Yahoo market snapshot: {snap_err}")

    try:
        sec_df, sec_quality = get_sec_financials(sec_email)
    except Exception as e:
        sec_df, sec_quality = pd.DataFrame(), pd.DataFrame()
        load_errors.append(f"SEC annual financials: {e}")

    try:
        sec_q_df = get_sec_quarterly_financials(sec_email)
    except Exception as e:
        sec_q_df = pd.DataFrame()
        load_errors.append(f"SEC quarterly financials for forecast: {e}")

if load_errors:
    st.error("Some live data could not be loaded:\n\n" + "\n".join(f"- {m}" for m in load_errors))
    st.info("Try 'Clear cached data / retry' in the sidebar, run `pip install -U yfinance`, "
            "and note Yahoo may rate-limit requests. SEC requests need a real contact email (sidebar); "
            "placeholder addresses are sometimes blocked.")

# Normalize price data
if not prices.empty:
    prices = prices.copy()
    idx = pd.DatetimeIndex(prices.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    prices.index = idx
    prices.index.name = "Date"
    prices = prices.dropna(subset=["Close"])
    prices["Daily return"] = prices["Close"].pct_change()
    prices["Cumulative return"] = (1 + prices["Daily return"].fillna(0)).cumprod() - 1

# Derived values with fallbacks
current_price = safe_latest(prices["Close"]) if not prices.empty else snap.get("last_price", np.nan)
market_cap = snap.get("market_cap", np.nan)
if pd.isna(market_cap) and pd.notna(current_price) and pd.notna(snap.get("shares", np.nan)):
    market_cap = current_price * snap["shares"]
beta_regression = annualize_beta(TICKER)
beta_display = snap.get("beta", np.nan)
beta_label = "Beta (Yahoo)"
if pd.isna(beta_display) and pd.notna(beta_regression):
    beta_display, beta_label = beta_regression, "Beta (5y vs S&P 500)"
div_yield_pct = snap.get("dividend_yield_pct", np.nan)

# Latest SEC fiscal year with revenue (used by the patent-cliff and DCF tabs)
rev_row = latest_row(sec_df, ["Revenue"])
latest_revenue_bn = rev_row["Revenue"] / 1e9 if rev_row is not None else np.nan
sec_fy = int(rev_row.name.year) if rev_row is not None else None
sec_revenue_ok = bool(np.isfinite(latest_revenue_bn) and latest_revenue_bn > 0)
# Base fiscal year for all scenario paths: the SEC revenue year when available, else the Keytruda input year
base_year = sec_fy if (sec_revenue_ok and sec_fy) else int(keytruda_fy)

# Optional stopgap: grow the Keytruda input forward to the SEC base year so the revenue split uses one fiscal year.
keytruda_revenue_input = float(keytruda_revenue)
keytruda_fy_used = int(keytruda_fy)
kt_rolled = False
if roll_forward and sec_revenue_ok and sec_fy and sec_fy > int(keytruda_fy):
    keytruda_revenue = keytruda_revenue_input * (1 + pre_cliff_growth / 100) ** (sec_fy - int(keytruda_fy))
    keytruda_fy_used = int(sec_fy)
    kt_rolled = True

ASSUME = {
    "non_key_growth": non_keytruda_growth / 100,
    "pre_growth": pre_cliff_growth / 100,
    "erosion": erosion / 100,
    "cliff_year": int(cliff_start_year),
    "us_share": us_share_pct / 100,
    "exus_delay": int(exus_delay),
    "pipe_y1": float(pipeline_y1),
    "pipe_growth": pipeline_growth / 100,
    "mature_growth": mature_kt_growth / 100,
}

# Launch-model inputs: defaults here, replaced by the editable table in the Patent cliff tab
launch_products = products_from_df(LAUNCH_DEFAULT_PRODUCTS)
launch_scn = dict(LAUNCH_SCENARIOS)


def make_path(total_revenue, keytruda_rev, scenario, assume=None, no_cliff=False, replacement=True):
    """
    Scenario revenue path using the replacement-revenue source chosen in the sidebar.
    no_cliff=True: Keytruda keeps growing after the cliff year (counterfactual).
    replacement=False: drop generic pipeline AND named launch assets (including their development cost).
    """
    launch = None
    if replacement and rev_source != SRC_GENERIC:
        launch = build_launch_revenue(launch_products, forecast_years, base_year, scenario, launch_scn)
    return build_path(total_revenue, keytruda_rev, forecast_years, base_year, assume or ASSUME, scenario,
                      scn_params, launch=launch, use_generic=(replacement and rev_source != SRC_NAMED),
                      no_cliff=no_cliff)


def make_all_paths(total_revenue, keytruda_rev):
    return pd.concat([make_path(total_revenue, keytruda_rev, n) for n in ("Bull", "Base", "Bear")], ignore_index=True)


tabs = st.tabs(["Overview", "Market data", "Financial statements", "Patent cliff",
                "DCF valuation", "Peer comparison", "Methodology", "Revenue Forecast"])

# ----------------------------- Overview -----------------------------
with tabs[0], guarded("Overview"):
    st.subheader("Company snapshot")
    st.write(f"**{snap.get('name', 'Merck & Co., Inc.')}** · NYSE: MRK · Pharmaceutical industry")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Latest adjusted price", f"${current_price:,.2f}" if pd.notna(current_price) else "Unavailable")
    c2.metric("Market capitalization", fmt_bn(market_cap / 1e9) if pd.notna(market_cap) else "Unavailable")
    c3.metric(beta_label, f"{beta_display:.2f}" if pd.notna(beta_display) else "Unavailable")
    c4.metric("Dividend yield (TTM)", f"{div_yield_pct:.2f}%" if pd.notna(div_yield_pct) else "Unavailable")
    st.markdown("### Research question")
    st.info("How could the anticipated loss of Keytruda exclusivity affect Merck's future revenue, free cash flow, and intrinsic value?")
    st.markdown(f"### {PRICE_YEARS}-year share-price history")
    if not prices.empty:
        fig = px.line(prices, x=prices.index, y="Close", title="MRK adjusted closing price")
        fig.update_layout(xaxis_title="", yaxis_title="Price ($)")
        st.plotly_chart(fig, key="ov_price")
    st.caption("Market values are current provider snapshots; historical financial statements are based on SEC XBRL filings where available.")

# ----------------------------- Market data -----------------------------
with tabs[1], guarded("Market data"):
    st.subheader("Market performance and risk")
    if not prices.empty:
        c1, c2, c3 = st.columns(3)
        returns = prices["Daily return"].dropna()
        c1.metric("Annualized volatility", f"{returns.std() * np.sqrt(252) * 100:.1f}%")
        c2.metric(f"{PRICE_YEARS}-year cumulative return", f"{prices['Cumulative return'].iloc[-1] * 100:.1f}%")
        c3.metric("Maximum drawdown", f"{((prices['Close'] / prices['Close'].cummax()) - 1).min() * 100:.1f}%")
        st.plotly_chart(px.line(prices, x=prices.index, y="Cumulative return",
                                title="MRK cumulative total-return (dividend-adjusted)"), key="md_cum")
        st.plotly_chart(px.bar(prices.tail(90).reset_index(), x="Date", y="Volume",
                               title="Recent trading volume"), key="md_vol")
        st.download_button("Download MRK price history CSV", prices.to_csv().encode(), "mrk_prices.csv", "text/csv")
    else:
        st.warning("No Yahoo Finance price history is available.")
    st.markdown("### FRED macroeconomic indicators")
    series_choice = st.selectbox("FRED series", list(FRED_DEFAULT_SERIES.keys()))
    sid = FRED_DEFAULT_SERIES[series_choice]
    if fred_key:
        try:
            macro = fred_series(sid, fred_key)
            if not macro.empty:
                st.line_chart(macro)
                st.download_button("Download FRED data CSV", macro.to_csv().encode(), f"{sid}.csv", "text/csv")
            else:
                st.warning("No observations returned for this FRED series.")
        except Exception as e:
            st.error(f"FRED request failed: {e}")
    else:
        st.info(f"Enter a FRED API key in the sidebar to retrieve {sid}. For the DCF, you can use the manual risk-free rate assumption.")

# ----------------------------- Financial statements -----------------------------
with tabs[2], guarded("Financial statements"):
    st.subheader("SEC-reported annual financial data")
    if not sec_df.empty:
        display = sec_df.copy() / 1e9

        chosen = [c for c in ["Revenue", "Operating income", "Net income", "Operating cash flow", "R&D expense"]
                  if c in display and display[c].notna().any()]

        table = display.copy()
        table.index = table.index.year
        table.index.name = "Fiscal year"
        show_df(table)
        st.caption("USD billions. 'Operating income' is an EBIT proxy (pre-tax income + interest expense - interest income) where "
                   "Merck does not report it directly. It is not true EBIT: pre-tax income also contains other (income) expense "
                   "items, and large acquired-IPR&D charges depress it in some years. 'Acquired IPR&D (tagged)' appears only if "
                   "Merck tags it. '—' means no value was reported under the tags used. Verify all figures against the original 10-K.")

        if chosen:
            chart_df = display[chosen].rename_axis("Fiscal year end").reset_index().melt(
                "Fiscal year end", var_name="Metric", value_name="USD billions").dropna()
            st.plotly_chart(px.line(chart_df, x="Fiscal year end", y="USD billions", color="Metric",
                                    markers=True, title="Historical financial performance"), key="fs_hist")
        st.download_button("Download SEC financial data CSV", sec_df.to_csv().encode(), "mrk_sec_financials.csv", "text/csv")

        # ---- Data-quality check ----
        st.markdown("#### Data-quality check")
        if not sec_quality.empty:
            qshow = sec_quality.copy()
            qshow.index = qshow.index.year
            qshow.index.name = "Fiscal year"
            st.dataframe(qshow.fillna("—"))
            st.caption("Shows whether each value came directly from SEC XBRL or from a calculated proxy, and when the filing "
                       "was made. Operating income feeds the DCF's starting EBIT margin, so confirm it below.")
            years_avail = sorted(qshow.index.tolist(), reverse=True)
            recon_year = st.selectbox("Fiscal year to reconcile against Merck's 10-K", years_avail, key="recon_year")
            sel = sec_df[sec_df.index.year == recon_year].iloc[-1]
            c1, c2 = st.columns(2)
            rep_rev = c1.number_input("Revenue reported in the 10-K ($bn)", value=None, step=0.1, key="recon_rev",
                                      placeholder="Enter to compare")
            rep_oi = c2.number_input("Operating income reported in the 10-K ($bn)", value=None, step=0.1, key="recon_oi",
                                     placeholder="Enter to compare")
            for label, rep, col in (("Revenue", rep_rev, "Revenue"), ("Operating income", rep_oi, "Operating income")):
                if rep is not None and col in sel.index and pd.notna(sel[col]):
                    diff = sel[col] / 1e9 - rep
                    ok = abs(diff) <= max(0.005 * abs(rep), 0.05)
                    (st.success if ok else st.warning)(
                        f"{label}: SEC data {sel[col] / 1e9:,.2f} vs 10-K {rep:,.2f} (difference {diff:+.2f}) — "
                        + ("matches within tolerance." if ok else "does not match; check tags or restatements."))
            st.checkbox(f"I reconciled FY{recon_year} revenue and operating income to Merck's 10-K",
                        key=f"recon_ok_{recon_year}")
    else:
        st.warning("SEC companyfacts data could not be loaded. Check the SEC request or use the company's filings directly.")

    with st.expander("Yahoo Finance statement cross-check"):
        try:
            statements = yahoo_statements(TICKER)
            for key, label in [("income", "Income statement"), ("balance", "Balance sheet"), ("cashflow", "Cash flow")]:
                st.markdown(f"**{label}**")
                show_df(statements[key].dropna(how="all"), "{:,.0f}")
        except Exception as e:
            st.warning(f"Yahoo statements unavailable: {e}")

# ----------------------------- Patent cliff -----------------------------
with tabs[3], guarded("Patent cliff"):
    st.subheader("Keytruda patent-cliff scenario model")
    st.markdown(
        "This module splits Merck's revenue into **Keytruda** (US and ex-US), the **existing non-Keytruda portfolio**, a "
        "**generic pipeline** curve and **named launch assets** (risk-adjusted by probability of success), then applies explicit "
        "scenario assumptions. The Keytruda starting revenue is a user-editable input: verify it against Merck's annual report."
    )

    with st.expander("Loss-of-exclusivity dates by region (verify before relying on the cliff year)", expanded=False):
        st.caption("These dates are widely reported but NOT verified here. Check Merck's latest 10-K and other disclosures for the "
                   "patent and market-exclusivity dates of each region and formulation, and write the source in the last column. "
                   "Ex-US dates differ from the US date. This table is a checklist and does not feed the model directly: the model "
                   "uses the sidebar's 'First erosion year (US)' and the ex-US delay, so set the delay from the dates below.")
        excl = st.data_editor(
            EXCLUSIVITY_DEFAULTS, num_rows="dynamic", key="excl_editor", hide_index=True,
            column_config={
                "region": st.column_config.TextColumn("Region"),
                "year": st.column_config.NumberColumn("Exclusivity ends (year)", min_value=2025, max_value=2045, step=1, format="%d"),
                "source": st.column_config.TextColumn("Source (10-K page, press release...)"),
                "verified": st.column_config.CheckboxColumn("Verified against a filing"),
            })
        us_rows = excl[excl["region"].astype(str).str.contains("united states|^us$|^u\\.s\\.", case=False, regex=True, na=False)]
        us_years = pd.to_numeric(us_rows["year"], errors="coerce").dropna()
        if len(us_years) and int(cliff_start_year) <= int(us_years.min()):
            st.warning(f"The first erosion year ({int(cliff_start_year)}) is not after the US exclusivity year entered above "
                       f"({int(us_years.min())}). Erosion would begin before exclusivity ends.")
        if not excl["verified"].fillna(False).astype(bool).all():
            st.info("At least one exclusivity date is unverified. Treat the cliff year as a scenario until each date is checked against a filing.")

    with st.expander("Named launch assets (risk-adjusted)", expanded=False):
        st.caption("Edit every value and write the source of each estimate in the last column. Money in $bn. "
                   "PoS = probability of technical and regulatory success; revenue is multiplied by PoS, while pre-launch "
                   "development cost is not. The defaults are illustrative placeholders, not estimates. Add or delete rows as needed.")
        edited_products = st.data_editor(
            LAUNCH_DEFAULT_PRODUCTS, num_rows="dynamic", key="launch_editor", hide_index=True,
            column_config={
                "name": st.column_config.TextColumn("Product"),
                "launch_year": st.column_config.NumberColumn("Launch year", min_value=2025, max_value=2045, step=1, format="%d"),
                "peak": st.column_config.NumberColumn("Peak sales ($bn)", min_value=0.0, step=0.5),
                "years_to_peak": st.column_config.NumberColumn("Years to peak", min_value=1, max_value=15, step=1, format="%d"),
                "pos": st.column_config.NumberColumn("PoS (0-1)", min_value=0.0, max_value=1.0, step=0.05),
                "margin": st.column_config.NumberColumn("EBIT margin (0-1)", min_value=-1.0, max_value=1.0, step=0.05),
                "dev_cost": st.column_config.NumberColumn("Dev cost / yr pre-launch ($bn)", min_value=0.0, step=0.1),
                "source": st.column_config.TextColumn("Source"),
            })
        launch_products = products_from_df(edited_products)
        st.markdown("**Launch scenario levers**")
        lc = st.columns(3)
        for col, (name, (pm0, km0, dl0)) in zip(lc, LAUNCH_SCENARIOS.items()):
            col.markdown(f"**{name}**")
            pm = col.number_input("PoS x", min_value=0.0, max_value=2.0, value=pm0, step=0.05, key=f"lsc_pm_{name}")
            km = col.number_input("Peak sales x", min_value=0.0, max_value=3.0, value=km0, step=0.05, key=f"lsc_km_{name}")
            dl = col.number_input("Launch delay (yrs)", min_value=0, max_value=5, value=dl0, step=1, key=f"lsc_dl_{name}")
            launch_scn[name] = (pm, km, int(dl))
        if rev_source == SRC_GENERIC:
            st.info("The sidebar is set to the generic pipeline assumption, so these assets are not used in the revenue bridge or DCF.")
        elif not launch_products:
            st.warning("No valid launch assets are defined.")

    pc_revenue_bn = latest_revenue_bn if sec_revenue_ok else 60.0
    if not sec_revenue_ok:
        st.warning("SEC revenue could not be read; using an illustrative total-revenue starting value of \\$60B. "
                   "Replace it with the latest reported value.")

    c1, c2, c3 = st.columns(3)
    c1.metric(f"Total revenue (FY{sec_fy})" if sec_revenue_ok else "Total revenue (illustrative)", fmt_bn(pc_revenue_bn))
    c2.metric(f"Keytruda revenue (FY{keytruda_fy_used}{' rolled forward' if kt_rolled else ' input'})", fmt_bn(keytruda_revenue))
    c3.metric("Implied other revenue", fmt_bn(max(0.0, pc_revenue_bn - keytruda_revenue)))
    if kt_rolled:
        st.info(f"The Keytruda input (${keytruda_revenue_input:,.1f}B, FY{int(keytruda_fy)}) was grown forward at "
                f"{pre_cliff_growth:.1f}%/yr to FY{sec_fy}. Replace it with the reported FY{sec_fy} figure when you have it.")
    if sec_revenue_ok and sec_fy != keytruda_fy_used:
        st.warning(f"Fiscal-year mismatch: total revenue is FY{sec_fy} (SEC) but the Keytruda input is FY{keytruda_fy_used}. "
                   "The revenue split is distorted until both refer to the same year. Update the Keytruda revenue and "
                   "fiscal year in the sidebar, or tick the roll-forward option.")
    if keytruda_revenue >= pc_revenue_bn:
        st.warning("Keytruda revenue input is greater than or equal to total company revenue. Check the reporting year and units.")

    scenarios = make_all_paths(pc_revenue_bn, keytruda_revenue)

    st.markdown("#### Scenario narratives and parameters")
    ncols = st.columns(3)
    for col, name in zip(ncols, ("Bull", "Base", "Bear")):
        sp = scn_params[name]
        er = min(0.85, ASSUME["erosion"] * sp["erosion_mult"])
        col.markdown(f"**{name}**")
        col.caption(SCENARIO_NARRATIVES[name])
        lines = [f"Erosion: {er * 100:.0f}%/yr · Existing growth: {ASSUME['non_key_growth'] * 100 + sp['growth_adj']:.1f}%"]
        if rev_source != SRC_NAMED:
            lines.append(f"Generic pipeline x{sp['pipeline_mult']:.1f}")
        if rev_source != SRC_GENERIC:
            pm, km, dl = launch_scn[name]
            lines.append(f"Launch PoS x{pm:.2f} · peak x{km:.2f} · delay {dl}y")
        col.write(" · ".join(lines))
    st.caption(f"Keytruda is split {us_share_pct:.0f}% US (erosion from {int(cliff_start_year)}) and {100 - us_share_pct:.0f}% ex-US "
               f"(erosion from {int(cliff_start_year) + int(exus_delay)}). The US share and the ex-US delay are sidebar inputs.")

    # Counterfactual: Base scenario, only Keytruda changes (keeps growing instead of eroding)
    cf_path = make_path(pc_revenue_bn, keytruda_revenue, "Base", no_cliff=True)
    chart_paths = pd.concat([scenarios, cf_path.assign(Scenario="No cliff (counterfactual, Base)")], ignore_index=True)
    fig = px.line(chart_paths, x="Year", y="Total revenue", color="Scenario", markers=True,
                  title="Projected total revenue by patent-cliff scenario")
    fig.update_layout(yaxis_title="Revenue ($bn)")
    st.plotly_chart(fig, key="pc_total")
    st.caption(f"The no-cliff line keeps Keytruda growing at {mature_kt_growth:.1f}%/yr from each region's first erosion year and holds the "
               "Base scenario's other-growth and replacement-revenue assumptions unchanged, so the gap to the Base line is the "
               "effect of Keytruda erosion alone.")

    view = st.selectbox("Show revenue composition for", ["Base", "Bull", "Bear"], key="pc_view")
    comp_cols = ["Keytruda", "Existing non-Keytruda", "Generic pipeline", "Named launch assets"]
    view_df = scenarios[scenarios["Scenario"] == view]
    comp_cols = [c for c in comp_cols if view_df[c].abs().sum() > 0 or c in ("Keytruda", "Existing non-Keytruda")]
    comp = view_df[["Year"] + comp_cols].melt("Year", var_name="Component", value_name="Revenue ($bn)")
    st.plotly_chart(px.bar(comp, x="Year", y="Revenue ($bn)", color="Component",
                           title=f"{view} case: what replaces Keytruda revenue"), key="pc_comp")

    if rev_source != SRC_GENERIC and launch_products:
        launch_view = build_launch_revenue(launch_products, forecast_years, base_year, view, launch_scn)
        st.markdown(f"#### Named launch assets: {view} case")
        lcol1, lcol2 = st.columns(2)
        lcol1.plotly_chart(px.bar(launch_view, x="Year", y="Risk-adjusted revenue", color="Product", barmode="stack",
                                  title="Risk-adjusted revenue ($bn)"), key="pc_launch_rev")
        lcol2.plotly_chart(px.bar(launch_view, x="Year", y="Risk-adjusted EBIT", color="Product", barmode="stack",
                                  title="Risk-adjusted EBIT, net of development cost ($bn)"), key="pc_launch_ebit")
        with st.expander("Launch model detail"):
            st.dataframe(launch_view.drop(columns="Scenario").style.format(
                {c: "{:,.2f}" for c in LAUNCH_COLUMNS[3:]}, na_rep="—"), hide_index=True)

    st.dataframe(scenarios.pivot(index="Year", columns="Scenario", values="Total revenue")
                 .style.format("${:,.1f}B", na_rep="—"))
    st.download_button("Download patent-cliff scenarios CSV", scenarios.to_csv(index=False).encode(),
                       "mrk_patent_scenarios.csv", "text/csv")
    st.caption("This is a simplified scenario model, not a company forecast. Scenario multipliers are narrative assumptions, "
               "not evidence-based estimates: replace them with research on biosimilar timing, pricing, market share and "
               "Merck's pipeline. Geography is modelled only through a US / ex-US split with one blended ex-US delay; it does not "
               "model country-specific patents, litigation outcomes, the subcutaneous formulation, or volume/price dynamics.")
    st.caption("A Monte Carlo simulation of these assumptions is at the bottom of this tab.")

# ----------------------------- DCF valuation -----------------------------
with tabs[4], guarded("DCF valuation"):
    st.subheader("Discounted cash flow valuation")
    st.markdown("The DCF is an illustrative FCFF model. Review and replace assumptions with your own researched estimates.")

    # Revenue and EBIT must come from the SAME fiscal year
    row = latest_row(sec_df, ["Revenue", "Operating income"])
    if row is not None:
        rev_bn = row["Revenue"] / 1e9
        op_income_bn = row["Operating income"] / 1e9
    else:
        rev_bn = latest_revenue_bn
        op_income_bn = np.nan
    if not np.isfinite(rev_bn) or rev_bn <= 0:
        rev_bn = 60.0

    # Data-quality banner for the starting EBIT margin
    if row is not None and not sec_quality.empty and row.name in sec_quality.index:
        qrow = sec_quality.loc[row.name]
        reconciled = st.session_state.get(f"recon_ok_{row.name.year}", False)
        st.info(f"Starting EBIT margin source: FY{row.name.year} · {qrow['Operating income source']} · "
                f"filed {qrow['Operating income filed'] if pd.notna(qrow['Operating income filed']) else 'n/a'} · "
                f"reconciled to the 10-K: {'yes' if reconciled else 'no (see Financial statements tab)'}")
        st.caption("This is not true EBIT: the proxy keeps other (income) expense items, and GAAP operating income includes one-off items "
                   "such as acquired in-process R&D charges. If the base year contains large charges, the starting margin is "
                   "understated. Use the add-back below, or override the margin.")
        ipr_tagged = row.get("Acquired IPR&D (tagged)", np.nan)
        if pd.notna(ipr_tagged):
            st.caption(f"Acquired IPR&D tagged in FY{row.name.year}: ${ipr_tagged / 1e9:,.2f}B. Confirm in the 10-K whether the "
                       "tag matches the charge you want to add back.")
    else:
        st.warning("No SEC operating income available; the starting EBIT margin is a placeholder.")

    ebit_addback = st.number_input(
        "Add back to starting EBIT: acquired IPR&D / one-off charges in the base year ($bn)", min_value=0.0, value=0.0, step=0.5,
        help="Adds the amount to the base-year operating income before the starting margin is computed, so the margin is not "
             "depressed by non-recurring charges. Source the amount from the 10-K and leave at 0 if unsure.")
    op_margin_default = (max(0.05, min(0.50, (op_income_bn + ebit_addback) / rev_bn))
                         if np.isfinite(op_income_bn) else 0.25)

    c1, c2, c3 = st.columns(3)
    with c1:
        starting_revenue = st.number_input("Starting revenue ($bn)", min_value=1.0, value=float(round(rev_bn, 2)), step=1.0)
        starting_ebit_margin = st.number_input("Starting blended EBIT margin (%)", min_value=-10.0, max_value=60.0,
                                               value=float(round(op_margin_default * 100, 1)), step=0.5)
    with c2:
        da_pct = st.number_input("D&A / revenue (%)", min_value=0.0, max_value=30.0, value=5.0, step=0.5)
        capex_pct = st.number_input("CapEx / revenue (%)", min_value=0.0, max_value=30.0, value=4.0, step=0.5)
    with c3:
        nwc_pct = st.number_input("NWC investment (% of revenue change)", min_value=-10.0, max_value=50.0, value=10.0, step=1.0,
                                  help="Change in net working capital = this percentage x (revenue this year - revenue last year).")
        dcf_scenario = st.selectbox("Patent-cliff scenario linked to DCF", ["Base", "Bull", "Bear"])

    st.markdown("#### Product-level EBIT margins")
    kt_start = min(float(keytruda_revenue), float(starting_revenue))
    other_start = float(starting_revenue) - kt_start
    m1, m2, m3 = st.columns(3)
    kt_margin_pct = m1.number_input("Keytruda EBIT margin (%)", min_value=-10.0, max_value=95.0, value=60.0, step=1.0,
                                    help="Illustrative. Keytruda is assumed more profitable than the rest of the portfolio.")
    total_ebit_start = starting_revenue * starting_ebit_margin / 100
    implied_other = ((total_ebit_start - kt_start * kt_margin_pct / 100) / other_start * 100) if other_start > 0 else starting_ebit_margin
    implied_other_clipped = float(np.clip(implied_other, -10.0, 60.0))
    m2.metric("Implied other-products margin", f"{implied_other_clipped:.1f}%")
    override = m3.checkbox("Override other-products margin", value=False)
    other_margin_pct = (m3.number_input("Other-products EBIT margin (%)", min_value=-10.0, max_value=60.0,
                                        value=float(round(implied_other_clipped, 1)), step=1.0, key="other_margin_override")
                        if override else implied_other_clipped)
    if implied_other != implied_other_clipped and not override:
        st.warning("The implied other-products margin was clipped to [-10%, 60%]. Adjust the Keytruda margin or override it.")
    st.caption("By default the other-products margin is solved so the starting blended margin equals the margin above. "
               "It applies to the existing portfolio and the generic pipeline. Named launch assets use their own margins and "
               "development costs from the Patent cliff tab. As Keytruda shrinks, the blended margin moves toward the other-products margin.")

    st.markdown("#### Capital structure and discount rate")
    c1, c2, c3, c4 = st.columns(4)

    # ---- Beta: raw regression betas are noisy and method-dependent, so the method is selectable ----
    peer_b = peer_betas(tuple(PEERS))
    peer_vals = [v for v in peer_b.values() if pd.notna(v)]
    beta_options = {
        "Yahoo raw": beta_display,
        "Daily regression (5y)": beta_regression,
        "Monthly regression (5y)": monthly_beta(TICKER),
        "Blume-adjusted (Yahoo)": blume(beta_display),
        "Peer average (PFE, ABBV, BMY)": float(np.mean(peer_vals)) if peer_vals else np.nan,
        "Manual": np.nan,
    }
    beta_method = c1.selectbox("Beta method", list(beta_options), index=3,
                               help="Raw betas for MRK are very low and statistically noisy. The default is Blume-adjusted "
                                    "(0.67 x raw + 0.33). See the beta sensitivity table and the Methodology tab.")
    picked = beta_options[beta_method]
    beta_default = picked if pd.notna(picked) and 0 <= picked <= 4 else 0.80
    beta_used = c1.number_input("Levered beta", min_value=0.0, max_value=4.0,
                                value=float(round(beta_default, 2)), step=0.05,
                                key=f"beta_used_{beta_method}")
    with c1.expander("All beta estimates"):
        beta_table = pd.DataFrame({"Method": list(beta_options.keys()),
                                   "Beta": [v if pd.notna(v) else np.nan for v in beta_options.values()]})
        st.dataframe(beta_table.style.format({"Beta": "{:.2f}"}, na_rep="—"), hide_index=True)

    # These come from the sidebar (re-creating the same widgets here caused duplicate-ID errors).
    rf = float(risk_free_manual)
    erp = float(equity_risk_premium)
    debt_cost = float(cost_of_debt)
    cost_equity_pct = rf + beta_used * erp
    c2.metric("Risk-free rate / ERP", f"{rf:.1f}% / {erp:.1f}%")
    c3.metric("Cost of equity (CAPM)", f"{cost_equity_pct:.2f}%")
    c4.metric("Pre-tax cost of debt", f"{debt_cost:.1f}%")
    st.caption("Risk-free rate, equity risk premium, cost of debt and tax rate are set in the sidebar.")

    default_equity = float(market_cap / 1e9) if pd.notna(market_cap) and market_cap > 0 else 300.0
    td = snap.get("total_debt", np.nan)
    tc = snap.get("total_cash", np.nan)
    sh = snap.get("shares", np.nan)
    default_debt = float(td / 1e9) if pd.notna(td) and td > 0 else 30.0
    default_cash = float(tc / 1e9) if pd.notna(tc) and tc > 0 else 10.0
    default_shares = float(sh / 1e9) if pd.notna(sh) and sh > 0 else 2.5
    c1, c2, c3, c4 = st.columns(4)
    equity_value = c1.number_input("Market value of equity ($bn)", min_value=1.0, value=max(1.0, default_equity), step=5.0)
    debt_value = c2.number_input("Total debt ($bn)", min_value=0.0, value=default_debt, step=1.0)
    cash_value = c3.number_input("Cash & equivalents ($bn)", min_value=0.0, value=default_cash, step=1.0)
    shares_bn = c4.number_input("Shares outstanding (bn)", min_value=0.01, value=default_shares, step=0.05,
                                help="Basic shares from Yahoo when available. Use diluted shares if you have them.")
    with st.expander("Other claims on enterprise value (acquisitions, pensions, leases, minority interests)", expanded=False):
        st.caption("Net debt from Yahoo leaves these out. Enter each from the latest 10-K balance sheet and notes ($bn); "
                   "each entry is deducted from equity value. Leave at 0 if unsure, but note the omission.")
        k1, k2 = st.columns(2)
        acq_cash = k1.number_input(
            "Acquisition cash still to be paid / not yet in the balance sheet ($bn)", min_value=0.0, value=0.0, step=0.5,
            help="If the named launch assets are included in the forecast but their purchase price is not yet reflected in the debt and "
                 "cash above, enter it here. Leave at 0 if the balance sheet already reflects it.")
        pension_deficit = k2.number_input(
            "Unfunded pension & other post-retirement obligations ($bn)", min_value=0.0, value=0.0, step=0.5,
            help="Funded status deficit from the pension note. Consider entering it after tax if you tax-effect it.")
        k3, k4 = st.columns(2)
        lease_liab = k3.number_input(
            "Lease liabilities ($bn)", min_value=0.0, value=0.0, step=0.5,
            help="Under US GAAP, operating-lease cost is already inside EBIT, so deducting operating-lease liabilities as well "
                 "would double count. Enter finance leases here, and operating leases only if you also add the lease cost back to EBIT.")
        minority = k4.number_input("Noncontrolling (minority) interests ($bn)", min_value=0.0, value=0.0, step=0.5)
        extra_claims = float(acq_cash + pension_deficit + lease_liab + minority)
        st.caption(f"Total other claims deducted: ${extra_claims:,.2f}B")
    if pd.isna(market_cap) or pd.isna(td) or pd.isna(tc) or pd.isna(sh):
        st.warning("Some market inputs (market cap, debt, cash or shares) could not be fetched; placeholder defaults are used. Please verify them.")

    tax = tax_rate / 100
    total_cap = equity_value + debt_value

    def wacc_for(t_):
        return ((equity_value / total_cap) * (cost_equity_pct / 100) +
                (debt_value / total_cap) * (debt_cost / 100) * (1 - t_)) if total_cap else np.nan

    wacc = wacc_for(tax)
    g = terminal_growth / 100
    kt_m, other_m = kt_margin_pct / 100, other_margin_pct / 100

    def dcf_for(path, w=None, tg=None, t=None, ktm=None, om=None):
        """
        Run the full DCF for a revenue path. Terminal cash flow depends on g, so it is rebuilt for each call.
        If 'cap terminal growth' is on and final-year revenue growth is below the requested g, g is lowered to that growth rate.
        """
        w_ = wacc if w is None else w
        g_req = g if tg is None else tg
        t_ = tax if t is None else t
        fc = run_dcf(path, starting_revenue, kt_m if ktm is None else ktm, other_m if om is None else om,
                     t_, da_pct / 100, capex_pct / 100, nwc_pct / 100)
        final_g = (fc["Revenue"].iloc[-1] / fc["Revenue"].iloc[-2] - 1) if len(fc) > 1 and fc["Revenue"].iloc[-2] else np.nan
        g_ = g_req
        capped = False
        if cap_terminal and pd.notna(final_g) and final_g < g_req:
            g_, capped = float(final_g), True
        timing = cash_flow_timing(fc["Year"], as_of, mid_year)
        tv_cf = terminal_fcff(fc.iloc[-1], g_, t_, da_pct / 100, capex_pct / 100, nwc_pct / 100, normalize_tv)
        tv_time = max(0.0, float(timing["Years to year-end"].iloc[-1]) - (0.5 if mid_year else 0.0))
        res = discount_fcff(fc["FCFF"].values, w_, g_, debt_value, cash_value, shares_bn, timing, tv_cf, tv_time, extra_claims)
        res["tv_cash_flow"] = tv_cf
        res["g_used"], res["g_capped"], res["final_growth"] = g_, capped, final_g
        if pd.notna(res["tv"]):
            ebitda_last = float(fc["EBIT"].iloc[-1] + fc["D&A"].iloc[-1])
            res["tv_ebitda"] = res["tv"] / ebitda_last if ebitda_last > 0 else np.nan
        fc = pd.concat([fc, timing.drop(columns="Year")], axis=1)
        fc["Discount factor"] = (1 + w_) ** -fc["Discount period"]
        fc["PV of FCFF"] = fc["FCFF"] * fc["Share of year included"] * fc["Discount factor"]
        return fc, res

    horizon_end = pd.Timestamp(base_year + forecast_years, 12, 31)
    if not np.isfinite(wacc) or wacc <= g:
        st.error("WACC must be a valid number greater than the terminal growth rate for the Gordon Growth terminal value.")
    elif horizon_end <= pd.Timestamp(as_of):
        st.error("The forecast horizon ends before the valuation date. Increase the forecast horizon or move the valuation date.")
    else:
        path_sel = make_path(starting_revenue, keytruda_revenue, dcf_scenario)
        forecast, res = dcf_for(path_sel)
        g_used = res["g_used"]
        final_growth = res["final_growth"]

        a, b, c, d = st.columns(4)
        a.metric("WACC", f"{wacc * 100:.2f}%")
        b.metric("Enterprise value", fmt_bn(res["ev"]))
        c.metric("Equity value", fmt_bn(res["eq"]))
        d.metric("Implied value / share", f"${res['per_share']:,.2f}" if pd.notna(res["per_share"]) else "Unavailable")
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Terminal value share of EV", f"{res['tv_pct'] * 100:.0f}%" if pd.notna(res["tv_pct"]) else "—")
        e2.metric("Implied terminal EV / EBITDA", f"{res['tv_ebitda']:.1f}x" if pd.notna(res["tv_ebitda"]) else "—")
        if pd.notna(current_price) and pd.notna(res["per_share"]) and current_price > 0:
            e3.metric("Implied value vs current price", f"{(res['per_share'] / current_price - 1) * 100:+.0f}%")
        e4.metric("Terminal growth used", f"{g_used * 100:.1f}%",
                  delta="capped" if res["g_capped"] else None, delta_color="off")

        show_cols = ["Year", "Revenue", "Keytruda revenue", "Named-asset EBIT", "EBIT", "EBIT margin", "NOPAT", "D&A", "CapEx",
                     "Change in NWC", "FCFF", "Share of year included", "Discount period", "Discount factor", "PV of FCFF"]
        fmt_map = {col: "${:,.2f}B" for col in ["Revenue", "Keytruda revenue", "Named-asset EBIT", "EBIT", "NOPAT", "D&A",
                                                 "CapEx", "Change in NWC", "FCFF", "PV of FCFF"]}
        fmt_map.update({"EBIT margin": "{:.1%}", "Share of year included": "{:.2f}", "Discount period": "{:.2f}",
                        "Discount factor": "{:.4f}"})
        st.dataframe(forecast[show_cols].style.format(fmt_map, na_rep="—"), hide_index=True)
        st.plotly_chart(px.bar(forecast, x="Year", y="FCFF", title="Forecast free cash flow to firm"), key="dcf_fcff")
        st.markdown(esc(f"Terminal cash flow (first year after forecast): **{fmt_bn(res['tv_cash_flow'])}** · "
                        f"Terminal value: **{fmt_bn(res['tv'])}** · Present value of terminal value: **{fmt_bn(res['pv_tv'])}**"))
        st.caption("Cash flows are discounted to the valuation date; only the part of each fiscal year after that date is counted "
                   "(fiscal years end December 31). With a normalized terminal year, the terminal cash flow is rebuilt at the terminal growth "
                   "rate rather than grown from the last forecast year, with CapEx at least D&A and no perpetual working-capital release.")

        if res["g_capped"]:
            st.warning(f"Final-year revenue growth ({final_growth * 100:.1f}%) is below the requested terminal growth rate "
                       f"({g * 100:.1f}%), so terminal growth was lowered to {g_used * 100:.1f}%. Positive perpetual growth on a "
                       "business that is still shrinking is not defensible. A longer horizon helps only if revenue stabilizes before the end.")
        elif pd.notna(final_growth) and final_growth < g:
            st.warning(f"Final-year revenue growth ({final_growth * 100:.1f}%) is below the terminal growth rate. The terminal value assumes "
                       "a steady state, but revenue is still declining. Turn on the terminal-growth cap in the sidebar, lengthen the "
                       "horizon or revisit the erosion assumptions.")
        if pd.notna(res["tv_pct"]) and res["tv_pct"] > 0.75:
            st.warning(f"The terminal value is {res['tv_pct'] * 100:.0f}% of enterprise value, so the result depends mostly on the "
                       "terminal assumptions.")

        # ---- Calculation audit ----
        blended_check = ((kt_start * kt_m + other_start * other_m) / starting_revenue) if starting_revenue else np.nan
        recompute_fcff = forecast["NOPAT"] + forecast["D&A"] - forecast["CapEx"] - forecast["Change in NWC"]
        component_sum = path_sel[["Keytruda", "Existing non-Keytruda", "Generic pipeline", "Named launch assets"]].sum(axis=1)
        checks = [
            ("WACC exceeds the terminal growth rate used", wacc > g_used),
            ("FCFF = NOPAT + D&A - CapEx - change in NWC in every year", bool(np.allclose(forecast["FCFF"], recompute_fcff))),
            ("Revenue components sum to total revenue", bool(np.allclose(component_sum, path_sel["Total revenue"]))),
            ("Keytruda = US + ex-US Keytruda in every year",
             bool(np.allclose(path_sel["Keytruda"], path_sel["Keytruda (US)"] + path_sel["Keytruda (ex-US)"]))),
            ("Pipeline column = generic pipeline + named launch assets",
             bool(np.allclose(path_sel["Pipeline / new launches"], path_sel["Generic pipeline"] + path_sel["Named launch assets"]))),
            ("EV = PV of FCFF + PV of terminal value", bool(np.isclose(res["ev"], res["pv_fcff"] + res["pv_tv"]))),
            ("Equity value = EV - debt + cash - other claims (acquisitions, pensions, leases, minorities)",
             bool(np.isclose(res["eq"], res["ev"] - debt_value + cash_value - extra_claims))),
            ("All discount factors are between 0 and 1 for included years",
             bool(((forecast.loc[forecast["Share of year included"] > 0, "Discount factor"] <= 1.0 + 1e-9)).all())),
            ("Starting blended margin reproduces the margin entered above (other-products margin not clipped or overridden)",
             bool(pd.notna(blended_check) and abs(blended_check * 100 - starting_ebit_margin) < 0.05)),
            ("Terminal value is below 75% of enterprise value", bool(pd.notna(res["tv_pct"]) and res["tv_pct"] < 0.75)),
            ("Terminal growth does not exceed final-year revenue growth",
             bool(pd.notna(final_growth) and g_used <= final_growth + 1e-9)),
            ("Terminal cash flow is normalized (CapEx at least D&A, NWC tied to terminal growth)", bool(normalize_tv)),
        ]
        with st.expander("Calculation audit (internal consistency checks)"):
            st.markdown("\n".join(f"- {'✅' if ok else '⚠️'} {label}" for label, ok in checks))
            st.caption("A warning is not necessarily an error: it flags an assumption or input worth reviewing.")

        # ---- Scenario comparison ----
        st.markdown("#### Scenario comparison (same WACC and terminal growth)")
        comp_rows = []
        for name in ("Bull", "Base", "Bear"):
            fc_s, r_s = dcf_for(make_path(starting_revenue, keytruda_revenue, name))
            comp_rows.append({"Scenario": name, "Final-year revenue ($bn)": fc_s["Revenue"].iloc[-1],
                              "Final-year EBIT margin": fc_s["EBIT margin"].iloc[-1],
                              "Terminal growth used": r_s["g_used"],
                              "Enterprise value ($bn)": r_s["ev"], "Equity value ($bn)": r_s["eq"],
                              "Value / share ($)": r_s["per_share"]})
        st.dataframe(pd.DataFrame(comp_rows).style.format(
            {"Final-year revenue ($bn)": "{:,.1f}", "Final-year EBIT margin": "{:.1%}", "Terminal growth used": "{:.1%}",
             "Enterprise value ($bn)": "{:,.1f}", "Equity value ($bn)": "{:,.1f}", "Value / share ($)": "{:,.2f}"},
            na_rep="—"), hide_index=True)

        # ---- Cliff effect and value bridge ----
        use_ps = pd.notna(res["per_share"])
        metric_key, unit_label = ("per_share", "value per share ($)") if use_ps else ("eq", "equity value ($bn)")

        st.markdown(f"#### Cliff effect and value bridge ({unit_label}, {dcf_scenario} case)")
        v_n0 = dcf_for(make_path(starting_revenue, keytruda_revenue, dcf_scenario, no_cliff=True, replacement=False))[1][metric_key]
        v_c0 = dcf_for(make_path(starting_revenue, keytruda_revenue, dcf_scenario, no_cliff=False, replacement=False))[1][metric_key]
        v_n1 = dcf_for(make_path(starting_revenue, keytruda_revenue, dcf_scenario, no_cliff=True, replacement=True))[1][metric_key]
        v_c1 = res[metric_key]

        st.markdown(
            "**Cliff effect (only Keytruda changes):** the same scenario, with the same non-Keytruda growth and the same replacement "
            f"revenue in both runs. The counterfactual keeps Keytruda growing at {mature_kt_growth:.1f}%/yr from each region's "
            f"first erosion year ({int(cliff_start_year)} US, {int(cliff_start_year) + int(exus_delay)} ex-US).")
        k1, k2, k3 = st.columns(3)
        k1.metric("Value with no cliff", f"{v_n1:,.2f}" if pd.notna(v_n1) else "—")
        k2.metric(f"Value in {dcf_scenario} case", f"{v_c1:,.2f}" if pd.notna(v_c1) else "—")
        k3.metric("Cliff effect", f"{v_c1 - v_n1:+,.2f}" if pd.notna(v_c1) and pd.notna(v_n1) else "—")

        st.markdown(
            "**Value bridge from a world with no cliff and no replacement revenue to the selected case.** The split between "
            "'Keytruda loss' and 'replacement offset' depends on which you apply first (taxes, NWC and the margin mix interact), so "
            "both orders are shown. **Order A (used in the chart): Keytruda erosion first, then replacement revenue.** "
            "'Replacement' removes the generic pipeline and the named launch assets together, including their development cost.")
        bridge = pd.DataFrame([
            {"Step": "Order A: Keytruda erosion first", "Keytruda loss": v_c0 - v_n0, "Replacement offset": v_c1 - v_c0},
            {"Step": "Order B: replacement revenue first", "Keytruda loss": v_c1 - v_n1, "Replacement offset": v_n1 - v_n0},
        ])
        bridge["Total change"] = bridge["Keytruda loss"] + bridge["Replacement offset"]
        st.dataframe(bridge.style.format({c: "{:+,.2f}" for c in bridge.columns if c != "Step"}, na_rep="—"), hide_index=True)
        if all(pd.notna(v) for v in (v_n0, v_c0, v_n1, v_c1)):
            st.caption(f"Interaction between the two effects: {(v_c1 - v_c0) - (v_n1 - v_n0):+,.2f}. Both orders sum to the same total "
                       "change; only the attribution differs. Reference values: "
                       f"no cliff / no replacement {v_n0:,.2f}; cliff / no replacement {v_c0:,.2f}; "
                       f"no cliff / replacement {v_n1:,.2f}; cliff / replacement {v_c1:,.2f}.")
            wf = go.Figure(go.Waterfall(
                x=["No cliff, no replacement", "Keytruda loss (Order A)", "Replacement offset (Order A)", "Selected case"],
                measure=["absolute", "relative", "relative", "total"],
                y=[v_n0, v_c0 - v_n0, v_c1 - v_c0, 0]))
            wf.update_layout(title=f"Value bridge, Order A ({unit_label})", showlegend=False)
            st.plotly_chart(wf, key="dcf_bridge")

        # ---- Sensitivity 1: WACC x terminal growth ----
        st.markdown(f"#### Sensitivity: WACC vs terminal growth ({unit_label})")
        wacc_grid = [wacc + d_ for d_ in (-0.02, -0.01, 0.0, 0.01, 0.02)]
        g_grid = [g + d_ for d_ in (-0.005, 0.0, 0.005)]
        s1 = pd.DataFrame(
            [[dcf_for(path_sel, w, tg)[1][metric_key] for tg in g_grid] for w in wacc_grid],
            index=[f"{w * 100:.1f}%" for w in wacc_grid], columns=[f"g = {tg * 100:.1f}%" for tg in g_grid])
        s1.index.name = "WACC"
        st.dataframe(s1.style.format("{:,.2f}", na_rep="—"))
        if res["g_capped"]:
            st.caption("The terminal-growth cap is active, so columns whose requested g exceeds final-year revenue growth all use the capped rate.")

        # ---- Sensitivity 2: Keytruda erosion x non-Keytruda growth ----
        st.markdown(f"#### Sensitivity: Keytruda erosion vs existing non-Keytruda growth ({unit_label}, {dcf_scenario} case)")
        er_grid = [0.10, 0.20, 0.30, 0.40, 0.50]
        ng_grid = [0.01, 0.03, 0.05, 0.07]
        rows2 = []
        for er in er_grid:
            line = []
            for ng in ng_grid:
                p2 = make_path(starting_revenue, keytruda_revenue, dcf_scenario,
                               {**ASSUME, "erosion": er, "non_key_growth": ng})
                line.append(dcf_for(p2)[1][metric_key])
            rows2.append(line)
        s2 = pd.DataFrame(rows2, index=[f"{e * 100:.0f}%" for e in er_grid],
                          columns=[f"growth {n * 100:.0f}%" for n in ng_grid])
        s2.index.name = "Annual erosion"
        st.dataframe(s2.style.format("{:,.2f}", na_rep="—"))
        st.caption("Scenario multipliers still apply on top of these grid values. If the valuation swings widely across a table, "
                   "the conclusion depends heavily on that one assumption.")

        # ---- Sensitivity 3: tax rate ----
        st.markdown(f"#### Sensitivity: tax rate ({unit_label}; WACC is recomputed with each rate)")
        tax_grid = sorted({0.10, 0.15, 0.21, 0.25, round(tax, 4)})
        s3 = pd.DataFrame(
            [[dcf_for(path_sel, wacc_for(t_), None, t_)[1][metric_key] for t_ in tax_grid]],
            index=["Value"], columns=[f"tax {t_ * 100:.0f}%" for t_ in tax_grid])
        st.dataframe(s3.style.format("{:,.2f}", na_rep="—"))
        st.caption("The flat tax rate is a judgment call. Merck's effective rate moves with geographic mix and non-deductible "
                   "acquired-R&D charges, so test a range.")

        # ---- Sensitivity 4: beta ----
        st.markdown(f"#### Sensitivity: beta ({unit_label}; WACC is recomputed with each beta)")

        def wacc_beta(b_):
            ke_ = (rf + b_ * erp) / 100
            return ((equity_value / total_cap) * ke_ +
                    (debt_value / total_cap) * (debt_cost / 100) * (1 - tax)) if total_cap else np.nan

        beta_grid = sorted({0.12, 0.30, 0.50, 0.70, 0.90, round(float(beta_used), 2)})
        s4 = pd.DataFrame(
            [[dcf_for(path_sel, wacc_beta(b_))[1][metric_key] for b_ in beta_grid]],
            index=["Value"], columns=[f"beta {b_:.2f}" for b_ in beta_grid])
        st.dataframe(s4.style.format("{:,.2f}", na_rep="—"))
        st.caption("Raw beta for MRK is very low and statistically noisy. If value changes a lot across this row, the conclusion "
                   "depends on the beta choice. A beta this low would put the cost of equity barely above the risk-free rate.")
    st.caption("This simplified model is sensitive to assumptions. Verify market capitalization, debt, cash, shares outstanding, beta, and all accounting inputs as of a consistent valuation date.")


# ----------------------------- Monte Carlo (patent-cliff side) -----------------------------
# Reuses the existing DCF functions and named-asset pipeline model.
with tabs[3], guarded("Monte Carlo"):
    st.markdown("---")
    st.subheader("Monte Carlo simulation: patent-cliff uncertainty")

    st.markdown(
        "This simulation draws uncertain Keytruda erosion, launch timing, growth, margins, "
        "replacement revenue and WACC. Named Merck pipeline assets are simulated separately: "
        "each asset either succeeds or fails in each draw. The results are distributions, "
        "not forecasts. All distributions and financial assumptions are user-defined."
    )

    _needed = (
        "dcf_for", "starting_revenue", "total_ebit_start",
        "kt_start", "other_start", "override"
    )

    if any(name_ not in globals() for name_ in _needed):
        st.warning(
            "The DCF inputs are not available. The DCF tab may have encountered an error."
        )
    else:
        cy0 = int(cliff_start_year)

        with st.expander("Simulation settings and distributions", expanded=True):
            sa, sb, sc = st.columns(3)

            n_sims = int(sa.number_input(
                "Number of simulations",
                min_value=100,
                max_value=5000,
                value=1000,
                step=100,
                key="mc_n_sims",
                help="More simulations produce smoother percentile estimates."
            ))

            seed = int(sb.number_input(
                "Random seed",
                min_value=0,
                max_value=1_000_000,
                value=42,
                step=1,
                key="mc_seed"
            ))

            rho = float(sc.slider(
                "Correlation: faster erosion goes with weaker replacement",
                -0.9, 0.9, 0.3, 0.1,
                key="mc_rho",
                help=(
                    "Positive correlation means severe Keytruda erosion tends to occur "
                    "alongside weaker replacement growth and pipeline sales."
                )
            ))

            st.markdown(
                "**Keytruda erosion rate (triangular distribution, % per year after the cliff)**"
            )

            ea, eb, ec = st.columns(3)

            e_min = ea.number_input(
                "Minimum (%)",
                min_value=0.0,
                max_value=80.0,
                value=float(round(max(0.0, erosion * 0.4), 1)),
                step=1.0,
                key="mc_e_min"
            )

            e_mode = eb.number_input(
                "Most likely (%)",
                min_value=0.0,
                max_value=80.0,
                value=float(erosion),
                step=1.0,
                key="mc_e_mode"
            )

            e_max = ec.number_input(
                "Maximum (%)",
                min_value=0.0,
                max_value=80.0,
                value=float(round(min(80.0, erosion * 2.0), 1)),
                step=1.0,
                key="mc_e_max"
            )

            st.markdown(
                f"**First US erosion year: {cy0}, {cy0 + 1}, or {cy0 + 2}**"
            )

            ya, yb, yc = st.columns(3)

            p_y0 = ya.number_input(
                f"{cy0} (%)", 0.0, 100.0, 50.0, 5.0, key="mc_p_y0"
            )
            p_y1 = yb.number_input(
                f"{cy0 + 1} (%)", 0.0, 100.0, 30.0, 5.0, key="mc_p_y1"
            )
            p_y2 = yc.number_input(
                f"{cy0 + 2} (%)", 0.0, 100.0, 20.0, 5.0, key="mc_p_y2"
            )

            st.markdown(
                "**Other uncertain inputs (normal distributions centered on current assumptions)**"
            )

            ga, gb, gc, gd = st.columns(4)

            sd_nk = ga.number_input(
                "Existing non-Keytruda growth (pts)",
                min_value=0.0, max_value=10.0, value=1.5, step=0.5,
                key="mc_sd_nk"
            )

            sd_pre = gb.number_input(
                "Keytruda pre-cliff growth (pts)",
                min_value=0.0, max_value=10.0, value=2.0, step=0.5,
                key="mc_sd_pre"
            )

            sd_ktm = gc.number_input(
                "Keytruda EBIT margin (pts)",
                min_value=0.0, max_value=20.0, value=5.0, step=1.0,
                key="mc_sd_ktm"
            )

            sd_wacc = gd.number_input(
                "WACC (pts)",
                min_value=0.0, max_value=3.0, value=0.5, step=0.25,
                key="mc_sd_wacc"
            )

            st.markdown("**Replacement revenue uncertainty**")

            ra, rb, rc, rd = st.columns(4)

            sigma = ra.number_input(
                "Peak-sales uncertainty (lognormal sigma)",
                min_value=0.0,
                max_value=1.0,
                value=0.30,
                step=0.05,
                key="mc_sigma",
                help=(
                    "Controls uncertainty in generic pipeline and named-asset peak sales. "
                    "The lognormal multipliers are adjusted to have an expected value of 1.0."
                )
            )

            d0 = rb.number_input(
                "Launch on time (%)",
                0.0, 100.0, 60.0, 5.0, key="mc_d0"
            )

            d1 = rc.number_input(
                "Delayed 1 year (%)",
                0.0, 100.0, 30.0, 5.0, key="mc_d1"
            )

            d2 = rd.number_input(
                "Delayed 2 years (%)",
                0.0, 100.0, 10.0, 5.0, key="mc_d2"
            )

            st.caption(
                "MK-1406 and MK-4208 use their individual probability-of-success assumptions "
                "from the named launch-assets table. Each asset has its own success/failure "
                "draw and launch-delay draw. The peak-sales multipliers are uncertain, "
                "but their expected value is 1.0."
            )

            st.caption(
                "Growth draws are bounded to avoid implausibly extreme normal-distribution "
                "outcomes: existing non-Keytruda growth is limited to -20% through +20%, "
                "and pre-cliff Keytruda growth to -20% through +30%. These are model guardrails, "
                "not Merck guidance."
            )

        run_mc = st.button(
            "Run Monte Carlo",
            type="primary",
            key="run_monte_carlo"
        )

        if run_mc:
            probs_year = np.array([p_y0, p_y1, p_y2], dtype=float)
            probs_delay = np.array([d0, d1, d2], dtype=float)

            if not (e_min <= e_mode <= e_max):
                st.error(
                    "Erosion distribution needs minimum <= most likely <= maximum."
                )

            elif probs_year.sum() <= 0 or probs_delay.sum() <= 0:
                st.error(
                    "The erosion-year probabilities and launch-delay probabilities "
                    "must each sum to more than zero."
                )

            else:
                probs_year = probs_year / probs_year.sum()
                probs_delay = probs_delay / probs_delay.sum()

                rng = np.random.default_rng(seed)
                n = n_sims

                # ---------------------------------------------------------
                # 1. Correlated uncertainty factors
                # ---------------------------------------------------------
                z_e = rng.standard_normal(n)

                z_w = (
                    rho * z_e
                    + np.sqrt(1.0 - rho ** 2) * rng.standard_normal(n)
                )

                # ---------------------------------------------------------
                # 2. Triangular Keytruda erosion distribution
                # ---------------------------------------------------------
                lo = e_min / 100
                hi = e_max / 100
                mode_f = e_mode / 100

                if hi - lo > 1e-9:
                    u = np.clip(stats.norm.cdf(z_e), 1e-6, 1 - 1e-6)

                    eros = stats.triang.ppf(
                        u,
                        (mode_f - lo) / (hi - lo),
                        loc=lo,
                        scale=hi - lo
                    )
                else:
                    eros = np.full(n, lo)

                # ---------------------------------------------------------
                # 3. Growth and margin distributions
                # ---------------------------------------------------------
                nk_growth_raw = (
                    ASSUME["non_key_growth"] - z_w * sd_nk / 100
                )

                pre_g_raw = rng.normal(
                    ASSUME["pre_growth"],
                    sd_pre / 100,
                    n
                )

                nk_growth = np.clip(
                    nk_growth_raw, -0.20, 0.20
                )

                pre_g = np.clip(
                    pre_g_raw, -0.20, 0.30
                )

                nk_growth_clipped = (
                    np.abs(nk_growth - nk_growth_raw) > 1e-12
                )

                pre_growth_clipped = (
                    np.abs(pre_g - pre_g_raw) > 1e-12
                )

                ktm_draw = np.clip(
                    rng.normal(kt_m, sd_ktm / 100, n),
                    -0.10,
                    0.95
                )

                kt_margin_at_boundary = (
                    (ktm_draw <= -0.10 + 1e-12)
                    | (ktm_draw >= 0.95 - 1e-12)
                )

                # ---------------------------------------------------------
                # 4. WACC distribution
                # ---------------------------------------------------------
                w_shift = rng.normal(
                    0.0,
                    sd_wacc / 100,
                    n
                )

                wacc_draw = wacc + w_shift

                # ---------------------------------------------------------
                # 5. Mean-one lognormal replacement multipliers
                # ---------------------------------------------------------
                # E[exp(-0.5*sigma^2 - sigma*Z)] = 1.
                # This prevents a systematic upward bias in expected sales.
                with np.errstate(over="ignore", invalid="ignore"):
                    rep_factor = np.exp(
                        -0.5 * sigma ** 2 - sigma * z_w
                    )

                cliff_years = rng.choice(
                    [cy0, cy0 + 1, cy0 + 2],
                    size=n,
                    p=probs_year
                )

                # ---------------------------------------------------------
                # 6. Named Merck pipeline assets
                # ---------------------------------------------------------
                use_named = (
                    rev_source != SRC_GENERIC
                    and len(launch_products) > 0
                )

                P = len(launch_products) if use_named else 0

                if use_named:
                    asset_names = [
                        p["name"] for p in launch_products
                    ]

                    # Individual probability of success for each asset.
                    pos_arr = np.array(
                        [p["pos"] for p in launch_products],
                        dtype=float
                    )

                    success = (
                        rng.random((n, P)) < pos_arr
                    )

                    # Each asset receives its own launch-delay draw.
                    delays = rng.choice(
                        [0, 1, 2],
                        size=(n, P),
                        p=probs_delay
                    )

                    # Asset-specific lognormal uncertainty.
                    # Half of sigma is allocated to the idiosyncratic component.
                    idio_sigma = 0.5 * sigma

                    idio = np.exp(
                        -0.5 * idio_sigma ** 2
                        + idio_sigma * rng.standard_normal((n, P))
                    )

                    # Shared replacement factor x asset-specific factor.
                    peak_mult = rep_factor[:, None] * idio

                else:
                    asset_names = []
                    success = np.zeros((n, 0), dtype=bool)
                    delays = np.zeros((n, 0), dtype=int)
                    peak_mult = np.zeros((n, 0), dtype=float)

                # ---------------------------------------------------------
                # 7. Run every simulated revenue path and DCF
                # ---------------------------------------------------------
                totals = []
                kt_paths = []
                ps_vals = []
                eq_vals = []
                g_used_vals = []
                other_margin_vals = []
                other_margin_outside_range = []

                bar = st.progress(
                    0.0,
                    text="Running simulations..."
                )

                for i in range(n):
                    if use_named:
                        launch_df = realized_launch(
                            launch_products,
                            forecast_years,
                            base_year,
                            success[i],
                            peak_mult[i],
                            delays[i]
                        )
                    else:
                        launch_df = None

                    a_i = {
                        **ASSUME,
                        "erosion": float(eros[i]),
                        "non_key_growth": float(nk_growth[i]),
                        "pre_growth": float(pre_g[i]),
                        "cliff_year": int(cliff_years[i])
                    }

                    sp_i = {
                        "mc": {
                            "erosion_mult": 1.0,
                            "growth_adj": 0.0,
                            "pipeline_mult": float(rep_factor[i])
                        }
                    }

                    path_i = build_path(
                        starting_revenue,
                        keytruda_revenue,
                        forecast_years,
                        base_year,
                        a_i,
                        "mc",
                        sp_i,
                        launch=launch_df,
                        use_generic=(rev_source != SRC_NAMED)
                    )

                    # Preserve the starting blended EBIT margin exactly
                    # when the other-products margin is not overridden.
                    if (not override) and other_start > 0:
                        om_i = (
                            total_ebit_start
                            - kt_start * float(ktm_draw[i])
                        ) / other_start

                        # Do NOT silently clip this margin.
                        # Record if it falls outside the ordinary input range.
                        om_outside = (
                            om_i < -0.10 or om_i > 0.60
                        )
                    else:
                        om_i = None
                        om_outside = False

                    _, r_i = dcf_for(
                        path_i,
                        w=float(wacc_draw[i]),
                        ktm=float(ktm_draw[i]),
                        om=om_i
                    )

                    totals.append(
                        path_i["Total revenue"].to_numpy(dtype=float)
                    )

                    kt_paths.append(
                        path_i["Keytruda"].to_numpy(dtype=float)
                    )

                    ps_vals.append(r_i["per_share"])
                    eq_vals.append(r_i["eq"])
                    g_used_vals.append(r_i["g_used"])

                    other_margin_vals.append(
                        om_i if om_i is not None else np.nan
                    )

                    other_margin_outside_range.append(
                        int(om_outside)
                    )

                    if (i + 1) % 25 == 0 or i + 1 == n:
                        bar.progress(
                            (i + 1) / n,
                            text=f"Running simulations... {i + 1}/{n}"
                        )

                bar.empty()

                # ---------------------------------------------------------
                # 8. Save all simulation inputs and outputs
                # ---------------------------------------------------------
                draws = pd.DataFrame({
                    "Keytruda erosion rate": eros,
                    "First erosion year (US)": cliff_years.astype(float),
                    "Existing non-Keytruda growth": nk_growth,
                    "Keytruda pre-cliff growth": pre_g,
                    "Keytruda EBIT margin": ktm_draw,
                    "WACC shift": w_shift,
                    "WACC drawn": wacc_draw,
                    "Terminal growth used": g_used_vals,
                    "Replacement revenue factor": rep_factor,
                    "Existing growth clipped": nk_growth_clipped.astype(int),
                    "Pre-cliff growth clipped": pre_growth_clipped.astype(int),
                    "Keytruda margin at boundary": kt_margin_at_boundary.astype(int),
                    "Other-products margin draw": other_margin_vals,
                    "Other margin outside -10% to 60%": other_margin_outside_range,
                    "Named launch successes (count)": (
                        success.sum(axis=1).astype(float)
                        if use_named else np.zeros(n)
                    )
                })

                # Add a separate success indicator for each named asset.
                if use_named:
                    for j, asset_name in enumerate(asset_names):
                        draws[f"Success: {asset_name}"] = (
                            success[:, j].astype(int)
                        )

                        draws[f"Launch delay: {asset_name}"] = (
                            delays[:, j].astype(int)
                        )

                ps_series = pd.Series(
                    ps_vals,
                    dtype=float
                )

                eq_series = pd.Series(
                    eq_vals,
                    dtype=float
                )

                st.session_state["mc_results"] = {
                    "draws": draws,
                    "totals": np.asarray(totals, dtype=float),
                    "kt": np.asarray(kt_paths, dtype=float),
                    "years": list(
                        range(
                            base_year + 1,
                            base_year + forecast_years + 1
                        )
                    ),
                    "per_share": ps_series,
                    "equity": eq_series,
                    "n": n,
                    "seed": seed,
                    "use_named": use_named,
                    "asset_names": asset_names,
                    "start_revenue": float(starting_revenue)
                }

        # -------------------------------------------------------------
        # 9. Display results from the latest simulation
        # -------------------------------------------------------------
        mc = st.session_state.get("mc_results")

        if mc is None:
            st.info(
                "Set the distributions above and click Run Monte Carlo."
            )

        else:
            years_mc = mc["years"]

            use_ps_mc = bool(
                mc["per_share"].notna().any()
            )

            vals = (
                mc["per_share"]
                if use_ps_mc
                else mc["equity"]
            )

            val_label = (
                "Value per share ($)"
                if use_ps_mc
                else "Equity value ($bn)"
            )

            ok = vals.notna() & np.isfinite(vals)
            n_bad = int((~ok).sum())
            invalid_pct = n_bad / mc["n"] * 100

            st.caption(
                f"Results of the last run: {mc['n']:,} simulations, "
                f"seed {mc['seed']}. Run the simulation again after "
                "changing assumptions."
            )

            if n_bad:
                st.warning(
                    f"{n_bad:,} of {mc['n']:,} simulations "
                    f"({invalid_pct:.1f}%) produced an invalid DCF valuation. "
                    "These draws are excluded from valuation statistics. "
                    "The usual reason is WACC at or below the terminal growth "
                    "rate used in that draw."
                )

            if invalid_pct > 5:
                st.warning(
                    "More than 5% of simulations are invalid. Review the "
                    "WACC distribution, terminal growth assumption and "
                    "terminal-growth cap before interpreting the results."
                )

            if not ok.any():
                st.error(
                    "No simulation produced a valid valuation. "
                    "Review the DCF settings."
                )

            else:
                v = vals[ok]

                q = v.quantile([
                    0.05, 0.25, 0.50, 0.75, 0.95
                ])

                st.markdown(
                    "#### Distribution of intrinsic value"
                )

                m1, m2, m3, m4 = st.columns(4)

                m1.metric(
                    "Median",
                    f"{q[0.50]:,.2f}"
                )

                m2.metric(
                    "Mean",
                    f"{v.mean():,.2f}"
                )

                m3.metric(
                    "5th to 95th percentile",
                    f"{q[0.05]:,.1f} to {q[0.95]:,.1f}"
                )

                if (
                    use_ps_mc
                    and pd.notna(current_price)
                    and current_price > 0
                ):
                    m4.metric(
                        "Probability value > current price",
                        f"{(v > current_price).mean() * 100:.1f}%"
                    )
                else:
                    m4.metric(
                        "Valid draws",
                        f"{int(ok.sum()):,}"
                    )

                fig_h = px.histogram(
                    v.rename(val_label),
                    x=val_label,
                    nbins=40,
                    title=f"Simulated {val_label.lower()}"
                )

                fig_h.add_vline(
                    x=float(q[0.50]),
                    line_dash="dash",
                    annotation_text="Median"
                )

                if (
                    use_ps_mc
                    and pd.notna(current_price)
                    and current_price > 0
                ):
                    fig_h.add_vline(
                        x=float(current_price),
                        line_color="red",
                        annotation_text="Current price"
                    )

                fig_h.update_layout(
                    yaxis_title="Number of simulations",
                    showlegend=False
                )

                st.plotly_chart(
                    fig_h,
                    key="mc_hist"
                )

                st.dataframe(
                    q.rename(val_label)
                    .rename_axis("Percentile")
                    .to_frame()
                    .rename(
                        index=lambda x: f"{int(x * 100)}th"
                    )
                    .style.format("{:,.2f}")
                )

                # -----------------------------------------------------
                # 10. Revenue fan chart
                # -----------------------------------------------------
                st.markdown("#### Revenue fan chart")

                tot = mc["totals"]
                ktp = mc["kt"]

                pc = np.percentile(
                    tot,
                    [5, 25, 50, 75, 95],
                    axis=0
                )

                det = make_path(
                    starting_revenue,
                    keytruda_revenue,
                    "Base"
                )

                fig_f = go.Figure()

                fig_f.add_trace(go.Scatter(
                    x=years_mc,
                    y=pc[4],
                    line=dict(width=0),
                    showlegend=False,
                    hoverinfo="skip"
                ))

                fig_f.add_trace(go.Scatter(
                    x=years_mc,
                    y=pc[0],
                    fill="tonexty",
                    fillcolor="rgba(99,110,250,0.15)",
                    line=dict(width=0),
                    name="5th to 95th percentile"
                ))

                fig_f.add_trace(go.Scatter(
                    x=years_mc,
                    y=pc[3],
                    line=dict(width=0),
                    showlegend=False,
                    hoverinfo="skip"
                ))

                fig_f.add_trace(go.Scatter(
                    x=years_mc,
                    y=pc[1],
                    fill="tonexty",
                    fillcolor="rgba(99,110,250,0.35)",
                    line=dict(width=0),
                    name="25th to 75th percentile"
                ))

                fig_f.add_trace(go.Scatter(
                    x=years_mc,
                    y=pc[2],
                    mode="lines+markers",
                    name="Simulated median",
                    line=dict(color="rgb(99,110,250)")
                ))

                fig_f.add_trace(go.Scatter(
                    x=det["Year"],
                    y=det["Total revenue"],
                    mode="lines",
                    name="Deterministic Base case",
                    line=dict(color="black", dash="dash")
                ))

                fig_f.update_layout(
                    title="Total revenue: simulated range vs Base scenario",
                    xaxis_title="Year",
                    yaxis_title="Revenue ($bn)"
                )

                st.plotly_chart(
                    fig_f,
                    key="mc_fan"
                )

                # -----------------------------------------------------
                # 11. Final-year revenue metrics
                # -----------------------------------------------------
                final_tot = tot[:, -1]
                final_kt = ktp[:, -1]

                f1, f2, f3 = st.columns(3)

                f1.metric(
                    f"Median total revenue, {years_mc[-1]}",
                    fmt_bn(float(np.median(final_tot)))
                )

                f2.metric(
                    f"Median Keytruda revenue, {years_mc[-1]}",
                    fmt_bn(float(np.median(final_kt)))
                )

                f3.metric(
                    f"Probability {years_mc[-1]} revenue >= starting revenue",
                    f"{(final_tot >= mc['start_revenue']).mean() * 100:.1f}%"
                )

                trough = tot.min(axis=1)

                st.caption(
                    f"Median lowest annual revenue over the horizon: "
                    f"{fmt_bn(float(np.median(trough)))}; "
                    f"5th percentile: {fmt_bn(float(np.percentile(trough, 5)))}. "
                    "This shows how often replacement revenue offsets the Keytruda decline."
                )

                # -----------------------------------------------------
                # 12. Drivers of valuation
                # -----------------------------------------------------
                st.markdown("#### What drives the result")

                dr = mc["draws"].loc[ok.values].copy()

                v_aligned = v.reset_index(drop=True)
                v_aligned.index = dr.index

                rank_corr = (
                    dr.corrwith(
                        v_aligned,
                        method="spearman"
                    )
                    .dropna()
                )

                if not rank_corr.empty:
                    rc_df = (
                        rank_corr
                        .rename("Rank correlation with value")
                        .reset_index()
                        .rename(columns={"index": "Input"})
                    )

                    rc_df = rc_df.reindex(
                        rc_df["Rank correlation with value"]
                        .abs()
                        .sort_values()
                        .index
                    )

                    st.plotly_chart(
                        px.bar(
                            rc_df,
                            x="Rank correlation with value",
                            y="Input",
                            orientation="h",
                            title=(
                                "Spearman rank correlation between "
                                "each input and value"
                            )
                        ),
                        key="mc_drivers"
                    )

                    st.caption(
                        "Positive values mean higher input values are associated "
                        "with higher simulated value; negative values mean the "
                        "opposite. These are associations, not causal estimates."
                    )

                # -----------------------------------------------------
                # 13. Individual named-asset success rates
                # -----------------------------------------------------
                if mc["use_named"]:
                    st.markdown(
                        "#### Named Merck pipeline outcomes"
                    )

                    asset_rows = []

                    for asset_name in mc["asset_names"]:
                        success_col = f"Success: {asset_name}"
                        delay_col = f"Launch delay: {asset_name}"

                        if success_col in mc["draws"]:
                            asset_rows.append({
                                "Asset": asset_name,
                                "Simulated success rate (%)": (
                                    mc["draws"][success_col].mean() * 100
                                ),
                                "Average launch delay (years)": (
                                    mc["draws"][delay_col].mean()
                                )
                            })

                    if asset_rows:
                        st.dataframe(
                            pd.DataFrame(asset_rows).style.format({
                                "Simulated success rate (%)": "{:.1f}%",
                                "Average launch delay (years)": "{:.2f}"
                            }),
                            hide_index=True
                        )

                # -----------------------------------------------------
                # 14. Assumption diagnostics
                # -----------------------------------------------------
                st.markdown(
                    "#### Simulation assumption diagnostics"
                )

                diagnostic_cols = st.columns(4)

                diagnostic_cols[0].metric(
                    "Invalid DCF draws",
                    f"{invalid_pct:.1f}%"
                )

                diagnostic_cols[1].metric(
                    "Existing growth clipped",
                    f"{mc['draws']['Existing growth clipped'].mean() * 100:.1f}%"
                )

                diagnostic_cols[2].metric(
                    "Pre-cliff growth clipped",
                    f"{mc['draws']['Pre-cliff growth clipped'].mean() * 100:.1f}%"
                )

                diagnostic_cols[3].metric(
                    "Other margin outside -10% to 60%",
                    f"{mc['draws']['Other margin outside -10% to 60%'].mean() * 100:.1f}%"
                )

                st.caption(
                    "A high clipping percentage means the assumed distributions "
                    "frequently reach the model's guardrails. Review those inputs "
                    "rather than treating the clipped distribution as an unrestricted normal distribution."
                )

            # ---------------------------------------------------------
            # 15. Export every simulation
            # ---------------------------------------------------------
            export = mc["draws"].copy()

            export["Value per share ($)"] = (
                mc["per_share"].values
            )

            export["Equity value ($bn)"] = (
                mc["equity"].values
            )

            export[f"Total revenue {years_mc[-1]} ($bn)"] = (
                mc["totals"][:, -1]
            )

            st.download_button(
                "Download simulation draws and results CSV",
                export.to_csv(index=False).encode(),
                "mrk_monte_carlo.csv",
                "text/csv"
            )

            st.caption(
                "Limitations: the distributions are assumptions, not company guidance. "
                "A successful pipeline asset is assumed to reach the market after its "
                "simulated launch delay; a failed asset earns no revenue. Development "
                "cost is still incurred until the delayed launch year, even if the asset "
                "fails. D&A, CapEx, NWC, tax, debt, cash and other claims remain based "
                "on the DCF-tab assumptions. The model does not separately forecast "
                "the acquisition purchase prices as future cash outflows. Do not deduct "
                "an acquisition payment again in other claims if it has already been paid "
                "and is reflected in the balance sheet. Only include unpaid acquisition "
                "obligations that are not already reflected in debt or cash. "
                "This is a scenario model, not a forecast or investment advice."
            )


# ----------------------------- Peer comparison -----------------------------
with tabs[5], guarded("Peer comparison"):
    st.subheader("Pharmaceutical peer comparison")
    peer_rows, peer_errors = [], []

    with st.expander("Forward EPS estimates (optional: enter next-year consensus EPS)"):
        _syms = [TICKER] + PEERS
        _cols = st.columns(len(_syms))
        manual_eps = {}
        for _c, _sym in zip(_cols, _syms):
            manual_eps[_sym] = _c.number_input(f"{_sym} EPS ($)", min_value=0.0, value=0.0,
                                               step=0.1, key=f"feps_{_sym}")

    for sym in [TICKER] + PEERS:
        s, err = yahoo_snapshot(sym)
        if err:
            peer_errors.append(err)
        fb = fundamentals_fallback(sym, s.get("last_price", np.nan), s.get("market_cap", np.nan))

        def pick(key, s=s, fb=fb):
            v = s.get(key, np.nan)
            return v if pd.notna(v) else fb[key]

        # Forward P/E: user-entered EPS overrides the automatic value
        fwd_pe = pick("forward_pe")
        eps_in = manual_eps.get(sym, 0.0)
        px_now = s.get("last_price", np.nan)
        if eps_in > 0 and pd.notna(px_now):
            fwd_pe = px_now / eps_in

        beta_val = s.get("beta", np.nan)
        if pd.isna(beta_val):
            beta_val = annualize_beta(sym)   # 5y regression vs S&P 500

        mcap = s.get("market_cap", np.nan)
        peer_rows.append({
            "Ticker": sym,
            "Company": s.get("short_name") if s.get("short_name") not in (None, sym) else PEER_NAMES.get(sym, sym),
            "Market cap ($bn)": mcap / 1e9 if pd.notna(mcap) else np.nan,
            "Trailing P/E": pick("trailing_pe"),
            "Forward P/E": fwd_pe,
            "Price / Sales": pick("price_to_sales"),
            "Dividend yield (%)": s.get("dividend_yield_pct", np.nan),
            "Beta": beta_val,
        })

    peer_df = pd.DataFrame(peer_rows)
    num_cols = [c for c in peer_df.columns if c not in ("Ticker", "Company")]
    peer_df[num_cols] = peer_df[num_cols].apply(pd.to_numeric, errors="coerce")

    # Turn every cell into text so no "None"/"nan" can ever appear
    formats = {"Market cap ($bn)": "${:,.1f}", "Trailing P/E": "{:.1f}x", "Forward P/E": "{:.1f}x",
               "Price / Sales": "{:.1f}x", "Dividend yield (%)": "{:.2f}%", "Beta": "{:.2f}"}
    shown = peer_df.copy()
    for col, f in formats.items():
        shown[col] = peer_df[col].apply(lambda v, f=f: "—" if pd.isna(v) else f.format(v))
    st.dataframe(shown, hide_index=True)

    if peer_errors:
        st.warning("Some peer data could not be loaded: " + "; ".join(peer_errors))
    st.caption("Peer data are provider-supplied snapshots and may be missing or calculated on different bases. "
               "Forward P/E uses automatic estimates where available, or the EPS you entered above. "
               "'—' means the value could not be retrieved or is not meaningful (e.g. negative earnings). "
               "Confirm comparability before drawing conclusions.")
    st.download_button("Download peer comparison CSV", peer_df.to_csv(index=False).encode(),
                       "mrk_peer_comparison.csv", "text/csv")

# ----------------------------- Methodology -----------------------------
with tabs[6], guarded("Methodology"):
    st.subheader("Methodology, assumptions & limitations")
    st.markdown("""
**Data hierarchy**
1. SEC EDGAR 10-K/10-Q filings for reported financial statements (all candidate XBRL tags are combined; earlier tags take priority and later tags fill gaps).
2. Merck annual reports and earnings releases for product-level sales and management guidance.
3. Yahoo Finance for market prices, dividends, market capitalization, and peer snapshots (with fallbacks: fast_info, balance sheet, dividend history, regression beta).
4. FRED for Treasury yields, rates, and macroeconomic series.

**Core formulas**
- Daily return: `P(t) / P(t-1) - 1`
- Dividend yield: `trailing-12-month dividends / latest price`
- CAPM cost of equity: `Risk-free rate + beta × equity risk premium`
- Beta: raw regression betas depend on return frequency (monthly vs daily), window, benchmark and price series, so providers disagree (for example, about 0.12 from Yahoo's quoted figure vs about 0.2 from a daily regression). Merck's raw beta is very low and its standard error is wide because its correlation with the market is weak. A raw beta this low would give a cost of equity barely above the risk-free rate, which understates the risk of a company facing the Keytruda patent cliff. Beta also captures only market-related risk, not company-specific risk. The model therefore defaults to a Blume-adjusted beta (`0.67 × raw + 0.33`), which pulls estimates toward the market average of 1.0, and lets the user choose the raw Yahoo, daily, monthly, peer-average or manual value. The beta sensitivity table in the DCF tab shows how much the valuation depends on this choice.
- WACC: `E/(D+E) × cost of equity + D/(D+E) × cost of debt × (1-tax rate)`
- EBIT (DCF): `Keytruda revenue × Keytruda margin + (existing + generic pipeline revenue) × other-products margin + named-asset EBIT`
- FCFF: `EBIT × (1-tax) + D&A - CapEx - change in NWC`
- Change in NWC: `NWC percentage × (revenue this year - revenue last year)`
- Discounting: each fiscal year (ending December 31) is discounted to the valuation date; only the part of a year after that date is counted; with mid-year discounting the cash flow is placed half-way through the counted part
- Terminal value: `terminal cash flow / (WACC - terminal growth)`, discounted from the end of the last forecast year (half a year earlier with mid-year discounting)
- Terminal growth cap: if final-year revenue growth is below the chosen terminal growth, terminal growth is lowered to that growth rate (it can be negative), so positive perpetual growth is never applied to a shrinking business
- Normalized terminal cash flow: revenue × (1 + g) at the final-year blended margin, after tax, plus D&A, minus CapEx (at least equal to D&A), minus NWC percentage × (revenue × g), with the NWC investment floored at zero so a perpetual working-capital release is never booked
- Equity value: `Enterprise value - debt + cash - other claims`, where other claims = acquisition cash still to be paid + unfunded pensions + lease liabilities + minority interests (all entered by you; default 0)
- EBIT proxy (when operating income is not reported): `Pre-tax income + interest expense - interest income` (missing interest values are treated as zero in this proxy only). It is not true EBIT because pre-tax income also contains other (income) expense items. An optional add-back for acquired-IPR&D or one-off charges is applied to the base-year operating income before the starting margin is computed.

**Scenario model**
- Revenue is split into Keytruda, the existing non-Keytruda portfolio, a generic pipeline curve and named launch assets. The sidebar selects which replacement-revenue sources are used; using both can double count.
- Keytruda is split into a US part and an ex-US part using the sidebar's US share (a placeholder to be replaced from the 10-K). US erosion starts in the first erosion year; ex-US erosion starts a stated number of years later, because reported ex-US exclusivity (EU, Japan) runs later than the US. Both parts use the same annual erosion rate. One blended delay is used for all ex-US regions, and China (reported 2028) is not modelled separately. Setting the delay to 0 erodes all regions from the same year.
- Bull: slower biosimilar penetration and stronger replacement-product growth. Base: moderate erosion and continued growth elsewhere. Bear: faster biosimilar penetration and weaker replacement growth. These are narratives, not predictions; the multipliers are editable and not evidence-based estimates.
- The Keytruda input and the SEC total revenue must refer to the same fiscal year; the app warns when they differ. An optional stopgap grows the Keytruda input forward to the SEC base year at the pre-erosion Keytruda growth rate.
- The DCF includes a WACC vs terminal-growth table, an erosion vs growth table, a tax-rate table, a beta table, a Bull/Base/Bear comparison and a calculation audit.

**No-cliff counterfactual and value bridge**
- Counterfactual: from each region's first erosion year Keytruda keeps growing at a stated mature rate (sidebar; set it equal to the pre-cliff rate if you prefer). Zero erosion is not a counterfactual because it makes Keytruda flat, not growing. Other-growth, pipeline and launch assumptions are held identical to the compared case, so only Keytruda changes and the scenario multipliers are not mixed into the "cliff effect".
- Cliff effect = value of the selected case minus value of the same case with the counterfactual Keytruda path.
- Bridge: four runs (no cliff / cliff) x (no replacement / replacement). Attribution depends on step order because of tax, NWC and margin-mix interactions, so both orders are shown. Order A (charted): Keytruda erosion first, then replacement revenue. Order B: replacement first, then erosion. The difference between the orders is the interaction term.
- Exclusivity dates: the table in the Patent cliff tab is an unverified checklist. The years shown are widely reported figures, not ones confirmed in this app. Check Merck's 10-K and other disclosures, and use them to set the first erosion year and the ex-US delay.
- A longer horizon helps only if the business stabilizes; check the final-year revenue growth before relying on the terminal value.

**Monte Carlo simulation (Patent cliff tab)**
- Each draw samples: Keytruda erosion (triangular, min / most likely / max), first US erosion year (discrete: the sidebar year and the two years after it, so erosion never starts before the reported 2028 US exclusivity date; ex-US follows with the sidebar delay), existing non-Keytruda growth, Keytruda pre-cliff growth, Keytruda EBIT margin and a WACC shift (normal, centred on the current inputs), and a replacement-revenue factor (lognormal).
- When the Keytruda margin is drawn, the other-products margin is re-solved so the starting blended EBIT margin stays at the DCF-tab value (unless that margin was overridden), so the draw varies Keytruda's profitability rather than the starting profit.
- Correlation: a shared latent factor links erosion severity to replacement weakness through a Gaussian copula, so severe erosion tends to come with weaker non-Keytruda growth, pipeline and launch peak sales. The correlation is an input, not an estimate.
- Named launch assets: each either succeeds or fails in a draw (Bernoulli with its probability of success) instead of being probability-weighted. Peak sales are scaled by the replacement factor and an asset-specific lognormal term, and launch can be delayed 0, 1 or 2 years. A failed asset earns no revenue but still incurs development cost until the delayed launch year, which is conservative.
- Each draw's revenue path is valued with the DCF-tab settings (starting margin split, D&A, CapEx, NWC, tax, net debt and other claims, terminal growth cap). Outputs: distribution and percentiles of value, probability of exceeding the current price, a revenue fan chart against the Base scenario, and Spearman rank correlations showing which inputs drive value.
- The distributions are assumptions, not evidence. The same seed and inputs reproduce the same results.

**Risk-adjusted launch model (named assets)**
- Unrisked revenue = peak sales × peak multiplier × S-curve ramp (smoothstep) from the launch year; the peak is reached in the final year of the "years to peak" window.
- Risk-adjusted revenue = probability of success × scenario multiplier (capped at 100%) × unrisked revenue.
- Risk-adjusted EBIT = risk-adjusted revenue × EBIT margin − development cost. Development cost is spent each year before launch whether or not the drug succeeds, so it is not probability-weighted. The Bear scenario delays launch, which extends the development spend.
- All product inputs are illustrative placeholders until replaced with sourced estimates (record the source in the table).
- If the purchase price of the acquired assets is not yet reflected in the debt and cash inputs, enter it in the DCF tab so it is deducted from equity value.

**Revenue forecast models**
- Target: next quarter's revenue. Quarterly figures come from SEC filings; Q4 is the full-year figure minus the nine-month year-to-date figure.
- Naive baseline: next quarter equals the latest quarter. Seasonal YoY baseline: same quarter last year × (1 + latest YoY growth).
- Neural network (experimental): small MLP predicting log growth versus the same quarter last year, using scale-free features (QoQ and YoY growth, R&D / revenue, net margin, next-quarter seasonality dummies). The log-growth target is standardized. It is an experiment, not the preferred forecast.
- Holt-Winters (damped trend, multiplicative seasonality) and SARIMA(0,1,1)(0,1,1,4) are time-series models; SARIMA is fitted on log revenue. Both require `statsmodels`.
- Each held-out quarter is forecast walk-forward: models are refit on the most recent 32 quarters known at that time. The latest 20% of quarters (at least four) are held out; the actual test dates are shown in the app.

**Data handling**
- Missing values are never filled with zeros, forward-fills or interpolation in the financial tables. Gaps display as "—". Exceptions: the EBIT proxy treats missing interest expense and interest income as zero, the cumulative-return calculation treats the first undefined daily return as zero, and the neural network imputes missing feature values with the training median.
- The data-quality table shows whether operating income came from SEC XBRL or a calculated proxy, the filing date, and lets you compare a year against the 10-K.
- Revenue and EBIT margin in the DCF come from the same fiscal year.

**Important limitations**
- Patent expiration and biosimilar launch dates are legal and commercial uncertainties; verify the specific patents, geographies, and litigation status from primary sources.
- The patent-cliff model is a simplified revenue bridge, not a pharmaceutical product-level forecast. Geography is modelled only through a US / ex-US split with one ex-US delay, and the subcutaneous formulation, price and volume dynamics and litigation are not modelled separately.
- The US share of Keytruda revenue and the ex-US delay are placeholder inputs until sourced.
- The DCF is a teaching model. It should be improved with explicit product/segment forecasts, margin drivers, tax assumptions, and a complete balance-sheet bridge. Pension, lease and minority-interest inputs default to zero and must be filled from the 10-K; diluted shares are also not used by default.
- The tax rate is a flat judgment call; see the tax-rate sensitivity table.
- The beta is a judgment call as well; see the beta sensitivity table. Peer betas are raw daily regressions and are not relevered to Merck's capital structure.
- GAAP operating income can include one-off acquired-R&D charges, which depress the starting margin.
- The forecast comparison uses a small sample and a short test window; treat it as exploratory, not predictive evidence. A simpler seasonal model may be more reliable than the neural network.
- Yahoo Finance data are not guaranteed to be complete or stable. SEC XBRL tags may require manual reconciliation to reported statements.
- Historical stock returns are not forecasts of future returns.
- Do not treat the output as a buy/sell recommendation.
""")
    st.markdown("**Suggested sources:** SEC EDGAR company filings (CIK 0000310158), Merck investor relations, Yahoo Finance, and FRED.")
    st.code("pip install -U streamlit yfinance pandas numpy plotly requests scikit-learn statsmodels jinja2\nstreamlit run app.py",
            language="bash")

# ----------------------------- Revenue Forecast -----------------------------
with tabs[7], guarded("Revenue Forecast"):
    st.subheader("Revenue forecast: Naive, Seasonal YoY, Holt-Winters, SARIMA and Neural Network (exploratory)")
    st.markdown("Compares two baselines (naive and seasonal YoY), Holt-Winters, SARIMA and a small experimental neural network at "
                "predicting **next quarter's revenue** from SEC quarterly filings, using a walk-forward "
                "hold-out of the most recent quarters.")
    if sec_q_df is None or sec_q_df.empty:
        st.warning("SEC quarterly data could not be loaded, so the forecast comparison is unavailable.")
    else:
        try:
            with st.spinner("Fitting models..."):
                metrics_df, predictions_df, next_quarter_df, fc_info = run_ml_forecast(sec_q_df)
        except ValueError as e:
            st.warning(str(e))
        except Exception as e:
            st.error(f"Forecast failed: {type(e).__name__}: {e}")
            st.exception(e)
        else:
            st.info(f"Test period: {fc_info['n_test']} quarters, {fc_info['test_start']} to {fc_info['test_end']} "
                    f"(latest 20% of {fc_info['n_total']} usable quarters, at least four). Each quarter is forecast using only the "
                    f"previous {fc_info['train_window']} quarters known at that time.")
            st.markdown("#### Hold-out accuracy (lower is better; beat both baselines before trusting a model)")
            st.dataframe(styled(metrics_df, {"RMSE ($bn)": "{:.2f}", "MAE ($bn)": "{:.2f}", "MAPE (%)": "{:.1f}",
                                             "R-squared": "{:.2f}", "RMSE vs Seasonal YoY (x)": "{:.2f}"}),
                         hide_index=True)
            st.caption("'RMSE vs Seasonal YoY' below 1.00 means the model beat the seasonal baseline on this test window.")

            actual_df = (predictions_df.drop_duplicates("Target quarter end")
                         [["Target quarter end", "Actual revenue ($bn)"]]
                         .rename(columns={"Actual revenue ($bn)": "Revenue ($bn)"}))
            actual_df["Model"] = "Actual"
            model_options = metrics_df["Model"].tolist()
            shown_models = st.multiselect("Models to plot", model_options, default=model_options)
            if not shown_models:
                st.info("Select at least one model to compare against the actual values.")
            pred_df = predictions_df[predictions_df["Model"].isin(shown_models)].rename(
                columns={"Predicted revenue ($bn)": "Revenue ($bn)"})[
                ["Target quarter end", "Model", "Revenue ($bn)"]]
            chart_df = pd.concat([actual_df[["Target quarter end", "Model", "Revenue ($bn)"]], pred_df],
                                 ignore_index=True)
            st.plotly_chart(px.line(chart_df, x="Target quarter end", y="Revenue ($bn)", color="Model",
                                    markers=True, title="Hold-out quarters: actual vs predicted revenue"),
                            key="ml_forecast_chart")

            with st.expander("Check the quarterly revenue data used (compare with Merck's 10-K/10-Q)"):
                if "Revenue" in sec_q_df.columns:
                    st.dataframe((sec_q_df[["Revenue"]].dropna() / 1e9).tail(16).style.format("${:,.2f}B"))
                else:
                    st.info("No 'Revenue' column found in the quarterly data.")

            st.markdown("#### Next-quarter revenue forecast")
            st.dataframe(styled(next_quarter_df, {"Next-quarter revenue forecast ($bn)": "${:,.2f}B"}), hide_index=True)
            st.download_button("Download hold-out predictions CSV",
                               predictions_df.to_csv(index=False).encode(), "mrk_forecast_predictions.csv", "text/csv")
            st.caption("Small sample, short test window, no hyperparameter tuning. The neural network is an experiment, trained on "
                       "log YoY growth, and is noisy with few quarters; a simpler seasonal model may be more reliable for quarterly "
                       "pharmaceutical revenue. Not investment advice.")

st.markdown("---")
_as_of_txt = as_of.isoformat() if hasattr(as_of, "isoformat") else str(as_of)
st.caption(f"Built for educational use · Valuation date selected: {_as_of_txt} · Data retrieval is subject to provider availability and API terms.")
