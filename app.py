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
with tabs[6]:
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
- WACC: `E/(D+E) × cost of equity + D/(D+E) × cost of debt × (1-tax rate)`
- FCFF: `EBIT × (1-tax) + D&A - CapEx - change in NWC`
- Terminal value: `FCFF(n+1) / (WACC - terminal growth)`
- Equity value: `Enterprise value - debt + cash`
- EBIT proxy (when operating income is not reported and both values are available): `Pre-tax income + interest expense`

**Revenue forecast models**
- Target: next quarter's revenue. Quarterly figures come from SEC filings; Q4 is the full-year figure minus the nine-month year-to-date figure.
- Seasonal YoY (baseline): same quarter last year × (1 + latest YoY growth).
- Neural network: small MLP predicting log growth versus the same quarter last year, using scale-free features (QoQ and YoY growth, R&D / revenue, net margin, next-quarter seasonality dummies). The log-growth target is standardized.
- Holt-Winters (damped trend, multiplicative seasonality) and SARIMA(0,1,1)(0,1,1,4) are time-series models; SARIMA is fitted on log revenue. Both require `statsmodels`.
- Each held-out quarter is forecast walk-forward: models are refit on the most recent 32 quarters known at that time. The latest 20% of quarters (at least four) are held out.

**Data handling**
- Missing values are never filled with zeros, forward-fills or interpolation in the financial tables. Gaps display as "—". (The neural network imputes missing feature values with the training median.)
- DCF change in NWC is approximated as revenue growth multiplied by the NWC investment percentage; it is not calculated as the full NWC balance.
- Revenue and EBIT margin in the DCF come from the same fiscal year. Current Yahoo market data are not historical as of the selected valuation date.

**Important limitations**
- Patent expiration and biosimilar launch dates are legal and commercial uncertainties; verify the specific patents, geographies, and litigation status from primary sources.
- The patent-cliff model is a simplified revenue bridge, not a pharmaceutical product-level forecast.
- The DCF is a teaching model. It should be improved with explicit product/segment forecasts, margin drivers, tax assumptions, and a consistent balance-sheet bridge.
- The forecast comparison uses a small sample and a short test window; treat it as exploratory, not predictive evidence.
- Yahoo Finance data are not guaranteed to be complete or stable. SEC XBRL tags may require manual reconciliation to reported statements.
- Historical stock returns are not forecasts of future returns.
- Do not treat the output as a buy/sell recommendation.
""")
    st.markdown("**Suggested sources:** SEC EDGAR company filings (CIK 0000310158), Merck investor relations, Yahoo Finance, and FRED.")
    st.code("pip install -U streamlit yfinance pandas numpy plotly requests scikit-learn statsmodels\nstreamlit run app.py",
            language="bash")

# ----------------------------- Revenue Forecast -----------------------------
with tabs[7]:
    st.subheader("Revenue forecast: Holt-Winters, Seasonal YoY, SARIMA and Neural Network (exploratory)")
    st.markdown("Compares Holt-Winters (Holt), a seasonal YoY baseline, SARIMA and a small neural network at "
                "predicting **next quarter's revenue** from SEC quarterly filings, using a walk-forward "
                "hold-out of the most recent quarters.")
    if sec_q_df.empty:
        st.warning("SEC quarterly data could not be loaded, so the forecast comparison is unavailable.")
    else:
        try:
            with st.spinner("Fitting models..."):
                metrics_df, predictions_df, next_quarter_df = run_ml_forecast(sec_q_df)
        except ValueError as e:
            st.warning(str(e))
        except Exception as e:
            st.error(f"Forecast failed: {e}")
        else:
            st.markdown("#### Hold-out accuracy (lower is better; Seasonal YoY is the benchmark to beat)")
            st.dataframe(metrics_df.style.format(
                {"RMSE ($bn)": "{:.2f}", "MAE ($bn)": "{:.2f}", "MAPE (%)": "{:.1f}", "R-squared": "{:.2f}"}, na_rep="—"),
                hide_index=True)

            actual_df = (predictions_df.drop_duplicates("Target quarter end")
                         [["Target quarter end", "Actual revenue ($bn)"]]
                         .rename(columns={"Actual revenue ($bn)": "Revenue ($bn)"}))
            actual_df["Model"] = "Actual"
            model_options = metrics_df["Model"].tolist()
            shown_models = st.multiselect("Models to plot", model_options, default=model_options)
            pred_df = predictions_df[predictions_df["Model"].isin(shown_models)].rename(
                columns={"Predicted revenue ($bn)": "Revenue ($bn)"})[
                ["Target quarter end", "Model", "Revenue ($bn)"]]
            chart_df = pd.concat([actual_df[["Target quarter end", "Model", "Revenue ($bn)"]], pred_df],
                                 ignore_index=True)
            st.plotly_chart(px.line(chart_df, x="Target quarter end", y="Revenue ($bn)", color="Model",
                                    markers=True, title="Hold-out quarters: actual vs predicted revenue"),
                            key="ml_forecast_chart")

            with st.expander("Check the quarterly revenue data used (compare with Merck's 10-K/10-Q)"):
                st.dataframe((sec_q_df[["Revenue"]].dropna() / 1e9).tail(16).style.format("${:,.2f}B"))

            st.markdown("#### Next-quarter revenue forecast")
            st.dataframe(next_quarter_df.style.format({"Next-quarter revenue forecast ($bn)": "${:,.2f}B"}),
                         hide_index=True)
            st.download_button("Download hold-out predictions CSV",
                               predictions_df.to_csv(index=False).encode(), "mrk_forecast_predictions.csv", "text/csv")
            st.caption("Small sample, short test window, no hyperparameter tuning. The neural network is trained on "
                       "log YoY growth and is noisy with few quarters. Not investment advice.")

st.markdown("---")
st.caption(f"Built for educational use · Forecast anchor date: {as_of.isoformat()} · Market quote is current; data retrieval is subject to provider availability and API terms.")
