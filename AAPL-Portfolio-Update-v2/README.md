# Apple Stock Forecasting & Strategy Backtesting

**Financial analytics · Python · MongoDB · SQLite · Machine learning**

**Research question:** How did Apple stock perform relative to the S&P 500 over the selected period, and how effectively can statistical and machine learning models predict short-term price movements?

This April 2025 project combines financial data collection, database storage, exploratory analysis, return prediction and a historical trading-strategy test.

[Original Python notebook](notebooks/aapl_strategy_backtesting.ipynb) · [Saved financial data](data/stock_comparison_df.csv)

## Market comparison

The saved CSV contains 44 price and return records: 22 for Apple (AAPL) and 22 for the SPDR S&P 500 ETF (SPY), covering March 19–April 17, 2025. Both assets declined over that period.

| Metric | AAPL | SPY |
|---|---:|---:|
| Closing-price change, first to last CSV date | −8.48% | −6.90% |
| Daily-return standard deviation | 4.83% | 3.16% |
| Closing-price index on last date (start = 100) | 91.52 | 93.10 |

![Indexed Apple and SPY closing prices](market-comparison.png)

Apple's daily returns were more variable than SPY's during this sample. The daily returns had a correlation of 0.953, indicating that the assets generally moved together over this short period. Apple rose 15.33% on April 9 and fell 9.25% on April 3. These observations describe the selected period; they are not evidence of a long-term risk or return advantage.

### Original price and trend analysis

The notebook used a separate March 17–April 16 price series to illustrate Apple's closing price and its five-day moving average. The moving average smooths daily changes and follows the overall decline during this period. It is a descriptive trend indicator, not a price forecast.

![Original Apple closing-price chart](original-apple-close.png)

![Original closing price and five-day moving average](original-five-day-sma.png)

### Daily returns and cumulative growth

![Original daily return comparison](original-daily-returns.png)

The original daily-return chart shows that the two assets often moved in the same direction, with larger swings in Apple. The SQLite-based cumulative-growth chart covers March 25–April 21, a different window from the saved CSV.

![Original cumulative growth of Apple and SPY](original-cumulative-growth.png)

### Correlation analysis

![Fully annotated Apple price and volume correlations](apple-correlation-annotated.png)

In the saved CSV, Apple's closing price was positively correlated with the opening, high and low prices (0.87–0.97) and negatively correlated with trading volume (−0.73). These are associations within the selected sample, not evidence that changes in one variable caused changes in another. The original notebook heatmap is [preserved here](original-correlation-heatmap.png); the fully annotated version above was calculated from the saved CSV, which covers a slightly different window.

### Shapiro–Wilk normality test

The earlier project README included Shapiro–Wilk, but the original notebook does not contain the saved test output. The following supplementary check was rerun on the daily percentage returns in the repository CSV.

| Asset | Observations | W statistic | p-value |
|---|---:|---:|---:|
| AAPL | 22 | 0.8683 | 0.00728 |
| SPY | 22 | 0.8172 | 0.00094 |

At the 5% significance level, both p-values are below 0.05, so the data provide evidence against normally distributed returns in this sample. The small sample and possible dependence between daily returns limit the interpretation; this does not establish the long-run distribution.

![Normal Q–Q plots of Apple and SPY daily returns](return-normality-qq.png)

[Python script for reproducible supplementary checks](normality_check.py).

## Data pipeline and methods

- Retrieved historical prices and trading volumes with yfinance.
- Stored raw records in MongoDB and prepared financial return data in SQLite.
- Explored daily returns, volatility, correlations and a five-day simple moving average.
- Created lagged AAPL and SPY returns and a five-day SPY volatility feature.
- Tested linear and random forest regression, a random forest classifier, and an illustrative ARIMA(5,1,0) forecast.

## Return prediction

The original notebook preserved the time order of the data in its 80/20 split. Its saved model outputs show:

| Model | Test R² | Test MSE | Directional accuracy |
|---|---:|---:|---:|
| Linear Regression | −27.2980 | 0.013489 | 33.33% (1/3) |
| Random Forest Regression | −0.1210 | 0.000534 | 66.67% (2/3) |
| Random Forest Classifier | — | — | 66.67% (2/3) |

MSE is calculated using returns in decimal form. Random forest regression reduced the error, but both regression models performed worse in squared-error terms than a test-mean benchmark. The classifier correctly predicted two directions out of three. This sample is far too small to assess predictive reliability.

### Random forest feature importance

![Original random forest classifier feature importance](original-feature-importance.png)

The saved classifier ranked five-day SPY volatility highest, followed by the one-day SPY lag, five-day Apple lag and one-day Apple lag. Feature importance describes the fitted model; it does not prove causation or a reliable forecast. In particular, the original rolling volatility feature includes same-day information, which could make the model appear more predictive than it would be in practice.

## Historical strategy comparison

The classifier generated a long-or-cash strategy: hold Apple when the model predicted an increase; otherwise record zero market return. The original notebook reported −0.57% strategy return and −13.04% buy-and-hold return, but the two cumulative calculations covered different periods.

The December 2026 data review reconstructed a like-for-like three-day comparison using the original saved daily returns, strategy output and reported Sharpe ratios. The three returns match April 16, April 17 and April 21 in the notebook's saved data table; the repository CSV ends earlier, so they are not a new model run on that CSV.

| Test session | AAPL daily return | Strategy daily return |
|---|---:|---:|
| Apr 16, 2025 | −3.8933% | 0.0000% |
| Apr 17, 2025 | +1.3950% | +1.3950% |
| Apr 21, 2025 | −1.9393% | −1.9393% |
| **Compounded total** | **−4.44%** | **−0.57%** |

![Matched three-day strategy and buy-and-hold returns](matched-backtest.png)

The strategy lost 0.57%, while holding Apple through the same three days lost 4.44%. The difference was 3.87 percentage points. The smaller loss is an observation from this historical exercise, not evidence of a repeatable trading advantage.

The [original strategy chart](original-backtest-unmatched.png) is retained for reference, but it compares unequal date windows. The matched chart above is the appropriate comparison.

The notebook's annualized Sharpe ratios were −1.72 for the strategy and −8.78 for buy and hold (zero risk-free rate). Annualizing only three daily returns makes these values unstable; they are not reliable estimates of long-run performance.

## ARIMA forecast

The notebook fitted ARIMA(5,1,0) using 21 closing prices and generated five forecast values, from approximately $208.99 to $203.45. The forecast was not evaluated against subsequent observed closing prices. Since the original date index lacked a trading-session frequency, these are forecast steps rather than validated trading dates.

![Original ARIMA historical price series](original-arima-history.png)

![Original ARIMA five-step forecast](original-arima-forecast.png)

The saved ARIMA summary reported AIC = 156.517 and BIC = 162.492. None of its five autoregressive coefficients was statistically significant at the 5% level. The residual Ljung–Box p-value (0.94) and Jarque–Bera p-value (0.77) did not show evidence of lag-one autocorrelation or non-normal residuals, respectively; the heteroskedasticity test (p = 0.04) suggested changing residual variance. With only 21 observations, these checks have limited power. Residual normality and daily-return normality are separate questions.

The historical series and forecast are preserved as shown in the notebook; the forecast dates were constructed using calendar days rather than confirmed trading sessions.

## What I would improve next

- Use longer historical periods that include different market conditions and carry out a rolling or walk-forward evaluation.
- Shift the rolling SPY volatility feature by one day so that all features are available before the day being predicted.
- Compare all strategies over the same dates, including transaction costs and a cash benchmark.
- Evaluate the ARIMA forecast against held-out trading-session prices and a simple persistence forecast.

The original same-day SPY volatility feature may introduce look-ahead bias, and some later notebook captions mislabel the AAPL-versus-SPY comparison as a model backtest. These limitations prevent the existing results from supporting an investment decision.

## Tools

Python · pandas · matplotlib · seaborn · scikit-learn · statsmodels · SciPy (supplementary checks) · yfinance · MongoDB · SQLite · Jupyter Notebook

## Reproducibility

The original notebook uses a local MongoDB server, a SQLite database and live one-month data queries, so rerunning it today may not reproduce the saved results. The included CSV covers a different date window than some notebook outputs. The indexed market comparison, fully annotated heatmap and normality checks use the saved CSV. Original notebook figures are retained as saved outputs; model scores and the matched-period historical strategy reconstruction use the notebook's saved outputs. Run the supplementary checks from the repository using `python normality_check.py` with pandas, SciPy and matplotlib installed.

**December 2026 portfolio update:** The original project was completed in 2025. AI assistance was used during the portfolio review to verify saved outputs, reconstruct the matched-period comparison, rerun the normality check, improve charts and documentation. The original notebook and data remain unchanged.

