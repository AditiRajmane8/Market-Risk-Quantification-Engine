# Market-Risk-Quantification-Engine

# Market Risk Quantification Engine | Value at Risk (VaR) Framework | Basel III IMA | Python

> **Multi-method VaR system implementing Parametric, Historical Simulation, and Monte Carlo estimation with Basel III Internal Models Approach capital calculation, statistical backtesting (Kupiec & Christoffersen), and a production-grade risk dashboard — built for a $5M multi-asset portfolio spanning Equities, Fixed Income, and FX.**

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-013243)](https://numpy.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.0%2B-150458)](https://pandas.pydata.org/)
[![SciPy](https://img.shields.io/badge/SciPy-1.10%2B-8CAAE6)](https://scipy.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-3.7%2B-11557C)](https://matplotlib.org/)
[![Yahoo Finance](https://img.shields.io/badge/Data-Yahoo%20Finance-purple)](https://finance.yahoo.com/)

---

## Executive Summary

### Business Problem

Financial institutions and asset managers face a fundamental regulatory and operational challenge: **quantifying potential losses from adverse market movements**. Under Basel III, banks using internal models must calculate and hold regulatory capital against market risk — and must prove their models are statistically valid through formal backtesting. A model that fails backtesting triggers an immediate capital add-on of up to 33% and regulatory scrutiny. At the same time, overly conservative models tie up capital unnecessarily, reducing the firm's return on equity.

The core tension: *how do you build a VaR model that is accurate enough to pass regulatory scrutiny, conservative enough to genuinely protect against tail risk, and transparent enough that risk committees and traders can trust and act on it?*

### Solution

This project delivers a **complete, production-style market risk quantification framework** that addresses all three dimensions. It implements three independent VaR methodologies — Parametric (Variance-Covariance), Historical Simulation, and Monte Carlo — across a diversified multi-asset portfolio, then validates model accuracy through two formal statistical hypothesis tests. The Basel III Internal Models Approach capital calculation is implemented in full, including the rolling VaR engine, traffic-light exception framework, and capital charge formula.

### Numerical Impact

| Metric | Value |
|---|---|
| Portfolio Under Analysis | $5,000,000 |
| 99% 1-Day VaR (recommended — Historical) | **$66,389** |
| 99% CVaR / Expected Shortfall | **$70,947** |
| 10-Day Basel VaR | $231,947 |
| Regulatory Capital Required | **$707,974 (14.2% of portfolio)** |
| Basel Traffic-Light Zone | 🟢 GREEN — minimum multiplier mc = 3.00 |
| All 3 models pass backtesting | ✅ Kupiec ✓ Christoffersen ✓ |

### Next Steps

- **GARCH volatility modelling** to dynamically adjust VaR during stress episodes — directly addresses the exception clustering identified in backtesting
- **Expected Shortfall at 97.5%** to align with the Basel IV / FRTB regulatory standard that supersedes 99% VaR
- **Stressed VaR** using a defined historical crisis window (e.g. GFC 2008–2009, COVID March 2020) as required under Basel 2.5
- **Incremental VaR and Specific Risk** for individual position-level reporting alongside portfolio-level metrics

---

## 1. Business Impact

Market risk quantification sits at the intersection of three critical business functions: **regulatory compliance, capital efficiency, and trading desk risk limits**. Getting it wrong in any direction has real cost.

**Regulatory compliance:** Basel III requires banks using the Internal Models Approach to maintain a 99% 10-day VaR model, backtest it daily against 250 trading days of P&L, and hold capital equal to at least 3× the 60-day average 10-day VaR. A model with 10 or more backtesting exceptions in a year moves to the RED zone — the multiplier rises to 4×, increasing the capital charge by 33%. On a $5M portfolio this is the difference between holding $707,974 and holding $943,966 in unencumbered capital. Scaled to a $10B trading book, that difference is hundreds of millions of dollars of dead capital.

**Capital efficiency:** The difference between the three methods is not academic — it is money. Parametric VaR at 99% gives $61,914; Historical gives $66,389. If a firm uses Parametric when Historical is more appropriate for a fat-tailed book, it is potentially under-reserving by ~7% on every position. Conversely, using the most conservative method everywhere needlessly inflates the capital base and reduces ROE.

**Trading desk risk limits:** Component VaR — the decomposition of portfolio VaR into individual position contributions — is the direct input to desk-level risk limits. This project shows that equity positions consume 84.6% of the total risk budget despite representing 50% of capital, while USD/JPY has a negative Component VaR (it is a hedge). These numbers are the inputs a risk manager uses to set position limits, rebalance the book, or approve new trades.

---

## 2. Methodology

### Portfolio

| Ticker | Asset | Class | Weight |
|---|---|---|---|
| SPY | S&P 500 ETF | Equity | 25% |
| QQQ | NASDAQ 100 ETF | Equity | 15% |
| EFA | Intl Developed ETF | Equity | 10% |
| TLT | 20Y US Treasury ETF | Fixed Income | 15% |
| LQD | Corp Bond ETF | Fixed Income | 10% |
| EURUSD=X | EUR/USD | FX | 10% |
| GBPUSD=X | GBP/USD | FX | 10% |
| USDJPY=X | USD/JPY | FX | 5% |

Data sourced from **Yahoo Finance** via `yfinance` with `auto_adjust=True`. Lookback: 3 years (~770 trading days).

---

### Method 1 — Parametric VaR (Variance-Covariance)

The Parametric method assumes portfolio returns follow a multivariate Normal distribution. Portfolio variance is computed via the quadratic form of the full covariance matrix:
```
σ²_p = wᵀ · Σ · w
VaR  = z_α × σ_p − μ_p
```

Time scaling uses the Square-Root-of-Time rule: `VaR_T = VaR_1D × √T`.

**Component VaR** decomposes total portfolio risk into per-asset dollar contributions using Euler's homogeneity theorem:
```
Marginal VaR_i  = z × (Σ·w)_i / σ_p
Component VaR_i = w_i × Marginal VaR_i × Portfolio Value
```

A negative Component VaR indicates the asset hedges the portfolio.

**Strengths:** Analytically fast, decomposable, ideal for limit monitoring.  
**Limitations:** Normality assumption underestimates fat-tailed losses. Confirmed here: kurtosis = 11.66 vs Normal = 0.

---

### Method 2 — Historical Simulation

Non-parametric. Sorts all observed portfolio returns and reads the empirical percentile directly:
```python
VaR = -np.percentile(portfolio_returns, (1 - confidence) * 100)
```

No distributional assumption is made. All real market events — including the April 2025 tariff shock (−2.90% single-day loss) — are captured exactly as they occurred.

**Strengths:** Captures fat tails, skewness, volatility clustering, and real crisis events automatically.  
**Limitations:** Bounded by sample history. Events not in the lookback window are invisible to the model.

---

### Method 3 — Monte Carlo Simulation

Generates N = 50,000 correlated daily return scenarios by sampling from the multivariate Normal distribution parameterised by the historical mean vector and covariance matrix:
```python
mc_returns  = np.random.multivariate_normal(mean=μ, cov=Σ, size=50_000)
mc_port_ret = mc_returns @ weights
VaR         = -np.percentile(mc_port_ret, 1)
CVaR        = -mc_port_ret[mc_port_ret < -VaR].mean()
```

Also computes **CVaR / Expected Shortfall** — the average loss beyond the VaR threshold. With N = 50,000 the percentile estimate is stable to within ±$100.

**Strengths:** Extensible to non-Normal distributions, regime switching, and non-linear payoffs (options).  
**Limitations:** Computationally intensive; in this implementation still assumes Normality.

---

### Basel III Internal Models Approach

Rolling 250-day 1-day 99% Parametric VaR is computed for each day in the test window, simulating a daily-updating production risk system. Exception count over the most recent 250 days determines the traffic-light zone and multiplier:

| Exceptions | Zone | Add-on | mc |
|---|---|---|---|
| 0–4 | 🟢 GREEN | 0.00 | 3.00 |
| 5–9 | 🟡 YELLOW | 0.40–0.85 | 3.40–3.85 |
| 10+ | 🔴 RED | 1.00 | 4.00 |

Capital charge formula:
```
Capital_t = max( VaR_10D_t,   mc × (1/60) × Σ VaR_10D_{t-i, i=1..60} )
```

---

### Backtesting — Kupiec POF & Christoffersen CC

**Kupiec Proportion of Failures (POF):**  
Tests whether the observed exception frequency is statistically consistent with the stated confidence level.
```
H₀: exception rate = (1 − confidence) = 1%
LR_POF = −2 ln[ p^x (1−p)^(n−x) / (x/n)^x (1−x/n)^(n−x) ]  ~  χ²(1)
```

Reject at p < 0.05 → model is mis-specified.

**Christoffersen Conditional Coverage (CC):**  
Extends Kupiec by additionally testing that exceptions are independent — not clustered in time. Uses a Markov chain transition matrix:
```
LR_CC = LR_POF + LR_independence  ~  χ²(2)
```

Both tests are applied to rolling out-of-sample VaR estimates across all three methods, using a 250-day estimation window with 519 out-of-sample test days.

---

## 3. Skills & Technical Stack

| Category | Tools & Concepts |
|---|---|
| **Quantitative Finance** | Value at Risk, Expected Shortfall / CVaR, Component VaR, Marginal VaR, Basel III IMA, FRTB awareness, traffic-light framework, regulatory capital |
| **Statistical Methods** | Multivariate Normal distribution, covariance matrix estimation, Cholesky decomposition, likelihood ratio tests, Chi-squared hypothesis testing, Markov chain independence testing, kurtosis / fat-tail analysis |
| **Risk Models** | Parametric VaR, Historical Simulation, Monte Carlo simulation, rolling window estimation, Square-Root-of-Time scaling, GARCH awareness |
| **Python** | NumPy (linear algebra, random sampling), Pandas (time series), SciPy (statistical tests, `norm.ppf`, `chi2.cdf`), Matplotlib (multi-panel dashboards), yfinance (market data) |
| **Software Design** | Modular OOP architecture, separation of concerns, rolling window engines, production-style data pipelines |
| **Financial Data** | Yahoo Finance API, adjusted price handling, multi-asset time series alignment, FX ticker conventions |

---

## 4. Results & Business Recommendations

### VaR Results

| Method | 1-Day VaR (99%) | 10-Day VaR (99%) | 1-Month VaR (99%) |
|---|---|---|---|
| Parametric | $61,914 | $195,788 | $283,724 |
| Historical | **$66,389** | **$209,942** | **$304,145** |
| Monte Carlo | $61,798 | $195,421 | $283,193 |
| CVaR (ES) | $70,947 | — | — |

### Backtesting Results

| Model | Exceptions | Rate | Kupiec | Christoffersen | Clustering |
|---|---|---|---|---|---|
| Parametric | 8/519 | 1.54% |  p=0.25 |  p=0.14 | 9.1× |
| Historical | 6/519 | 1.16% |  p=0.73 |  p=0.14 | 17.1× |
| Monte Carlo | 9/519 | 1.73% |  p=0.13 |  p=0.10 | 7.1× |

### Risk Attribution

| Asset | Class | Weight | Component VaR | % of Total VaR |
|---|---|---|---|---|
| SPY | Equity | 25% | $25,000 | 40.4% |
| QQQ | Equity | 15% | $18,940 | 30.6% |
| EFA | Equity | 10% | $8,392 | 13.6% |
| TLT | Fixed Income | 15% | $6,840 | 11.0% |
| LQD | Fixed Income | 10% | $3,337 | 5.4% |
| EURUSD=X | FX | 10% | $800 | 1.3% |
| GBPUSD=X | FX | 10% | $921 | 1.5% |
| USDJPY=X | FX | 5% | **−$212** | **−0.3% (hedge)** |

### Business Recommendations

**1. Use Historical VaR as the primary reported metric.**  
With portfolio excess kurtosis at 11.66, the Normal distribution materially underestimates tail risk. Historical VaR at $66,389 is 7% higher than Parametric at the 99% level — this gap represents genuine unhedged tail exposure that Parametric silently ignores.

**2. Always report CVaR alongside VaR.**  
The $9,149 gap between 99% VaR ($61,798) and CVaR ($70,947) represents the average severity of losses when the model is breached. VaR is a threshold; CVaR is the consequence of crossing it. Basel IV and FRTB have already made this transition mandatory.

**3. Reduce equity concentration in the risk budget.**  
Equities consume 84.6% of the total VaR budget at 50% of capital weight. A 5% reallocation from SPY to TLT or USD/JPY would materially reduce total portfolio VaR while maintaining similar return potential.

**4. Address exception clustering before scaling to a larger book.**  
All three models show clustering ratios of 7–17×. On a $500M trading book, consecutive exceptions during a stress episode could trigger a zone upgrade, adding tens of millions in capital requirements overnight. Implementing GARCH-based dynamic volatility would directly address this weakness.

---

## 5. Next Steps

**Immediate — Model Enhancement**
- **GARCH(1,1) VaR:** Replace constant σ with GARCH-estimated conditional volatility to directly address the 7–17× exception clustering
- **Student-t Monte Carlo:** Replace the Normal simulation with a Student-t distribution to better reflect the measured kurtosis of 11.66

**Near-Term — Regulatory Alignment**
- **Stressed VaR (SVaR):** Identify the 250-day window of maximum portfolio loss and run a separate VaR calculation over that window. Under Basel 2.5, total capital = VaR + SVaR
- **97.5% Expected Shortfall:** Implement the FRTB-aligned ES metric to replace 99% VaR for forward regulatory compatibility
- **Liquidity Horizon Adjustment:** Apply asset-class-specific scaling under FRTB (equities = 10 days, credit = 20–60 days) to replace the uniform √T rule

**Longer-Term — System Expansion**
- **P&L Attribution:** Break down daily portfolio P&L into risk-factor contributions to identify which driver caused each exception
- **Incremental VaR:** Compute the change in portfolio VaR from adding or removing a single position — the primary tool for pre-trade risk checks on a live trading desk
- **Scenario Analysis & Stress Testing:** Overlay historical stress scenarios (GFC 2008, COVID March 2020) on the current portfolio to estimate losses under defined macro shocks

---



*Built as a demonstration of quantitative risk methodology. Not for use in actual trading or regulatory submissions.*
