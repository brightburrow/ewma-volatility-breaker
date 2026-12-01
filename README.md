# EWMA + Volatility Breaker

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/brightburrow/ewma-volatility-breaker/blob/main/notebooks/reproduce_spy_btc.ipynb)
[![CI](https://github.com/brightburrow/ewma-volatility-breaker/actions/workflows/ci.yml/badge.svg)](https://github.com/brightburrow/ewma-volatility-breaker/actions/workflows/ci.yml)
[![Pine Script](https://img.shields.io/badge/TradingView-Pine%20Script%20v6-2962ff.svg)](pinescript/ewma_volatility_breaker.pine)
[![License: MIT](https://img.shields.io/badge/License-MIT-0f766e.svg)](LICENSE)

An open-source, reproducible trend-following research model from **[Bright Burrow Labs](https://brightburrowlabs.com)** combining a causal moving-average crossover with a three-condition **Volatility Breaker** designed to flatten long exposure during high-volatility downside regimes.

This repository ships:
- **[`pinescript/ewma_volatility_breaker.pine`](pinescript/ewma_volatility_breaker.pine)** — TradingView Pine Script v6 strategy with built-in **`SPY-3`** and **`BTC-1`** presets plus custom mode.
- **[`python/ewma.py`](python/ewma.py)** — Zero-dependency pure-Python reference engine with exact arithmetic parity against the Pine Script strategy.
- **[`notebooks/reproduce_spy_btc.ipynb`](notebooks/reproduce_spy_btc.ipynb)** — One-click Google Colab notebook reproducing equity curves, underwater drawdowns, calendar-year returns, Breaker ON vs OFF ablations, and ±20% parameter plateau heatmaps.
- **[`tests/test_parity.py`](tests/test_parity.py)** — Self-contained unit suite verifying all 9 moving average families, `ta.stdev` parity, breaker cooldown state transitions, and zero-lookahead next-open execution.

---

## Mathematical Specification

All indicators and decisions are strictly causal. Signals are evaluated at bar close $t$, and market orders fill at the **next bar's open** $O_{t+1}$ (zero lookahead).

### 1. Trend Crossover
Given a moving-average family $\mathrm{MA}(\cdot, L)$ (`SMA`, `EMA`, `SMMA/RMA`, `WMA`, `VWMA`, `DEMA`, `HMA`, `Carver EWMA`, or `Carver EWMA Finite`), entry pair $(L_{\text{fast}}, L_{\text{slow}})$, and exit pair $(E_{\text{fast}}, E_{\text{slow}})$ on source $x_t$:

$$
\text{CrossUp}_t \iff \mathrm{MA}_t(x, L_{\text{fast}}) > \mathrm{MA}_t(x, L_{\text{slow}}) \;\land\; \mathrm{MA}_{t-1}(x, L_{\text{fast}}) \le \mathrm{MA}_{t-1}(x, L_{\text{slow}})
$$

$$
\text{CrossDown}_t \iff \mathrm{MA}_t(x, E_{\text{fast}}) < \mathrm{MA}_t(x, E_{\text{slow}}) \;\land\; \mathrm{MA}_{t-1}(x, E_{\text{fast}}) \ge \mathrm{MA}_{t-1}(x, E_{\text{slow}})
$$

### 2. Volatility Breaker & Cooldown State Machine
Let $r_t = C_t / C_{t-1} - 1$ be the 1-bar close-to-close return, $\sigma_{20,t}$ be the 20-bar **population** standard deviation of $r$ (matching TradingView `ta.stdev(r, 20)`), and $F_t = \mathrm{MA}_t(C, L_{\text{filter}})$ be the breaker filter moving average on `close`.

The volatility breaker triggers on bar $t$ when **all three** conditions hold simultaneously:

$$
Z_t \iff \big(C_t < F_t\big) \;\land\; \big(F_t - F_{t-5} < 0\big) \;\land\; \big(\sigma_{20,t} > \theta_{\text{vol}}\big)
$$

A cooldown counter $k_t$ prevents immediate re-entry during chaotic bounce-and-crash sequences:

$$
k_t =
\begin{cases}
B & \text{if } Z_t \text{ is true} \\
\max(0,\; k_{t-1} - 1) & \text{otherwise}
\end{cases}
$$

- **Breaker exit:** If $Z_t$ is true while long, queue a market close for $O_{t+1}$.
- **Long entry:** Allowed only when $\text{CrossUp}_t \land (k_t = 0)$.
- **Exit / reversal:** On $\text{CrossDown}_t$, close any open long (and optionally enter short in `Long and Short` mode).

---

## Published Reference Presets

We publish two contrasting long-only daily presets spanning traditional equities and digital assets:

| Preset | Market (TF) | MA Family | Entry / Exit | Filter | Breaker Vol ($\theta_{\text{vol}}$) | Cooldown ($B$) | Direction |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`SPY-3`** | `SPY` (1D) | `EMA` | `50 / 150` (sym) | `90` | `1.25%` (`0.0125`) | `3` bars | Long Only |
| **`BTC-1`** | `BTCUSDT` (1D) | `DEMA` | `20 / 80` (sym) | `50` | `3.00%` (`0.0300`) | `3` bars | Long Only |

### Empirical Summary (Full-History & Out-of-Sample Studies)

| Preset & Execution Sleeve | Period & Cost Assumptions | Total PnL % | CAGR % | Max DD % | Trades (Win %) | Benchmark (B&H) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`SPY-3` (1× SPY)** | `2000–2026` · total return + FRED `DTB3` T-bills on cash · `0.05%/side` | **+1,200%** | 10.02%/yr | **15.8%** | 14 (79%) | SPY 1×: +715% (8.12%/yr) · 55.2% DD |
| **`SPY-3` (SPY → 2× SSO)** | `2006–2026` (real SSO era) · signals on SPY, traded in SSO + T-bills · `0.10%/side` | **+3,646%** | 19.47%/yr | **30.6%** | 12 (75%) | SPY 1×: +715% (8.12%/yr) · 55.2% DD |
| **`SPY-3` (SPY → 2× SSO)** | `2000–2026` (incl. synthetic 2000–06 SSO) · + T-bills · `0.10%/side` | **+6,057%** | 16.58%/yr | **30.6%** | 14 (79%) | SPY 1×: +715% (8.12%/yr) · 55.2% DD |
| **`BTC-1` (Modern Spot)** | `2018-09-24 – 2026-11-06` · Binance `BTCUSDT` 1D · `0%` fee (Pine parity) | **+4,900.0%** | 61.86%/yr | **39.6%** | 28 (54%, PF 3.69) | BTC Spot: +1,030.9% · 76.6% DD |
| **`BTC-1` (OOS Spot)** | `2020-01-01 – 2026-11-06` · Binance `BTCUSDT` 1D · `0.07%/side` taker | **+2,123.4%** | 57.25%/yr | **40.0%** | 25 (56%, PF 3.60) | BTC Spot: +954.1% · 76.6% DD |
| **`BTC-1` (OOS Perps + Real Funding)** | `2020–2026` untouched OOS · `0.07%` taker · real daily 8h funding · `0%` cash yield | — | **46.2%/yr** | **41.5%** | — | BTC Spot: 36.4%/yr · 76.6% DD |
| **`BTC-1` (Full-History Perps)** | `2013–2026` · Bitstamp+Binance · `0.07%` taker · real 2020–26 funding + `11.6%/yr` pre-2020 | — | **89.9%/yr** | 53.5% *(2014+)* | 51 (53%, Sharpe 1.18) | BTC Spot: 83.6%/yr · 84.9% DD |

**Robustness checks (`BTC-1`):**
- **Parameter plateau:** 89% of 75 surrounding parameter neighbors beat Buy & Hold out-of-sample (`2020–2026`), with a median OOS return of `44.4%/yr` and zero liquidations at both `1×` and `1.5×`.
- **Breaker ablation:** `BTC-1` still outperforms Buy & Hold with the volatility breaker turned completely off (`88.9%/yr` full history, `37.8%/yr` OOS vs `36.4%/yr` B&H). The breaker cuts crash drawdowns without being a crutch for the underlying trend signal.
- **Untouched cross-asset transfer:** Applied unmodified to other major crypto assets (`2020–2026`), the same `BTC-1` parameters beat Buy & Hold on `ETH` (`+35.6%/yr`), `BNB` (`+78.8%/yr`), and `SOL` (`+52.2%/yr`).

---

## Quick Start

### Option 1 — Run Immediately in Google Colab
Click the badge below and choose **Runtime → Run all** to pull fresh daily `SPY`, `SSO`, and `BTC-USD` bars and reproduce equity curves, calendar-year returns, breaker ablations, and ±20% plateau heatmaps:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/brightburrow/ewma-volatility-breaker/blob/main/notebooks/reproduce_spy_btc.ipynb)

### Option 2 — TradingView (Pine Script v6)
1. Open [TradingView Pine Editor](https://www.tradingview.com/).
2. Copy the contents of [`pinescript/ewma_volatility_breaker.pine`](pinescript/ewma_volatility_breaker.pine) and click **Add to chart**.
3. Open a daily (`1D`) chart of `SPY` or `BTCUSDT` and select **`SPY-3`** or **`BTC-1`** in the strategy settings (**Preset** dropdown).
4. Keep **Recalculate → On bar close** (the default) so fills occur at the next bar's open with zero lookahead.

### Option 3 — Local Python Engine (Zero Dependencies)
```python
from python.ewma import PRESETS, backtest

# bars: list of dicts with keys ('time', 'open', 'high', 'low', 'close', 'volume')
result = backtest(bars, PRESETS['SPY-3'], commission_pct=0.05, annual_bars=252.0)
print(
    f"Total PnL: +{result['total_return_pct']:.1f}% | "
    f"CAGR: {result['cagr_pct']:.2f}% | "
    f"Max DD: {result['max_drawdown_pct']:.1f}% | "
    f"Trades: {result['closed_trades']}"
)
```

Run the unit & parity test suite:
```bash
python3 -m unittest discover -s tests -v
```

---

## Caveats & Failure Modes

Disciplined quantitative research requires stating clearly where a model can underperform or break:

1. **Tight breaker timing sensitivity (`SPY-3`):** The `1.25%` daily return stdev threshold on `SPY-3` exits early during moderate volatility clusters (e.g., August 2019 and August 2024). Sitting in cash through the 2020 COVID shock and the 2025 drawdown benefited partly from timing luck; in a V-shaped recovery after a brief vol spike, the strategy can miss the initial rebound while waiting for a fresh `50/150` EMA crossover.
2. **Whipsaw drag in sideways markets:** Like all trend-following systems, crossovers lose money during prolonged range-bound markets (such as 2015–2016 equities or mid-cycle crypto chop).
3. **Leverage & volatility decay (`SSO`):** Trading signals on `SPY` inside a `2×` daily-reset ETF (`SSO`) incurs daily compounding drag and expense ratios (~0.89%/yr) during choppy periods. Realized drawdowns are roughly double the unleveraged sleeve.
4. **Perpetual funding & execution slippage (`BTC-1`):** Perpetual futures incur variable 8-hour funding (historically positive in bull runs), maker/taker fees, and occasional gap slippage on sharp daily opens. TradingView's default Strategy Tester does not model funding or cash T-bill yield.
5. **Data source differences:** Exact historical numbers vary slightly depending on whether bars are dividend-adjusted total return vs price-only, Yahoo Finance `BTC-USD` vs Binance `BTCUSDT` spot vs perpetual index bars, and warmup start dates.

---

## Repository Layout

```text
ewma-volatility-breaker/
├── pinescript/
│   └── ewma_volatility_breaker.pine   # TradingView Pine Script v6 strategy (SPY-3, BTC-1, Custom)
├── python/
│   └── ewma.py                        # Zero-dependency Python reference engine (exact Pine parity)
├── notebooks/
│   └── reproduce_spy_btc.ipynb        # End-to-end Google Colab reproduction & plateau analysis
├── tests/
│   └── test_parity.py                 # Unit tests for all 9 MAs, breaker state machine, zero lookahead
├── .github/workflows/ci.yml           # Automated unit test & notebook validation CI
└── LICENSE                            # MIT License
```

---

## Disclaimer

This repository and its accompanying code, scripts, and notebooks are provided **strictly for open quantitative research and educational reproducibility**. Nothing in this repository constitutes investment, trading, tax, or financial advice, nor a solicitation to buy or sell any financial instrument. Past or backtested performance is not indicative of future results. Use at your own risk.

Published under the [MIT License](LICENSE) by **[Bright Burrow Labs](https://brightburrowlabs.com)**.
