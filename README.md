# EWMA + Volatility Breaker

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/brightburrow/ewma-volatility-breaker/blob/main/notebooks/reproduce_spy_btc.ipynb)
[![CI](https://github.com/brightburrow/ewma-volatility-breaker/actions/workflows/ci.yml/badge.svg)](https://github.com/brightburrow/ewma-volatility-breaker/actions/workflows/ci.yml)
[![Pine Script](https://img.shields.io/badge/TradingView-Pine%20Script%20v6-2962ff.svg)](pinescript/ewma_volatility_breaker.pine)
[![License: MIT](https://img.shields.io/badge/License-MIT-0f766e.svg)](LICENSE)

A trend-following research model from **[Bright Burrow Labs](https://brightburrowlabs.com)**. A moving-average crossover decides entries and exits. A **Volatility Breaker** moves to cash when price is below a falling filter average *and* daily volatility is high.

**Headline (in-sample, see the [selection disclosure](#presets-and-selection-disclosure)):** on SPY from 1994 to November 2026, the `SPY-3` preset returned about the same as buy-and-hold (10.6% vs 10.7% a year) with a third of the worst drawdown (18% vs 55%). On BTC since 2015, `BTC-1` returned 73% a year vs 55% for buy-and-hold, with a 57% max drawdown vs 83%. Both presets were picked after looking at this history, so out-of-sample tracking only starts on 30 November 2026.

Everything is open: a zero-dependency Python package, a TradingView Pine Script v6 strategy, and a script and Colab notebook that rebuild every table and chart below from public Yahoo Finance data.

> **About the name:** "EWMA" refers to the exponentially weighted moving-average family the project started from. The engine supports nine MA families; the two published presets use EMA (`SPY-3`) and DEMA (`BTC-1`).

![EWMA + Volatility Breaker equity and drawdown curves](docs/equity_curves.png)

**Contents:** [Quick start](#quick-start) · [How it works](#how-it-works) · [Presets](#presets-and-selection-disclosure) · [Results](#results) · [Caveats](#caveats-and-failure-modes) · [What's in the repo](#whats-in-the-repo)

---

## Quick Start

### Option 1: Google Colab
Open the notebook and choose **Runtime → Run all**. You can also read the committed, already-executed notebook directly on GitHub.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/brightburrow/ewma-volatility-breaker/blob/main/notebooks/reproduce_spy_btc.ipynb)

### Option 2: TradingView (Pine Script v6)
1. Open the [TradingView](https://www.tradingview.com/) Pine Editor and create a new strategy.
2. Replace its contents with [`pinescript/ewma_volatility_breaker.pine`](pinescript/ewma_volatility_breaker.pine), save, and click **Add to chart**.
3. Open a daily (1D) chart of SPY or BTCUSD / BTCUSDT and pick `SPY-3` or `BTC-1` in the **Preset** input.
4. Under **Settings → Properties**:
   - **Fill orders → "On bar close"**: leave this **unchecked** (`process_orders_on_close = false`). Checking it fills orders at the signal bar's close, which introduces lookahead bias.
   - **Recalculate → "After order is filled" / "On every tick"**: leave both **unchecked**.
   - Adjust **Commission** to your venue. The default is 0.05% plus 1 tick of slippage; the backtests below use 0.07% for BTC spot and 0.10% for leveraged ETFs.

### Option 3: Local Python
```bash
git clone https://github.com/brightburrow/ewma-volatility-breaker.git
cd ewma-volatility-breaker
pip install -e ".[research]"
python3 -m unittest discover -s tests -v
python3 scripts/reproduce_all.py   # rebuilds every table and chart in this README
```

Minimal API example (reproduces the `BTC-1` row of [Table 4](#4-crypto-btc-1-vs-simple-baselines-and-breaker-ablation)):
```python
import pandas as pd
import yfinance as yf
from ewma_vb import PRESETS, backtest, slice_backtest

df = yf.download("BTC-USD", start="2014-09-17", end="2026-12-01", auto_adjust=True, progress=False)
df.columns = df.columns.get_level_values(0)  # flatten yfinance's column MultiIndex
bars = [
    {"time": int(ts.tz_localize("UTC").timestamp() * 1000), "open": r.Open, "high": r.High,
     "low": r.Low, "close": r.Close, "volume": r.Volume}
    for ts, r in df.iterrows()
]

# Run continuously from inception, then slice to the evaluation window
cont = backtest(bars, PRESETS["BTC-1"], commission_pct=0.07, annual_bars=365.0)
res = slice_backtest(cont, start_time=int(pd.Timestamp("2015-01-01", tz="UTC").timestamp() * 1000), annual_bars=365.0)
print(
    f"Total return: {res['total_return_pct']:+,.1f}% | CAGR: {res['cagr_pct']:.2f}% | "
    f"Max DD: {res['max_drawdown_pct']:.1f}% | Sharpe: {res['sharpe']:.2f}"
)
```

---

## How It Works

All indicators and signals use only data available at the time. Signals are evaluated at bar close $t$, and market orders fill at the **next bar's open** $O_{t+1}$, so there is no lookahead.

### 1. Trend Crossover
Given a moving-average family $\mathrm{MA}(\cdot, L)$ (SMA, EMA, SMMA/RMA, WMA, VWMA, DEMA, HMA, Carver EWMA, or Carver EWMA Finite), entry lengths $(L_{\text{fast}}, L_{\text{slow}})$, and exit lengths $(E_{\text{fast}}, E_{\text{slow}})$ on source $x_t$ (`close` in both presets):

$$
\text{CrossUp}_t \iff \mathrm{MA}_t(x, L_{\text{fast}}) > \mathrm{MA}_t(x, L_{\text{slow}}) \;\land\; \mathrm{MA}_{t-1}(x, L_{\text{fast}}) \le \mathrm{MA}_{t-1}(x, L_{\text{slow}})
$$

$$
\text{CrossDown}_t \iff \mathrm{MA}_t(x, E_{\text{fast}}) < \mathrm{MA}_t(x, E_{\text{slow}}) \;\land\; \mathrm{MA}_{t-1}(x, E_{\text{fast}}) \ge \mathrm{MA}_{t-1}(x, E_{\text{slow}})
$$

### 2. Volatility Breaker and Cooldown
Let $r_t = C_t / C_{t-1} - 1$ be the 1-bar close-to-close return, $\sigma_{20,t}$ the 20-bar **population** standard deviation of $r$ (matching TradingView `ta.stdev(r, 20)`), and $F_t = \mathrm{MA}_t(C, L_{\text{filter}})$ the breaker filter: the same MA family as the crossover, applied to `close`.

The breaker triggers on bar $t$ when **all three** conditions hold:

$$
Z_t \iff \big(C_t < F_t\big) \;\land\; \big(F_t - F_{t-5} < 0\big) \;\land\; \big(\sigma_{20,t} > \theta_{\text{vol}}\big)
$$

That is: price is below the filter, the filter has fallen over the last 5 bars (a fixed lookback), and daily volatility is above $\theta_{\text{vol}}$. Note that $\theta_{\text{vol}}$ is a *daily* standard deviation: 1.25% daily is about 20% annualized for SPY ($\times\sqrt{252}$), and 3% daily is about 57% annualized for BTC ($\times\sqrt{365}$).

A cooldown counter $k_t$ blocks entries for $B$ bars after a trigger:

$$
k_t =
\begin{cases}
B & \text{if } Z_t \text{ is true} \\
\max(0,\; k_{t-1} - 1) & \text{otherwise}
\end{cases}
$$

- **Breaker exit:** if $Z_t$ is true while long, queue a market close for $O_{t+1}$.
- **Long entry:** only when $\text{CrossUp}_t \land (k_t = 0)$.
- **Exit / reversal:** on $\text{CrossDown}_t$, close any open long (and optionally go short in `Long and Short` mode).

**What keeps the strategy in cash after a breaker exit:** re-entry needs a *fresh* CrossUp, not just an expired cooldown. If the fast MA is still above the slow MA when the breaker fires, there can be no new CrossUp until the fast MA first drops below the slow MA and then crosses back. In practice this, not the 3-bar cooldown, is what keeps `SPY-3` out of the market for months at a time (see [caveat 3](#caveats-and-failure-modes)).

---

## Presets and Selection Disclosure

| Preset | Market (TF) | MA Family | Entry / Exit | Filter | Breaker Vol ($\theta_{\text{vol}}$, daily) | Cooldown ($B$) | Direction |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`SPY-3`** | SPY (1D) | EMA | 50 / 150 (both) | 90 | 1.25% | 3 bars | Long only |
| **`BTC-1`** | BTC-USD (1D) | DEMA | 20 / 80 (both) | 50 | 3.00% | 3 bars | Long only |

**How the presets were chosen:** both came out of internal research grids spanning several MA families (SMA, EMA, DEMA, HMA, Carver EWMA), fast/slow length pairs, breaker filter lengths, and volatility thresholds, evaluated on historical daily data. `SPY-3` is the third candidate in our internal SPY series (a tighter-breaker variant of a wider-breaker EMA crossover); `BTC-1` is the core long-only BTC candidate. **Because the parameters were chosen after looking at market data through 2026, treat every historical result below as in-sample, not as an out-of-sample forecast.** Out-of-sample tracking starts on the publication date of this repository (30 November 2026).

---

## Results

**Data:** Yahoo Finance daily bars for SPY (from its 1993-01-29 inception, dividend- and split-adjusted), SSO, BTC-USD, ETH-USD, BNB-USD and SOL-USD, plus ^IRX (the 13-week US T-bill yield), all capped at 2026-11-30. Every table and chart is printed by `python3 scripts/reproduce_all.py`. Yahoo occasionally revises history and adds late bars, so a later rerun can differ slightly from the figures here. (The crypto figures were last refreshed on 2026-12-10, after Yahoo added the 2026-11-30 bar.)

- **Continuous runs:** crossover strategies are stateful (they only enter on a fresh crossover), so starting one partway through history would distort it. Every strategy therefore runs continuously from the asset's inception (SPY from 1993-01-29, BTC-USD from 2014-09-17), and each table window is a slice of that run, made with `slice_backtest()`. The script asserts that consecutive slices compound to the full-period return.
- **Costs:** every strategy row includes assumed commissions of 0.05% per side on SPY, 0.10% on SSO, and 0.07% on crypto.
- **Sharpe:** annualized excess-return Sharpe. Equity rows subtract the daily ^IRX T-bill yield (including the 0%-cash-yield sensitivity row); crypto rows use a 0% risk-free rate.
- **Calmar:** full-period CAGR ÷ max drawdown (sometimes called the MAR ratio; the classic Calmar uses only the last 36 months).
- **Win Rate [95% CI]:** Wilson score interval, to show small-sample uncertainty (`SPY-3` has only 15 closed trades in 33 years).
- **Bold rows** are the published presets.

### 1. SPY, Full History (1994-01-03 to 2026-11-30)
*Dividend- and split-adjusted SPY, 0.05% per side, idle cash earning the ^IRX T-bill yield unless noted. Using the full 33-year history avoids picking a flattering start date.*

| Strategy | Total Return % | CAGR % | Ann Vol % | Max DD % | Sharpe | Calmar | Trades | Win Rate [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SPY-3` (1× SPY + T-bills)** | **+2,658.0%** | **10.60%** | **10.4%** | **18.4%** | **0.79** | **0.58** | **15** | **73.3% [48–89%]** |
| `SPY-3` (1× SPY, 0% cash yield) | +1,924.7% | 9.57% | 10.4% | 20.3% | 0.70 | 0.47 | 15 | 73.3% [48–89%] |
| `SPY-3` (breaker off, + T-bills) | +2,272.5% | 10.10% | 13.5% | 34.7% | 0.60 | 0.29 | 14 | 64.3% [39–84%] |
| Baseline: SMA-200 (+ T-bills) | +1,287.8% | 8.32% | 12.2% | 24.5% | 0.52 | 0.34 | 108 | 28.7% [21–38%] |
| Baseline: SMA-50/200 (+ T-bills) | +2,217.3% | 10.02% | 13.9% | 33.7% | 0.58 | 0.30 | 15 | 73.3% [48–89%] |
| Benchmark: SPY buy & hold | +2,702.9% | 10.66% | 18.8% | 55.2% | 0.51 | 0.19 | — | — |

### 2. SPY from 2000 Onward (2000-01-03 to 2026-11-30)
*Sliced from the continuous 1993 run. **This window starts near a market peak, which flatters any strategy that can sit in cash.** `SPY-3` had already exited on 1999-10-14 via the breaker, so it was flat through 2000–2002 and stayed flat until May 2003, when the next crossover re-entry came. Table 1 is the fairer comparison.*

| Strategy | Total Return % | CAGR % | Ann Vol % | Max DD % | Sharpe | Calmar | Trades | Win Rate [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SPY-3` (1× SPY + T-bills)** | **+1,151.5%** | **9.84%** | **10.3%** | **18.4%** | **0.78** | **0.53** | **12** | **75.0% [47–91%]** |
| `SPY-3` (1× SPY, 0% cash yield) | +923.3% | 9.02% | 10.3% | 20.3% | 0.71 | 0.45 | 12 | 75.0% [47–91%] |
| `SPY-3` (breaker off, + T-bills) | +636.8% | 7.70% | 13.1% | 34.7% | 0.49 | 0.22 | 12 | 66.7% [39–86%] |
| Baseline: SMA-200 (+ T-bills) | +410.5% | 6.24% | 11.6% | 24.5% | 0.42 | 0.25 | 93 | 28.0% [20–38%] |
| Baseline: SMA-50/200 (+ T-bills) | +721.2% | 8.14% | 13.5% | 33.7% | 0.51 | 0.24 | 13 | 76.9% [50–92%] |
| Benchmark: SPY buy & hold | +698.3% | 8.02% | 19.3% | 55.2% | 0.40 | 0.15 | — | — |

### 3. Leveraged Implementation: `SPY-3` Signals Executed in 2× SSO (2006-06-21 to 2026-11-30)
*Backtest. Signals are generated continuously on SPY from 1993 and carried into SSO at SSO's inception (`sync_initial_position=True`). Costs are 0.10% per side on SSO and 0.05% on SPY, with idle cash in T-bills. Compared with both 2× SSO and 1× SPY buy-and-hold.*

| Strategy | Total Return % | CAGR % | Ann Vol % | Max DD % | Sharpe | Calmar | Trades | Win Rate [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SPY-3` (SPY signals → 2× SSO + T-bills)** | **+2,804.9%** | **17.91%** | **21.8%** | **36.1%** | **0.79** | **0.50** | **12** | **75.0% [47–91%]** |
| Benchmark: 2× SSO buy & hold | +1,640.1% | 15.00% | 38.1% | 84.7% | 0.52 | 0.18 | — | — |
| `SPY-3` (1× SPY + T-bills, same period) | +699.6% | 10.70% | 11.0% | 18.4% | 0.84 | 0.58 | 12 | 75.0% [47–91%] |
| Benchmark: SPY buy & hold | +755.1% | 11.07% | 19.4% | 55.2% | 0.56 | 0.20 | — | — |

### 4. Crypto: `BTC-1` vs Simple Baselines and Breaker Ablation
*BTC-USD daily spot bars, 2015-01-01 to 2026-11-30 (continuous from the 2014-09-17 inception), 0.07% per side, 0% idle cash yield.*

| Strategy | Total Return % | CAGR % | Ann Vol % | Max DD % | Sharpe | Calmar | Trades | Win Rate [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BTC-1` (1× BTC-USD)** | **+69,129.8%** | **73.13%** | **43.5%** | **57.0%** | **1.48** | **1.28** | **43** | **55.8% [41–70%]** |
| `BTC-1` (breaker off) | +43,940.8% | 66.68% | 45.7% | 68.4% | 1.34 | 0.97 | 44 | 52.3% [38–66%] |
| Baseline: SMA-200 | +21,580.5% | 57.06% | 51.4% | 69.7% | 1.13 | 0.82 | 38 | 23.7% [13–39%] |
| Baseline: SMA-50/200 | +10,337.1% | 47.71% | 54.3% | 69.2% | 0.99 | 0.69 | 10 | 60.0% [31–83%] |
| Benchmark: BTC-USD buy & hold | +18,493.7% | 55.05% | 65.8% | 83.4% | 1.00 | 0.66 | — | — |

### 5. Non-Overlapping Sub-Periods
*Each half is sliced from the same continuous run, so the halves compound to the full-period figures in Tables 2 and 4 (`SPY-3`: 2.704 × 4.629 = 12.515×, i.e. +1,151.5%; `BTC-1`: 27.398 × 25.268 = 692.3×, i.e. +69,129.8%).*

| Strategy | Window | Total Return % | CAGR % | Ann Vol % | Max DD % | Sharpe | Calmar | Trades |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SPY-3` (1× SPY + T-bills)** | 2000-01-03 to 2012-12-31 | **+170.4%** | **7.95%** | **9.3%** | **15.0%** | **0.65** | **0.53** | **4** |
| `SPY-3` (breaker off) | 2000-01-03 to 2012-12-31 | +121.5% | 6.31% | 12.1% | 19.1% | 0.40 | 0.33 | 5 |
| SPY buy & hold | 2000-01-03 to 2012-12-31 | +22.9% | 1.60% | 21.6% | 55.2% | 0.09 | 0.03 | — |
| **`SPY-3` (1× SPY + T-bills)** | 2013-01-02 to 2026-11-30 | **+362.9%** | **11.64%** | **11.1%** | **18.4%** | **0.89** | **0.63** | **8** |
| `SPY-3` (breaker off) | 2013-01-02 to 2026-11-30 | +232.5% | 9.02% | 14.0% | 34.7% | 0.56 | 0.26 | 7 |
| SPY buy & hold | 2013-01-02 to 2026-11-30 | +549.7% | 14.40% | 16.8% | 33.7% | 0.78 | 0.43 | — |
| **`BTC-1`** | 2015-01-01 to 2019-12-31 | **+2,639.8%** | **93.90%** | **50.2%** | **57.0%** | **1.57** | **1.65** | **17** |
| `BTC-1` (breaker off) | 2015-01-01 to 2019-12-31 | +2,294.1% | 88.74% | 52.1% | 68.4% | 1.48 | 1.30 | 18 |
| BTC-USD buy & hold | 2015-01-01 to 2019-12-31 | +2,146.6% | 86.36% | 74.2% | 83.4% | 1.21 | 1.04 | — |
| **`BTC-1`** | 2020-01-01 to 2026-11-30 | **+2,426.8%** | **59.52%** | **37.9%** | **42.7%** | **1.42** | **1.39** | **26** |
| `BTC-1` (breaker off) | 2020-01-01 to 2026-11-30 | +1,739.5% | 52.36% | 40.5% | 50.8% | 1.24 | 1.03 | 26 |
| BTC-USD buy & hold | 2020-01-01 to 2026-11-30 | +727.6% | 35.74% | 59.1% | 76.6% | 0.82 | 0.47 | — |

### 6. Same `BTC-1` Parameters on Other Crypto Assets
*`BTC-1` (DEMA 20/80, filter 50, breaker 3.0% / 3 bars) run unchanged, continuously from each asset's inception, 0.07% per side, 0% cash yield. ETH, BNB and SOL move closely with BTC, so this shows the parameters aren't fragile within crypto, but it is weak evidence that they would work in unrelated markets.*

| Strategy | Window | Total Return % | CAGR % | Ann Vol % | Max DD % | Sharpe | Calmar | Trades | Win Rate [95% CI] |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BTC-1` on ETH-USD** | 2020-01-01 to 2026-11-30 | **+6,376.2%** | **82.77%** | **53.5%** | **46.0%** | **1.39** | **1.80** | **28** | **60.7% [42–76%]** |
| ETH-USD buy & hold | 2020-01-01 to 2026-11-30 | +1,183.1% | 44.63% | 79.2% | 79.4% | 0.87 | 0.56 | — | — |
| **`BTC-1` on BNB-USD** | 2020-01-01 to 2026-11-30 | **+6,615.9%** | **83.74%** | **59.4%** | **39.2%** | **1.30** | **2.14** | **27** | **51.9% [34–69%]** |
| BNB-USD buy & hold | 2020-01-01 to 2026-11-30 | +3,935.7% | 70.69% | 81.2% | 70.8% | 1.06 | 1.00 | — | — |
| **`BTC-1` on SOL-USD** | 2020-10-01 to 2026-11-30 | **+12,679.4%** | **119.61%** | **73.2%** | **58.9%** | **1.43** | **2.03** | **21** | **42.9% [24–63%]** |
| SOL-USD buy & hold | 2020-10-01 to 2026-11-30 | +2,400.8% | 68.56% | 109.9% | 96.3% | 1.02 | 0.71 | — | — |

### 7. Parameter Sensitivity (±20% Fast/Slow Grid)
Each cell of a 5×5 grid (fast and slow lengths at 80%, 90%, 100%, 110% and 120% of the preset) runs continuously from asset inception before being sliced to the target window:
- **`SPY-3`, 1994–2026:** 8/25 cells beat buy-and-hold's return (+2,702.9%) and 25/25 beat its Sharpe (0.51). Median return +2,576.2%, median max drawdown 17.1%, median Sharpe 0.78.
- **`SPY-3`, 2000–2026:** 24/25 beat buy-and-hold's return (+698.3%) and 25/25 beat its Sharpe (0.40). Median return +1,151.5%, median max drawdown 17.1%.
- **`SPY-3`, 2013–2026:** 0/25 beat buy-and-hold's return (+549.7%) during the bull market, but 24/25 beat its Sharpe (0.78). Median Sharpe 0.93, median max drawdown 17.0% vs 33.7% for buy-and-hold.
- **`BTC-1`, 2015–2026:** 25/25 beat buy-and-hold's return (+18,493.7%) and Sharpe (1.00). Median return +63,531.1%, median max drawdown 57.0%.
- **`BTC-1`, 2020–2026:** 25/25 beat buy-and-hold's return (+727.6%) and Sharpe (0.82). Median return +2,117.7%, median max drawdown 40.7%.

![Parameter sensitivity heatmaps](docs/plateau_heatmaps.png)

---

## Caveats and Failure Modes

1. **Python vs. Pine Script:** `ewma_vb` implements TradingView's published definitions (`ta.sma`, `ta.ema`, `ta.rma`, `ta.wma`, `ta.vwma`, `ta.hma`, population `ta.stdev`, `ta.crossover` / `ta.crossunder`, next-open fills). CI runs the unit tests and checks the notebook, but it cannot run TradingView's closed-source runtime. Fills on TradingView will also differ slightly depending on the data feed (NYSE Arca, Binance, Coinbase), the dividend-adjustment setting, and slippage.
2. **Small sample and regime dependence (`SPY-3`):** `SPY-3` made only **15 closed trades** in 33 years (73.3% win rate, 95% CI 48%–89%). Over 1994–2026 it roughly matched SPY buy-and-hold's return (+2,658.0% vs +2,702.9%) with a third of the max drawdown (18.4% vs 55.2%). In the 2013–2026 bull market it beat buy-and-hold on risk-adjusted return (Sharpe 0.89 vs 0.78, Calmar 0.63 vs 0.43) but trailed on raw return (+362.9% vs +549.7%).
3. **Long stretches in cash after a breaker exit (`SPY-3`):** once the 1.25% breaker fires during a bull market (for example Oct 1999, Aug 2019, Aug 2024), the strategy stays flat until EMA(50) drops below EMA(150) and crosses back above it. That helped it avoid sharp crashes (2000–2002, COVID-19, 2025), partly through timing luck, and it can miss V-shaped rebounds after mild volatility spikes.
4. **Whipsaws and leverage decay:** sideways markets erode crossover strategies through whipsaws. Running the signals in a daily-reset 2× ETF (SSO) also adds volatility decay and fund expenses in choppy markets.
5. **Execution and funding:** the backtests model flat percentage commissions (0.05% / 0.07% / 0.10%) and nothing else: no slippage, taxes, or perpetual-futures funding. If you trade crypto perpetuals, funding rates (historically positive in bull markets) will reduce returns relative to spot.

---

## What's in the Repo

- **[`ewma_vb/`](ewma_vb/)**: installable Python package with no runtime dependencies. It implements the nine MA families, the breaker state machine, T-bill (^IRX) cash compounding, excess-return Sharpe, sub-period slicing (`slice_backtest`), signals on one instrument executed in another (SPY → SSO), and the SMA-200 and SMA-50/200 baselines.
- **[`pinescript/ewma_volatility_breaker.pine`](pinescript/ewma_volatility_breaker.pine)**: TradingView Pine Script v6 strategy with `SPY-3`, `BTC-1` and Custom presets, and default costs of 0.05% per side plus 1 tick of slippage.
- **[`scripts/reproduce_all.py`](scripts/reproduce_all.py)**: rebuilds every table and chart in this README from public data.
- **[`notebooks/reproduce_spy_btc.ipynb`](notebooks/reproduce_spy_btc.ipynb)**: executed Colab notebook with the same tables and figures.
- **[`tests/test_engine.py`](tests/test_engine.py)**: unit tests covering the MA formulas, population stdev, breaker cooldown, next-open fills, excess-return Sharpe, sub-period chaining, initial position sync, and the baselines.
- **[`CITATION.cff`](CITATION.cff)**: citation metadata.

---

## Disclaimer

This repository, including the code, Pine Script and notebooks, is provided **for research and education only**. Nothing in it is investment, trading, tax, or financial advice, or a solicitation to buy or sell any financial instrument. Past or backtested performance does not indicate future results. Use at your own risk.

Published under the [MIT License](LICENSE) by **[Bright Burrow Labs](https://brightburrowlabs.com)**.
