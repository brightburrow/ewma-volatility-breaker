# EWMA + Volatility Breaker

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/brightburrow/ewma-volatility-breaker/blob/main/notebooks/reproduce_spy_btc.ipynb)
[![CI](https://github.com/brightburrow/ewma-volatility-breaker/actions/workflows/ci.yml/badge.svg)](https://github.com/brightburrow/ewma-volatility-breaker/actions/workflows/ci.yml)
[![Pine Script](https://img.shields.io/badge/TradingView-Pine%20Script%20v6-2962ff.svg)](pinescript/ewma_volatility_breaker.pine)
[![License: MIT](https://img.shields.io/badge/License-MIT-0f766e.svg)](LICENSE)

An open-source, fully reproducible trend-following research model from **[Bright Burrow Labs](https://brightburrowlabs.com)** combining a causal moving-average crossover with a three-condition **Volatility Breaker** designed to flatten long exposure during high-volatility downside regimes.

Every number and chart in this README is reproduced directly from public Yahoo Finance data (`SPY` from `1993-01-29` inception, `SSO`, `^IRX` 13-week US Treasury bill yield, `BTC-USD`, `ETH-USD`, `BNB-USD`, `SOL-USD`, snapshot capped at `2026-11-30`) by running [`scripts/reproduce_all.py`](scripts/reproduce_all.py) or the executed notebook [`notebooks/reproduce_spy_btc.ipynb`](notebooks/reproduce_spy_btc.ipynb).

![EWMA + Volatility Breaker Equity and Drawdown Curves](docs/equity_curves.png)

---

## What Is Included

- **[`ewma_vb/`](ewma_vb/)** — Installable, zero-dependency Python package (`pyproject.toml`) implementing all 9 moving average families, the volatility breaker state machine, variable cash-yield (`^IRX`) compounding, excess-return Sharpe, continuous sub-period slicing (`slice_backtest` with verified `0.0%` chaining gap), cross-instrument signal/execution (`SPY → SSO`), and simple trend baselines (`SMA-200`, `SMA-50/200`).
- **[`pinescript/ewma_volatility_breaker.pine`](pinescript/ewma_volatility_breaker.pine)** — TradingView Pine Script v6 strategy with `SPY-3` and `BTC-1` presets, realistic default friction (`0.05%/side` commission, `1` tick slippage), and unconditional `ta.*` calls to avoid Pine v6 consistency warnings.
- **[`scripts/reproduce_all.py`](scripts/reproduce_all.py)** — Standalone script reproducing every table and PNG chart in this README from public data.
- **[`notebooks/reproduce_spy_btc.ipynb`](notebooks/reproduce_spy_btc.ipynb)** — Executed Google Colab notebook with embedded outputs and figures matching `scripts/reproduce_all.py`.
- **[`tests/test_engine.py`](tests/test_engine.py)** — Self-contained unit test suite covering closed-form MA formulas, `ta.stdev` population variance, breaker cooldown transitions, zero-lookahead next-open fills, excess-return Sharpe subtraction, multiplicative sub-period chaining, initial position sync, and baseline strategies.

---

## Mathematical Specification

All indicators and signals are strictly causal. Signals are evaluated at bar close $t$, and market orders fill at the **next bar's open** $O_{t+1}$ (zero lookahead).

### 1. Trend Crossover
Given a moving-average family $\mathrm{MA}(\cdot, L)$ (`SMA`, `EMA`, `SMMA/RMA`, `WMA`, `VWMA`, `DEMA`, `HMA`, `Carver EWMA`, or `Carver EWMA Finite`), entry lengths $(L_{\text{fast}}, L_{\text{slow}})$, and exit lengths $(E_{\text{fast}}, E_{\text{slow}})$ on source $x_t$:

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

A cooldown counter $k_t$ blocks immediate re-entry after a volatility trigger:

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

## Published Reference Presets & Selection Disclosure

| Preset | Market (TF) | MA Family | Entry / Exit | Filter | Breaker Vol ($\theta_{\text{vol}}$) | Cooldown ($B$) | Direction |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`SPY-3`** | `SPY` (1D) | `EMA` | `50 / 150` (sym) | `90` | `1.25%` (`0.0125`) | `3` bars | Long Only |
| **`BTC-1`** | `BTC-USD` (1D) | `DEMA` | `20 / 80` (sym) | `50` | `3.00%` (`0.0300`) | `3` bars | Long Only |

**Preset Selection & Data-Mining Disclosure:**
Both presets emerged from internal research grids spanning multiple MA families (`SMA`, `EMA`, `DEMA`, `HMA`, `Carver EWMA`), fast/slow length pairs, breaker filter lengths, and volatility thresholds evaluated on historical daily data. `SPY-3` is the third candidate in our internal SPY series (a tighter-breaker variant of a wider-breaker EMA crossover), and `BTC-1` is the core long-only BTC candidate. **Because these parameters were chosen after inspecting historical market data through 2026, all historical results below should be treated as in-sample / partially selected rather than pristine out-of-sample forecasts.** True out-of-sample validation begins forward from the publication date of this repository (`2026-11-30`).

---

## Reproducible Empirical Results

All tables below are generated verbatim by `python3 scripts/reproduce_all.py` (snapshot end date `2026-11-30`).
- **Continuous evaluation (no cold-start bias):** Because crossover strategies are stateful (entering only on fresh crossovers, unlike level-triggered `SMA-200` / `SMA-50/200` baselines), every strategy runs continuously from full asset inception (`SPY` from `1993-01-29`, `BTC-USD` from `2014-09-17`), and every sub-period and sub-period plateau is sliced via `slice_backtest()`. Consecutive halves chain multiplicatively to the exact full-period return with **0.0% gap** (asserted in code).
- **Costs:** Every strategy row includes realistic friction (`0.05%/side` on SPY, `0.10%/side` on SSO, `0.07%/side` on crypto).
- **Sharpe & Calmar:** Annualized excess-return Sharpe subtracts daily `^IRX` 13-week US T-bill yield for all equity rows (including the 0%-cash-yield sensitivity row), and `0%` for crypto spot rows. Calmar = `CAGR / Max DD`.
- **Win Rate `[95% CI]`:** Wilson score 95% confidence interval reflecting small-sample uncertainty (`SPY-3` has only `15` closed trades across 33 years).

### 1. Equities — Full Post-Warmup `SPY` History (`1994-01-03` – `2026-11-30`)
*Yahoo Finance dividend/split total-return `SPY` (`0.05%/side` commission, idle cash compounded daily at `^IRX` unless noted). Showing the full 33-year history removes any start-date selection concern.*

| Strategy | Total PnL % | CAGR % | Ann Vol % | Max DD % | Sharpe | Calmar | Trades | Win Rate (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SPY-3` (1× SPY + `^IRX` T-bills)** | **+2,658.0%** | **10.60%** | **10.4%** | **18.4%** | **0.79** | **0.58** | 15 | 73.3% `[48–89%]` |
| `SPY-3` (1× SPY, 0% cash yield) | +1,924.7% | 9.57% | 10.4% | 20.3% | 0.70 | 0.47 | 15 | 73.3% `[48–89%]` |
| `SPY-3` (Breaker OFF + T-bills) | +2,272.5% | 10.10% | 13.5% | 34.7% | 0.60 | 0.29 | 14 | 64.3% `[39–84%]` |
| Baseline: `SMA-200` (+ T-bills) | +1,287.8% | 8.32% | 12.2% | 24.5% | 0.52 | 0.34 | 108 | 28.7% `[21–38%]` |
| Baseline: `SMA-50/200` (+ T-bills) | +2,217.3% | 10.02% | 13.9% | 33.7% | 0.58 | 0.30 | 15 | 73.3% `[48–89%]` |
| Benchmark: `1× SPY` Buy & Hold | +2,702.9% | 10.66% | 18.8% | 55.2% | 0.51 | 0.19 | — | — |

### 2. Equities — Electronic Era (`2000-01-03` – `2026-11-30`, Continuous from `1993`)
*Sliced from the continuous `1993` run above. Note: in the continuous run, `SPY-3` legitimately exited on `1999-10-14` via the volatility breaker (2.5 months before `2000-01-03`), so being flat in `2000–2002` is not a cold-start artifact, though remaining flat until May 2003 reflects crossover-only re-entry after a breaker exit.*

| Strategy | Total PnL % | CAGR % | Ann Vol % | Max DD % | Sharpe | Calmar | Trades | Win Rate (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SPY-3` (1× SPY + `^IRX` T-bills)** | **+1,151.5%** | **9.84%** | **10.3%** | **18.4%** | **0.78** | **0.53** | 12 | 75.0% `[47–91%]` |
| `SPY-3` (1× SPY, 0% cash yield) | +923.3% | 9.02% | 10.3% | 20.3% | 0.71 | 0.45 | 12 | 75.0% `[47–91%]` |
| `SPY-3` (Breaker OFF + T-bills) | +636.8% | 7.70% | 13.1% | 34.7% | 0.49 | 0.22 | 12 | 66.7% `[39–86%]` |
| Baseline: `SMA-200` (+ T-bills) | +410.5% | 6.24% | 11.6% | 24.5% | 0.42 | 0.25 | 93 | 28.0% `[20–38%]` |
| Baseline: `SMA-50/200` (+ T-bills) | +721.2% | 8.14% | 13.5% | 33.7% | 0.51 | 0.24 | 13 | 76.9% `[50–92%]` |
| Benchmark: `1× SPY` Buy & Hold | +698.3% | 8.02% | 19.3% | 55.2% | 0.40 | 0.15 | — | — |

### 3. Live Leveraged Sleeve — `SPY-3` Executed in `2× SSO` (`2006-06-21` – `2026-11-30`)
*Signals generated continuously on `SPY` from `1993` and synced into `SSO` at `SSO` inception (`sync_initial_position=True`, `0.10%/side` on `SSO`, `0.05%/side` on `SPY`, idle cash in `^IRX` T-bills). Benchmarked directly against **`2× SSO` Buy & Hold** as well as `1× SPY`.*

| Strategy | Total PnL % | CAGR % | Ann Vol % | Max DD % | Sharpe | Calmar | Trades | Win Rate (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SPY-3` (SPY → `2× SSO` + T-bills)** | **+2,804.9%** | **17.91%** | **21.8%** | **36.1%** | **0.79** | **0.50** | 12 | 75.0% `[47–91%]` |
| Benchmark: `2× SSO` Buy & Hold | +1,640.1% | 15.00% | 38.1% | 84.7% | 0.52 | 0.18 | — | — |
| `SPY-3` (1× SPY + T-bills, same era) | +699.6% | 10.70% | 11.0% | 18.4% | 0.84 | 0.58 | 12 | 75.0% `[47–91%]` |
| Benchmark: `1× SPY` Buy & Hold | +755.1% | 11.07% | 19.4% | 55.2% | 0.56 | 0.20 | — | — |

### 4. Crypto — `BTC-1` vs Simple Baselines & Breaker Ablation (`2015-01-01` – `2026-11-29`)
*Yahoo Finance `BTC-USD` daily spot bars (continuous from `2014-09-17` inception, `0.07%/side` commission, `0%` idle cash yield).*

| Strategy | Total PnL % | CAGR % | Ann Vol % | Max DD % | Sharpe | Calmar | Trades | Win Rate (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BTC-1` (1× BTC-USD, 0.07%/side)** | **+69,129.8%** | **73.15%** | **43.5%** | **57.0%** | **1.48** | **1.28** | 43 | 55.8% `[41–70%]` |
| `BTC-1` (Breaker OFF, 0.07%/side) | +43,940.8% | 66.70% | 45.7% | 68.4% | 1.34 | 0.97 | 44 | 52.3% `[38–66%]` |
| Baseline: `SMA-200` (0.07%/side) | +21,580.5% | 57.07% | 51.4% | 69.7% | 1.13 | 0.82 | 38 | 23.7% `[13–39%]` |
| Baseline: `SMA-50/200` (0.07%/side) | +10,411.5% | 47.81% | 54.3% | 69.2% | 0.99 | 0.69 | 10 | 60.0% `[31–83%]` |
| Benchmark: `1× BTC-USD` Buy & Hold | +18,626.0% | 55.15% | 65.9% | 83.4% | 1.00 | 0.66 | — | — |

### 5. Non-Overlapping Sub-Periods (`0.0%` Chaining Gap Verified)
Sliced cleanly from the continuous runs (`2.704 × 4.629 = 12.515× = +1,151.5%` on `SPY-3`; `27.398 × 25.268 = 692.3× = +69,129.8%` on `BTC-1`):

| Strategy & Sub-Period | Window | Total PnL % | CAGR % | Ann Vol % | Max DD % | Sharpe | Calmar | Trades |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SPY-3` (1× SPY + T-bills) | `2000-01-03 .. 2012-12-31` | **+170.4%** | **7.95%** | **9.3%** | **15.0%** | **0.65** | **0.53** | 4 |
| `SPY` Buy & Hold | `2000-01-03 .. 2012-12-31` | +22.9% | 1.60% | 21.6% | 55.2% | 0.09 | 0.03 | — |
| `SPY-3` (1× SPY + T-bills) | `2013-01-02 .. 2026-11-30` | +362.9% | 11.64% | **11.1%** | **18.4%** | **0.89** | **0.63** | 8 |
| `SPY` Buy & Hold | `2013-01-02 .. 2026-11-30` | **+549.7%** | **14.40%** | 16.8% | 33.7% | 0.78 | 0.43 | — |
| `BTC-1` (0.07%/side) | `2015-01-01 .. 2019-12-31` | **+2,639.8%** | **93.90%** | **50.2%** | **57.0%** | **1.57** | **1.65** | 17 |
| `BTC-USD` Buy & Hold | `2015-01-01 .. 2019-12-31` | +2,146.6% | 86.36% | 74.2% | 83.4% | 1.21 | 1.04 | — |
| `BTC-1` (0.07%/side) | `2020-01-01 .. 2026-11-29` | **+2,426.8%** | **59.55%** | **37.9%** | **42.7%** | **1.42** | **1.39** | 26 |
| `BTC-1` Breaker OFF (0.07%/side) | `2020-01-01 .. 2026-11-29` | +1,739.5% | 52.39% | 40.5% | 50.8% | 1.24 | 1.03 | 26 |
| `BTC-USD` Buy & Hold | `2020-01-01 .. 2026-11-29` | +733.5% | 35.90% | 59.1% | 76.6% | 0.82 | 0.47 | — |

### 6. Cross-Asset Transfer (Untouched `BTC-1` Parameters on Other Crypto Assets)
Applying `BTC-1` (`DEMA 20/80 · filter 50 · breaker 3.0% / 3 bars`) continuously from each asset's inception without any re-tuning (`0.07%/side`, `0%` cash yield):

| Strategy | Window | Total PnL % | CAGR % | Ann Vol % | Max DD % | Sharpe | Calmar | Trades | Win Rate (95% CI) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BTC-1` on `ETH-USD`** | `2020-01-01 .. 2026-11-29` | **+6,376.2%** | **82.82%** | 53.5% | **46.0%** | **1.39** | **1.80** | 28 | 60.7% `[42–76%]` |
| `ETH-USD` Buy & Hold | `2020-01-01 .. 2026-11-29` | +1,176.6% | 44.54% | 79.2% | 79.4% | 0.87 | 0.56 | — | — |
| **`BTC-1` on `BNB-USD`** | `2020-01-01 .. 2026-11-29` | **+6,615.9%** | **83.78%** | 59.4% | **39.2%** | **1.30** | **2.14** | 27 | 51.9% `[34–69%]` |
| `BNB-USD` Buy & Hold | `2020-01-01 .. 2026-11-29` | +3,939.6% | 70.75% | 81.2% | 70.8% | 1.06 | 1.00 | — | — |
| **`BTC-1` on `SOL-USD`** | `2020-10-01 .. 2026-11-29` | **+12,679.4%** | **119.69%** | 73.2% | **58.9%** | **1.43** | **2.03** | 21 | 42.9% `[24–63%]` |
| `SOL-USD` Buy & Hold | `2020-10-01 .. 2026-11-29` | +2,361.9% | 68.17% | 109.9% | 96.3% | 1.02 | 0.71 | — | — |

### 7. Parameter Sensitivity Plateaus (±20% Fast/Slow Grid, Continuous Runs)
Each 5×5 grid cell runs continuously from asset inception before slicing to the target window:
- **`SPY-3` (`1994–2026`):** `8/25` beat B&H raw return (`+2,702.9%`), **`25/25`** beat B&H Sharpe (`0.51`), median PnL `+2,576.2%`, median DD `17.1%`, median Sharpe `0.78`.
- **`SPY-3` (`2000–2026`):** **`24/25`** beat B&H return (`+698.3%`), **`25/25`** beat B&H Sharpe (`0.40`), median PnL `+1,151.5%`, median DD `17.1%`.
- **`SPY-3` (`2013–2026`):** `0/25` beat B&H raw return (`+549.7%`) during the secular bull run, while **`24/25`** beat B&H Sharpe (`0.78`) with median Sharpe **`0.93`** and median DD `17.0%` vs `33.7%` B&H.
- **`BTC-1` (`2015–2026`):** **`25/25`** beat B&H return (`+18,626.0%`) and Sharpe (`1.00`), median PnL `+63,531.1%`, median DD `57.0%`.
- **`BTC-1` (`2020–2026`):** **`25/25`** beat B&H return (`+733.5%`) and Sharpe (`0.82`), median PnL `+2,117.7%`, median DD `40.7%`.

![Parameter Sensitivity Plateaus](docs/plateau_heatmaps.png)

---

## Quick Start

### Option 1 — Run Immediately in Google Colab
Click below and choose **Runtime → Run all** (or inspect the committed executed notebook directly on GitHub):

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/brightburrow/ewma-volatility-breaker/blob/main/notebooks/reproduce_spy_btc.ipynb)

### Option 2 — TradingView (Pine Script v6)
1. Open [TradingView Pine Editor](https://www.tradingview.com/).
2. Paste [`pinescript/ewma_volatility_breaker.pine`](pinescript/ewma_volatility_breaker.pine) and click **Add to chart**.
3. Open a daily (`1D`) chart of `SPY` or `BTCUSD` / `BTCUSDT` and pick **`SPY-3`** or **`BTC-1`** in the **Preset** input.
4. Under **Settings → Properties**:
   - **Fill orders → "On bar close"**: leave **UNCHECKED** (`process_orders_on_close = false`). Checking it fills orders at the signal bar's close and introduces lookahead bias.
   - **Recalculate → "After order is filled" / "On every tick"**: leave both **UNCHECKED**.
   - Adjust **Commission** as needed (defaults to `0.05%` + `1` tick slippage; set `0.07%` for BTC spot/perps or `0.10%` for leveraged ETFs).

### Option 3 — Local Python Package & Full Reproduction
```bash
pip install -e .
python3 -m unittest discover -s tests -v
```
To regenerate every table and chart in this README from live Yahoo Finance data:
```bash
pip install -e ".[research]"
python3 scripts/reproduce_all.py
```

Minimal API example:
```python
from ewma_vb import PRESETS, backtest, slice_backtest

# bars: list of dicts with keys ('time', 'open', 'high', 'low', 'close', 'volume')
cont = backtest(bars, PRESETS['BTC-1'], commission_pct=0.07, annual_bars=365.0)
print(
    f"Total PnL: +{cont['total_return_pct']:.1f}% | "
    f"CAGR: {cont['cagr_pct']:.2f}% | "
    f"Max DD: {cont['max_drawdown_pct']:.1f}% | "
    f"Sharpe: {cont['sharpe']:.2f} | Calmar: {cont['calmar']:.2f}"
)
```

---

## Verification Scope, Caveats & Failure Modes

1. **Python vs. Pine Script verification:** `ewma_vb` implements TradingView's published mathematical definitions (`ta.sma`, `ta.ema`, `ta.rma`, `ta.wma`, `ta.vwma`, `ta.hma`, population `ta.stdev`, `ta.crossover`/`ta.crossunder`, next-open fills), and CI runs unit tests (`tests/test_engine.py`) plus notebook schema/syntax/output validation. CI does **not** invoke TradingView's closed-source runtime; exact fills on TradingView will also differ slightly depending on exchange feed (`NYSE ARCA`, `BINANCE`, `COINBASE`), dividend adjustment toggle, and tick slippage.
2. **Small sample size & regime dependence (`SPY-3`):** `SPY-3` produces only **15 closed trades** over 33 years (`73.3%` win rate, 95% Wilson CI `[48%–89%]`). Over `1994–2026`, it essentially matched `SPY` Buy & Hold's return (`+2,658.0%` vs `+2,702.9%`) at one-third the max drawdown (`18.4%` vs `55.2%`). During the `2013–2026` secular bull market, it beat Buy & Hold on risk-adjusted return (Sharpe `0.89` vs `0.78`, Calmar `0.63` vs `0.43`) while trailing unleveraged raw return (`+362.9%` vs `+549.7%`).
3. **Crossover-only re-entry after breaker exits (`SPY-3`):** Once the `1.25%` volatility breaker fires during a bull market (e.g., Oct 1999, Aug 2019, Aug 2024), crossover-only re-entry keeps the strategy flat until `EMA(50)` dips below `EMA(150)` and crosses back above it. That mechanism helped avoid sudden crashes (2000–2002, COVID-19, 2025), partly by timing luck, and can miss V-shaped rebounds after mild volatility spikes.
4. **Whipsaw & volatility decay:** Sideways markets erode crossover strategies via whipsaws. Running signals in a daily-reset `2×` ETF (`SSO`) incurs daily compounding decay and fund expense ratios during choppy regimes.
5. **Real-world execution & funding:** Spot backtests here model flat percentage commissions (`0.05%` / `0.07%` / `0.10%`) with zero overnight gap slippage, taxes, or perpetual futures funding rates. If executed on crypto perpetuals, historically positive funding rates during bull markets will reduce net returns relative to spot.

---

## Repository Layout

```text
ewma-volatility-breaker/
├── ewma_vb/
│   ├── __init__.py                    # Public package exports
│   ├── engine.py                      # Zero-dependency causal EWMA + Volatility Breaker + slice_backtest
│   └── baselines.py                   # Causal SMA-200 and SMA-50/200 reference baselines
├── pinescript/
│   └── ewma_volatility_breaker.pine   # TradingView Pine Script v6 strategy (SPY-3, BTC-1, Custom)
├── scripts/
│   └── reproduce_all.py               # Reproduces all README tables and PNG charts from public data
├── notebooks/
│   └── reproduce_spy_btc.ipynb        # Executed Google Colab notebook with embedded outputs & plots
├── docs/
│   ├── equity_curves.png              # Generated continuous equity & underwater drawdown figure
│   └── plateau_heatmaps.png           # Generated ±20% continuous parameter plateau heatmaps
├── tests/
│   └── test_engine.py                 # Unit tests for MAs, breaker, zero-lookahead, chaining, excess Sharpe
├── .github/workflows/ci.yml           # Unit tests, package install check, and notebook validation
├── CITATION.cff                       # Citation metadata (v1.0.1)
├── pyproject.toml                     # Standard PEP 621 package definition (zero runtime deps)
└── LICENSE                            # MIT License
```

---

## Disclaimer

This repository, code, Pine Script, and notebooks are provided **strictly for open quantitative research and educational reproducibility**. Nothing in this repository constitutes investment, trading, tax, or financial advice, nor a solicitation to buy or sell any financial instrument. Past or backtested performance is not indicative of future results. Use at your own risk.

Published under the [MIT License](LICENSE) by **[Bright Burrow Labs](https://brightburrowlabs.com)**.
