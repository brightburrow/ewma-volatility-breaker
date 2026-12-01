#!/usr/bin/env python3
"""Reproduce every number and chart reported in README.md from public Yahoo Finance data.

Usage:
    python3 scripts/reproduce_all.py

All data is fetched directly from Yahoo Finance (dividend/split-adjusted total return for
SPY and SSO; ^IRX 13-week US Treasury bill yield for idle equity cash; daily spot bars for
BTC-USD, ETH-USD, BNB-USD, SOL-USD) capped at END_DATE for deterministic reproduction.
"""
from __future__ import annotations

import json
import pathlib
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ewma_vb import PRESETS, backtest, backtest_sma_cross, backtest_sma_filter  # noqa: E402

# Fixed inclusive snapshot end date so every run matches README.md exactly.
# Set to None to include the most recent live market close.
END_DATE = '2026-11-30'


def ts_ms(date_str: str) -> int:
    return int(pd.Timestamp(date_str, tz='UTC').value // 10**6)


def fetch_bars(ticker: str, start: str, end_inclusive: str | None = END_DATE) -> list[dict]:
    end_arg = (pd.Timestamp(end_inclusive) + pd.Timedelta(days=1)).strftime('%Y-%m-%d') if end_inclusive else None
    df = yf.download(ticker, start=start, end=end_arg, interval='1d', auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna(subset=['Open', 'High', 'Low', 'Close']).copy()
    bars = []
    for ts, row in df.iterrows():
        t_utc = pd.Timestamp(ts).tz_localize('UTC') if pd.Timestamp(ts).tzinfo is None else pd.Timestamp(ts).tz_convert('UTC')
        bars.append({
            'time': int(t_utc.value // 10**6),
            'open': float(row['Open']),
            'high': float(row['High']),
            'low': float(row['Low']),
            'close': float(row['Close']),
            'volume': float(row.get('Volume', 0.0) or 0.0),
        })
    return bars


def fetch_tbill_series(start: str = '1999-01-01', end_inclusive: str | None = END_DATE) -> dict[str, float]:
    """Fetch CBOE 13-week US Treasury bill annualized yield (^IRX) as decimal (e.g. 0.045)."""
    end_arg = (pd.Timestamp(end_inclusive) + pd.Timedelta(days=1)).strftime('%Y-%m-%d') if end_inclusive else None
    df = yf.download('^IRX', start=start, end=end_arg, interval='1d', auto_adjust=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    s = df['Close'].dropna()
    return {pd.Timestamp(ts).strftime('%Y-%m-%d'): max(0.0, float(v) / 100.0) for ts, v in s.items()}


def fmt_row(label: str, r: dict, is_bh: bool = False) -> dict:
    if is_bh:
        return {
            'label': label,
            'window': f"{r['start_date']} .. {r['end_date']}",
            'total_return_pct': r['buy_hold_return_pct'],
            'cagr_pct': r['buy_hold_cagr_pct'],
            'ann_vol_pct': r['buy_hold_ann_vol_pct'],
            'max_drawdown_pct': r['buy_hold_max_drawdown_pct'],
            'sharpe': r['buy_hold_sharpe'],
            'calmar': r['buy_hold_calmar'],
            'closed_trades': None,
            'win_rate_pct': None,
            'win_rate_ci95': None,
        }
    return {
        'label': label,
        'window': f"{r['start_date']} .. {r['end_date']}",
        'total_return_pct': r['total_return_pct'],
        'cagr_pct': r['cagr_pct'],
        'ann_vol_pct': r['ann_vol_pct'],
        'max_drawdown_pct': r['max_drawdown_pct'],
        'sharpe': r['sharpe'],
        'calmar': r['calmar'],
        'closed_trades': r['closed_trades'],
        'win_rate_pct': r['win_rate_pct'],
        'win_rate_ci95': r['win_rate_ci95'],
        'exposure_pct': r['exposure_pct'],
    }


def print_table(title: str, rows: list[dict]) -> None:
    print(f'\n=== {title} ===')
    hdr = f"{'Strategy':<38s} {'Window':<24s} {'Total PnL':>10s} {'CAGR':>8s} {'Vol':>7s} {'MaxDD':>7s} {'Sharpe':>7s} {'Calmar':>7s} {'Trades':>7s} {'WinRate (95% CI)':>20s}"
    print(hdr)
    print('-' * len(hdr))
    for row in rows:
        tr = f"{row['closed_trades']}" if row['closed_trades'] is not None else '—'
        if row['win_rate_pct'] is not None and row['closed_trades']:
            lo, hi = row['win_rate_ci95']
            wr = f"{row['win_rate_pct']:.1f}% [{lo:.0f}-{hi:.0f}%]"
        else:
            wr = '—'
        print(
            f"{row['label']:<38s} {row['window']:<24s} "
            f"{row['total_return_pct']:>+9.1f}% {row['cagr_pct']:>7.2f}% "
            f"{row['ann_vol_pct']:>6.1f}% {row['max_drawdown_pct']:>6.1f}% "
            f"{row['sharpe']:>7.2f} {row['calmar']:>7.2f} {tr:>7s} {wr:>20s}"
        )


def run_plateau(bars: list[dict], preset_name: str, start_str: str, end_str: str,
                fee: float, ann: float, tbill: dict[str, float] | None = None) -> dict:
    base = PRESETS[preset_name]
    mults = [0.8, 0.9, 1.0, 1.1, 1.2]
    fasts = [max(2, round(base['entry_fast'] * m)) for m in mults]
    slows = [max(5, round(base['entry_slow'] * m)) for m in mults]
    grid_pnl = np.zeros((len(fasts), len(slows)))
    grid_dd = np.zeros((len(fasts), len(slows)))
    grid_sh = np.zeros((len(fasts), len(slows)))
    bh_ret = None
    bh_sh = None
    for i, f_len in enumerate(fasts):
        for j, s_len in enumerate(slows):
            cfg = dict(base, entry_fast=f_len, entry_slow=s_len, exit_fast=f_len, exit_slow=s_len)
            r = backtest(
                bars, cfg,
                start_time=ts_ms(start_str),
                end_time=ts_ms(end_str) + 86_400_000 - 1,
                commission_pct=fee,
                cash_yield_series=tbill,
                annual_bars=ann,
            )
            grid_pnl[i, j] = r['total_return_pct']
            grid_dd[i, j] = r['max_drawdown_pct']
            grid_sh[i, j] = r['sharpe']
            bh_ret = r['buy_hold_return_pct']
            bh_sh = r['buy_hold_sharpe']
    beat_ret = int(np.sum(grid_pnl > bh_ret))
    beat_sh = int(np.sum(grid_sh > bh_sh))
    return {
        'fasts': fasts,
        'slows': slows,
        'grid_pnl': grid_pnl,
        'grid_dd': grid_dd,
        'grid_sh': grid_sh,
        'bh_ret': bh_ret,
        'bh_sh': bh_sh,
        'beat_ret_count': beat_ret,
        'beat_sh_count': beat_sh,
        'total_cells': len(fasts) * len(slows),
        'median_pnl': float(np.median(grid_pnl)),
        'median_dd': float(np.median(grid_dd)),
        'median_sharpe': float(np.median(grid_sh)),
    }


def make_charts(
    spy_bars, res_spy, res_spy_sma200,
    btc_bars, res_btc, res_btc_sma200,
    plat_spy_full, plat_btc_full, plat_btc_2020,
) -> None:
    docs_dir = ROOT / 'docs'
    docs_dir.mkdir(exist_ok=True)

    plt.rcParams.update({
        'figure.facecolor': '#0b1120',
        'axes.facecolor': '#0f172a',
        'axes.edgecolor': '#334155',
        'axes.labelcolor': '#e2e8f0',
        'xtick.color': '#94a3b8',
        'ytick.color': '#94a3b8',
        'text.color': '#e2e8f0',
        'grid.color': '#1e293b',
        'legend.facecolor': '#0f172a',
        'legend.edgecolor': '#334155',
    })

    def to_series(res, bars, start_str):
        s_eq = pd.Series(
            [v for _, v in res['equity_curve']],
            index=pd.to_datetime([t for t, _ in res['equity_curve']], unit='ms'),
        )
        start_t = ts_ms(start_str)
        end_t = ts_ms(END_DATE) + 86_400_000 - 1
        sub = [b for b in bars if start_t <= b['time'] <= end_t]
        s_bh = pd.Series(
            [10_000.0 * b['close'] / sub[0]['open'] for b in sub],
            index=pd.to_datetime([b['time'] for b in sub], unit='ms'),
        )
        return s_eq, s_bh

    # 1. Equity + Underwater Drawdown Curves
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5), gridspec_kw={'height_ratios': [2.2, 1]})
    specs = [
        ('SPY-3 (1x SPY + ^IRX T-bills, 0.05%/side, 2000–2026)', res_spy, res_spy_sma200, spy_bars, '2000-01-03', '#14b8a6'),
        ('BTC-1 (1x BTC-USD, 0.07%/side, 2015–2026)', res_btc, res_btc_sma200, btc_bars, '2015-01-01', '#f59e0b'),
    ]
    for col, (title, res, res_base, bars, start_str, color) in enumerate(specs):
        eq, bh = to_series(res, bars, start_str)
        base_eq, _ = to_series(res_base, bars, start_str)
        dd_eq = (eq / eq.cummax() - 1.0) * 100.0
        dd_bh = (bh / bh.cummax() - 1.0) * 100.0

        ax_top = axes[0, col]
        ax_top.plot(eq.index, eq.values, label=title.split(' ')[0], color=color, lw=2.0)
        ax_top.plot(base_eq.index, base_eq.values, label='SMA-200 baseline', color='#38bdf8', lw=1.3, ls='--', alpha=0.85)
        ax_top.plot(bh.index, bh.values, label='Buy & Hold', color='#94a3b8', lw=1.2, alpha=0.75)
        ax_top.set_yscale('log')
        ax_top.set_title(title, fontsize=11.5, fontweight='bold', pad=10)
        ax_top.set_ylabel('Equity ($10k start, log)')
        ax_top.grid(True, alpha=0.35)
        ax_top.legend(loc='upper left', fontsize=9)

        ax_bot = axes[1, col]
        ax_bot.fill_between(dd_bh.index, dd_bh.values, 0, color='#64748b', alpha=0.25, label='B&H DD')
        ax_bot.fill_between(dd_eq.index, dd_eq.values, 0, color=color, alpha=0.50, label='Strategy DD')
        ax_bot.set_ylabel('Drawdown %')
        ax_bot.grid(True, alpha=0.35)
        ax_bot.legend(loc='lower left', fontsize=9)

    fig.suptitle('EWMA + Volatility Breaker — Reproducible Equity & Drawdown Curves (Yahoo Finance + ^IRX)', fontsize=13, fontweight='bold', y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(docs_dir / 'equity_curves.png', dpi=150)
    plt.close(fig)

    # 2. Parameter Plateau Heatmaps (readable adaptive text contrast on viridis!)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    plat_specs = [
        ('SPY-3 ±20% (2000–2026)', plat_spy_full),
        ('BTC-1 ±20% (2015–2026)', plat_btc_full),
        ('BTC-1 ±20% (2020–2026)', plat_btc_2020),
    ]
    for ax, (title, p) in zip(axes, plat_specs):
        grid = p['grid_pnl']
        dd = p['grid_dd']
        vmin, vmax = float(np.min(grid)), float(np.max(grid))
        im = ax.imshow(grid, cmap='viridis', aspect='auto', vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(p['slows'])), p['slows'])
        ax.set_yticks(range(len(p['fasts'])), p['fasts'])
        ax.set_xlabel('Slow Length')
        ax.set_ylabel('Fast Length')
        ax.set_title(f"{title}\n({p['beat_ret_count']}/25 beat B&H +{p['bh_ret']:,.0f}%)", fontsize=10.5, fontweight='bold')
        span = max(1e-9, vmax - vmin)
        for i in range(len(p['fasts'])):
            for j in range(len(p['slows'])):
                val = grid[i, j]
                norm_v = (val - vmin) / span
                # Viridis luminance crosses readability threshold around normalized 0.55
                txt_color = '#0f172a' if norm_v > 0.55 else '#f8fafc'
                star = '*' if (i == 2 and j == 2) else ''
                ax.text(
                    j, i,
                    f"{star}+{val:,.0f}%\nDD {dd[i, j]:.0f}%",
                    ha='center', va='center',
                    color=txt_color, fontsize=8.2,
                    fontweight='bold' if star else 'normal',
                )
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label('Total PnL %', fontsize=8.5)

    fig.suptitle('Parameter Sensitivity Plateaus (±20% Around Published Fast/Slow Lengths; * = Preset)', fontsize=12.5, fontweight='bold', y=1.01)
    plt.tight_layout()
    fig.savefig(docs_dir / 'plateau_heatmaps.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'\nSaved charts to {docs_dir / "equity_curves.png"} and {docs_dir / "plateau_heatmaps.png"}')


def main() -> None:
    print(f'Fetching public Yahoo Finance data (capped at {END_DATE})...')
    spy_bars = fetch_bars('SPY', '1999-01-01')
    sso_bars = fetch_bars('SSO', '2006-06-21')
    tbill = fetch_tbill_series('1999-01-01')
    btc_bars = fetch_bars('BTC-USD', '2014-09-17')
    eth_bars = fetch_bars('ETH-USD', '2017-11-09')
    bnb_bars = fetch_bars('BNB-USD', '2017-11-09')
    sol_bars = fetch_bars('SOL-USD', '2020-04-10')

    end_ts = ts_ms(END_DATE) + 86_400_000 - 1

    # --- 1. SPY-3 Full Period (2000-01-03 .. 2026-11-30) ---
    spy_start = ts_ms('2000-01-03')
    res_spy = backtest(spy_bars, PRESETS['SPY-3'], start_time=spy_start, end_time=end_ts, commission_pct=0.05, cash_yield_series=tbill, annual_bars=252.0)
    res_spy_nocash = backtest(spy_bars, PRESETS['SPY-3'], start_time=spy_start, end_time=end_ts, commission_pct=0.05, rf_series=tbill, annual_bars=252.0)
    res_spy_nobrk = backtest(spy_bars, dict(PRESETS['SPY-3'], breaker_vol=10.0), start_time=spy_start, end_time=end_ts, commission_pct=0.05, cash_yield_series=tbill, annual_bars=252.0)
    res_spy_sma200 = backtest_sma_filter(spy_bars, 200, start_time=spy_start, end_time=end_ts, commission_pct=0.05, cash_yield_series=tbill, annual_bars=252.0)
    res_spy_50_200 = backtest_sma_cross(spy_bars, 50, 200, start_time=spy_start, end_time=end_ts, commission_pct=0.05, cash_yield_series=tbill, annual_bars=252.0)

    spy_rows = [
        fmt_row('SPY-3 (1x SPY + ^IRX T-bills)', res_spy),
        fmt_row('SPY-3 (1x SPY, 0% cash yield)', res_spy_nocash),
        fmt_row('SPY-3 (Breaker OFF + T-bills)', res_spy_nobrk),
        fmt_row('Baseline: SMA-200 (+ T-bills)', res_spy_sma200),
        fmt_row('Baseline: SMA-50/200 (+ T-bills)', res_spy_50_200),
        fmt_row('Benchmark: 1x SPY Buy & Hold', res_spy, is_bh=True),
    ]
    print_table('SPY Equities (0.05%/side, Yahoo Total Return)', spy_rows)

    # --- 2. SPY Non-Overlapping Sub-Periods ---
    spy_sub1 = backtest(spy_bars, PRESETS['SPY-3'], start_time=ts_ms('2000-01-03'), end_time=ts_ms('2012-12-31') + 86_400_000 - 1, commission_pct=0.05, cash_yield_series=tbill, annual_bars=252.0)
    spy_sub2 = backtest(spy_bars, PRESETS['SPY-3'], start_time=ts_ms('2013-01-02'), end_time=end_ts, commission_pct=0.05, cash_yield_series=tbill, annual_bars=252.0)
    print_table('SPY Non-Overlapping Sub-Periods (+ ^IRX T-bills, 0.05%/side)', [
        fmt_row('SPY-3 (2000–2012)', spy_sub1),
        fmt_row('SPY B&H (2000–2012)', spy_sub1, is_bh=True),
        fmt_row('SPY-3 (2013–2026)', spy_sub2),
        fmt_row('SPY B&H (2013–2026)', spy_sub2, is_bh=True),
    ])

    # --- 3. Live SSO Era (2006-06-21 .. 2026-11-30) ---
    sso_start = ts_ms('2006-06-21')
    res_sso = backtest(sso_bars, PRESETS['SPY-3'], signal_bars=spy_bars, start_time=sso_start, end_time=end_ts, commission_pct=0.10, cash_yield_series=tbill, annual_bars=252.0)
    res_spy_sso_era = backtest(spy_bars, PRESETS['SPY-3'], start_time=sso_start, end_time=end_ts, commission_pct=0.05, cash_yield_series=tbill, annual_bars=252.0)
    print_table('Live SSO Leveraged Sleeve (2006-06-21 .. 2026-11-30, 0.10%/side on SSO)', [
        fmt_row('SPY-3 (SPY -> 2x SSO + T-bills)', res_sso),
        fmt_row('Benchmark: 2x SSO Buy & Hold', res_sso, is_bh=True),
        fmt_row('SPY-3 (1x SPY + T-bills, same era)', res_spy_sso_era),
        fmt_row('Benchmark: 1x SPY Buy & Hold', res_spy_sso_era, is_bh=True),
    ])

    # --- 4. BTC-1 Full Period (2015-01-01 .. 2026-11-30, 0.07%/side) ---
    btc_start = ts_ms('2015-01-01')
    res_btc = backtest(btc_bars, PRESETS['BTC-1'], start_time=btc_start, end_time=end_ts, commission_pct=0.07, annual_bars=365.0)
    res_btc_nobrk = backtest(btc_bars, dict(PRESETS['BTC-1'], breaker_vol=10.0), start_time=btc_start, end_time=end_ts, commission_pct=0.07, annual_bars=365.0)
    res_btc_sma200 = backtest_sma_filter(btc_bars, 200, start_time=btc_start, end_time=end_ts, commission_pct=0.07, annual_bars=365.0)
    res_btc_50_200 = backtest_sma_cross(btc_bars, 50, 200, start_time=btc_start, end_time=end_ts, commission_pct=0.07, annual_bars=365.0)

    print_table('BTC-USD Spot (0.07%/side, 0% cash yield, Yahoo Finance)', [
        fmt_row('BTC-1 (1x BTC-USD, 0.07%/side)', res_btc),
        fmt_row('BTC-1 (Breaker OFF, 0.07%/side)', res_btc_nobrk),
        fmt_row('Baseline: SMA-200 (0.07%/side)', res_btc_sma200),
        fmt_row('Baseline: SMA-50/200 (0.07%/side)', res_btc_50_200),
        fmt_row('Benchmark: 1x BTC-USD Buy & Hold', res_btc, is_bh=True),
    ])

    # --- 5. BTC Non-Overlapping Sub-Periods ---
    btc_sub1 = backtest(btc_bars, PRESETS['BTC-1'], start_time=ts_ms('2015-01-01'), end_time=ts_ms('2019-12-31') + 86_400_000 - 1, commission_pct=0.07, annual_bars=365.0)
    btc_sub2 = backtest(btc_bars, PRESETS['BTC-1'], start_time=ts_ms('2020-01-01'), end_time=end_ts, commission_pct=0.07, annual_bars=365.0)
    btc_sub2_nobrk = backtest(btc_bars, dict(PRESETS['BTC-1'], breaker_vol=10.0), start_time=ts_ms('2020-01-01'), end_time=end_ts, commission_pct=0.07, annual_bars=365.0)
    print_table('BTC-USD Non-Overlapping Sub-Periods (0.07%/side)', [
        fmt_row('BTC-1 (2015–2019)', btc_sub1),
        fmt_row('BTC B&H (2015–2019)', btc_sub1, is_bh=True),
        fmt_row('BTC-1 (2020–2026)', btc_sub2),
        fmt_row('BTC-1 Breaker OFF (2020–2026)', btc_sub2_nobrk),
        fmt_row('BTC B&H (2020–2026)', btc_sub2, is_bh=True),
    ])

    # --- 6. Cross-Asset Transfer (Untouched BTC-1 params on ETH, BNB, SOL) ---
    cross_rows = []
    for sym, bars, start_s in [
        ('ETH-USD', eth_bars, '2020-01-01'),
        ('BNB-USD', bnb_bars, '2020-01-01'),
        ('SOL-USD', sol_bars, '2020-10-01'),
    ]:
        r = backtest(bars, PRESETS['BTC-1'], start_time=ts_ms(start_s), end_time=end_ts, commission_pct=0.07, annual_bars=365.0)
        cross_rows.append(fmt_row(f'BTC-1 on {sym}', r))
        cross_rows.append(fmt_row(f'{sym} Buy & Hold', r, is_bh=True))
    print_table('Untouched BTC-1 Parameters Applied to Other Crypto Assets (0.07%/side)', cross_rows)

    # --- 7. Parameter Sensitivity Plateaus (±20% 5x5 grid) ---
    plat_spy_full = run_plateau(spy_bars, 'SPY-3', '2000-01-03', END_DATE, 0.05, 252.0, tbill)
    plat_spy_2013 = run_plateau(spy_bars, 'SPY-3', '2013-01-02', END_DATE, 0.05, 252.0, tbill)
    plat_btc_full = run_plateau(btc_bars, 'BTC-1', '2015-01-01', END_DATE, 0.07, 365.0)
    plat_btc_2020 = run_plateau(btc_bars, 'BTC-1', '2020-01-01', END_DATE, 0.07, 365.0)

    print('\n=== Parameter Plateaus (±20% 5x5 Fast/Slow Grid) ===')
    for label, p in [
        ('SPY-3 (2000–2026)', plat_spy_full),
        ('SPY-3 (2013–2026)', plat_spy_2013),
        ('BTC-1 (2015–2026)', plat_btc_full),
        ('BTC-1 (2020–2026)', plat_btc_2020),
    ]:
        print(
            f"  {label:<20s}: {p['beat_ret_count']:2d}/25 beat B&H return (+{p['bh_ret']:,.1f}%), "
            f"{p['beat_sh_count']:2d}/25 beat B&H Sharpe ({p['bh_sh']:.2f}) | "
            f"median PnL +{p['median_pnl']:,.1f}%, median DD {p['median_dd']:.1f}%, median Sharpe {p['median_sharpe']:.2f}"
        )

    make_charts(
        spy_bars, res_spy, res_spy_sma200,
        btc_bars, res_btc, res_btc_sma200,
        plat_spy_full, plat_btc_full, plat_btc_2020,
    )


if __name__ == '__main__':
    main()
