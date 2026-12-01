"""Simple transparent causal trend-following baselines for honest benchmarking.

Both baselines execute strictly with the same causal next-open fills, commission
model, idle cash yield, and excess-return Sharpe calculation as `ewma_vb.backtest`.
"""
from .engine import MovingAverage, _compute_curve_metrics, _daily_rf_lookup, _ts_to_date, wilson_ci95


def _run_boolean_baseline(
    bars: list[dict],
    signal_fn,
    *,
    start_time: int | None = None,
    end_time: int | None = None,
    initial_capital: float = 10_000.0,
    commission_pct: float = 0.0,
    cash_yield_annual: float = 0.0,
    cash_yield_series: dict[str, float] | None = None,
    annual_bars: float = 365.0,
) -> dict:
    fee_rate = commission_pct / 100.0
    cash = float(initial_capital)
    pos = 0
    qty = 0.0
    entry_price = 0.0
    entry_fee = 0.0
    pending: str | None = None
    pending_qty = 0.0

    equity_curve: list[tuple[int, float]] = []
    bh_curve: list[tuple[int, float]] = []
    rf_daily_list: list[float] = []
    trades: list[dict] = []
    bars_in_market = 0
    last_ann_rf = 0.0
    bh_first: float | None = None

    for bar in bars:
        want_long = signal_fn(bar)
        t = bar['time']
        if end_time is not None and t > end_time:
            break
        if start_time is not None and t < start_time:
            _, last_ann_rf = _daily_rf_lookup(t, cash_yield_series, last_ann_rf, cash_yield_annual, annual_bars)
            continue

        o, c = float(bar['open']), float(bar['close'])
        daily_rf, last_ann_rf = _daily_rf_lookup(t, cash_yield_series, last_ann_rf, cash_yield_annual, annual_bars)
        rf_daily_list.append(daily_rf)
        if bh_first is None:
            bh_first = o
        bh_curve.append((t, float(initial_capital) * (c / bh_first)))

        if pending == 'close' and pos == 1:
            gross = qty * (o - entry_price)
            ex_fee = abs(qty * o) * fee_rate
            cash += gross - ex_fee
            trades.append({'exit_time': t, 'net_pnl': gross - ex_fee - entry_fee})
            pos = 0
            qty = 0.0
        elif pending == 'long' and pos == 0 and pending_qty > 0.0:
            op_fee = pending_qty * o * fee_rate
            cash -= op_fee
            pos = 1
            qty = pending_qty
            entry_price = o
            entry_fee = op_fee
        pending = None
        pending_qty = 0.0

        if pos == 0 and daily_rf > 0.0:
            cash *= 1.0 + daily_rf
        elif pos == 1:
            bars_in_market += 1

        mark = cash + (qty * (c - entry_price) if pos == 1 else 0.0)
        equity_curve.append((t, mark))

        if want_long is True and pos == 0 and c > 0.0 and mark > 0.0:
            pending = 'long'
            pending_qty = mark / c
        elif want_long is False and pos == 1:
            pending = 'close'

    m = _compute_curve_metrics(equity_curve, rf_daily_list, float(initial_capital), annual_bars)
    wins = [tr for tr in trades if tr['net_pnl'] > 0]
    losses = [tr for tr in trades if tr['net_pnl'] < 0]
    gw = sum(tr['net_pnl'] for tr in wins)
    gl = abs(sum(tr['net_pnl'] for tr in losses))
    pf = (gw / gl) if gl > 0 else (float('inf') if gw > 0 else 0.0)
    n_bars = len(equity_curve)
    return {
        'start_date': _ts_to_date(equity_curve[0][0]) if equity_curve else None,
        'end_date': _ts_to_date(equity_curve[-1][0]) if equity_curve else None,
        'total_return_pct': m['total_return_pct'],
        'cagr_pct': m['cagr_pct'],
        'ann_vol_pct': m['ann_vol_pct'],
        'max_drawdown_pct': m['max_drawdown_pct'],
        'sharpe': m['sharpe'],
        'calmar': m['calmar'],
        'closed_trades': len(trades),
        'open_trades': 1 if pos != 0 else 0,
        'win_rate_pct': (100.0 * len(wins) / len(trades)) if trades else 0.0,
        'win_rate_ci95': wilson_ci95(len(wins), len(trades)),
        'profit_factor': pf,
        'exposure_pct': (100.0 * bars_in_market / n_bars) if n_bars else 0.0,
        'trades': trades,
        'equity_curve': equity_curve,
        'bh_curve': bh_curve,
        'rf_daily': rf_daily_list,
    }


def backtest_sma_filter(bars: list[dict], length: int = 200, **kwargs) -> dict:
    """Classic price > SMA(length) long/flat baseline (next-open execution)."""
    ma = MovingAverage('SMA', length)

    def sig(bar: dict) -> bool | None:
        c = float(bar['close'])
        v = ma.step(c)
        return None if v is None else (c > v)

    return _run_boolean_baseline(bars, sig, **kwargs)


def backtest_sma_cross(bars: list[dict], fast: int = 50, slow: int = 200, **kwargs) -> dict:
    """Classic SMA(fast) > SMA(slow) Golden Cross long/flat baseline (next-open execution)."""
    ma_f = MovingAverage('SMA', fast)
    ma_s = MovingAverage('SMA', slow)

    def sig(bar: dict) -> bool | None:
        c = float(bar['close'])
        vf = ma_f.step(c)
        vs = ma_s.step(c)
        return None if (vf is None or vs is None) else (vf > vs)

    return _run_boolean_baseline(bars, sig, **kwargs)
