"""Core causal engine for the EWMA + Volatility Breaker trend model.

Zero external dependencies (Python standard library only). Moving averages,
population standard deviation, crossover rules, volatility breaker cooldowns,
and next-open order execution follow TradingView Pine Script v6 semantics:
  - Signals are evaluated strictly at bar close.
  - Market orders fill at the next bar's open (zero lookahead).
  - Volatility breaker triggers when close < filterMA, 5-bar filter slope < 0,
    and 20-bar population stdev of 1-bar close returns > breaker_vol.
"""
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import math


MA_TYPES = (
    'SMA',
    'EMA',
    'SMMA (RMA)',
    'WMA',
    'VWMA',
    'DEMA',
    'HMA',
    'Carver EWMA',
    'Carver EWMA Finite',
)

PRESETS = {
    'SPY-3': {
        'market': 'SPY (1D)',
        'ma_type': 'EMA',
        'entry_fast': 50,
        'entry_slow': 150,
        'exit_fast': 50,
        'exit_slow': 150,
        'filter_length': 90,
        'breaker_vol': 0.0125,
        'breaker_block': 3,
        'source': 'close',
        'direction': 'long_only',
    },
    'BTC-1': {
        'market': 'BTC-USD (1D)',
        'ma_type': 'DEMA',
        'entry_fast': 20,
        'entry_slow': 80,
        'exit_fast': 20,
        'exit_slow': 80,
        'filter_length': 50,
        'breaker_vol': 0.03,
        'breaker_block': 3,
        'source': 'close',
        'direction': 'long_only',
    },
}

_MS_PER_YEAR = 365.25 * 86_400_000.0


def _ts_to_date(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime('%Y-%m-%d')


def wilson_ci95(wins: int, total: int) -> tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion (in percent)."""
    if total <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = wins / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)) / denom
    return (max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0))


def _hma_lengths(length: int) -> tuple[int, int]:
    return max(1, math.floor(length / 2 + 0.5)), max(1, math.floor(math.sqrt(length)))


def _finite_weights(length: int) -> list[float]:
    alpha = 2.0 / (length + 1)
    weights = [1.0]
    for i in range(1, length):
        weights.append(weights[i - 1] * (1.0 - alpha))
    return weights


def _source_value(bar: dict, source: str) -> float:
    o, h, l, c = float(bar['open']), float(bar['high']), float(bar['low']), float(bar['close'])
    return {
        'open': o,
        'high': h,
        'low': l,
        'hl2': (h + l) / 2.0,
        'hlc3': (h + l + c) / 3.0,
        'ohlc4': (o + h + l + c) / 4.0,
        'hlcc4': (h + l + c + c) / 4.0,
    }.get(source, c)


def pine_stdev(values: list[float | None], length: int) -> float | None:
    """Population standard deviation matching TradingView's ta.stdev()."""
    if len(values) < length or any(v is None for v in values):
        return None
    mean = 0.0
    for v in reversed(values):
        mean += v / length
    sq = 0.0
    for v in reversed(values):
        d = v - mean
        if abs(d) <= 1e-10:
            d = 0.0
        sq += d * d
    return math.sqrt(sq / length)


class _Window:
    def __init__(self, length: int):
        self.length = length
        self.values: deque[float | None] = deque(maxlen=length)

    def push(self, x: float | None) -> None:
        self.values.append(x)

    def sma(self) -> float | None:
        if len(self.values) < self.length:
            return None
        acc = 0.0
        for v in reversed(self.values):
            if v is None:
                return None
            acc += v / self.length
        return acc

    def wma(self) -> float | None:
        if len(self.values) < self.length:
            return None
        norm = 0
        acc = 0.0
        n = self.length
        for i, v in enumerate(reversed(self.values)):
            if v is None:
                return None
            w = (n - i) * n
            norm += w
            acc += v * w
        return acc / norm


class MovingAverage:
    """Streaming single-bar moving average matching Pine Script definitions."""

    def __init__(self, kind: str, length: int):
        if kind not in MA_TYPES:
            raise ValueError(f'Unknown MA type: {kind}')
        self.kind = kind
        self.length = int(length)
        self.prev: float | None = None
        self.window = _Window(self.length) if kind in ('SMA', 'WMA', 'EMA', 'SMMA (RMA)', 'Carver EWMA Finite') else None
        self.weights = _finite_weights(self.length) if kind == 'Carver EWMA Finite' else None
        self.children: dict[str, MovingAverage] = {}
        if kind == 'VWMA':
            self.children = {'a': MovingAverage('SMA', self.length), 'b': MovingAverage('SMA', self.length)}
        elif kind == 'DEMA':
            self.children = {'e1': MovingAverage('EMA', self.length), 'e2': MovingAverage('EMA', self.length)}
        elif kind == 'HMA':
            half, root = _hma_lengths(self.length)
            self.children = {
                'half': MovingAverage('WMA', half),
                'full': MovingAverage('WMA', self.length),
                'root': MovingAverage('WMA', root),
            }

    def step(self, x: float | None, volume: float | None = None) -> float | None:
        k = self.kind
        if k == 'SMA':
            self.window.push(x)
            return self.window.sma()
        if k == 'WMA':
            self.window.push(x)
            return self.window.wma()
        if k in ('EMA', 'SMMA (RMA)'):
            self.window.push(x)
            alpha = 2.0 / (self.length + 1) if k == 'EMA' else 1.0 / self.length
            if self.prev is None:
                val = self.window.sma()
            else:
                val = None if x is None else alpha * x + (1.0 - alpha) * self.prev
            self.prev = val
            return val
        if k == 'Carver EWMA':
            alpha = 2.0 / (self.length + 1)
            val = x if self.prev is None else (self.prev if x is None else alpha * x + (1.0 - alpha) * self.prev)
            self.prev = val
            return val
        if k == 'Carver EWMA Finite':
            self.window.push(x)
            s = 0.0
            ws = 0.0
            for i, v in enumerate(reversed(self.window.values)):
                if v is not None:
                    s += v * self.weights[i]
                    ws += self.weights[i]
            return s / ws if ws != 0.0 else None
        if k == 'VWMA':
            a = self.children['a'].step(None if x is None or volume is None else x * volume)
            b = self.children['b'].step(volume)
            return None if a is None or b is None or b == 0.0 else a / b
        if k == 'DEMA':
            e1 = self.children['e1'].step(x)
            e2 = self.children['e2'].step(e1)
            return None if e1 is None or e2 is None else 2.0 * e1 - e2
        if k == 'HMA':
            a = self.children['half'].step(x)
            b = self.children['full'].step(x)
            return self.children['root'].step(None if a is None or b is None else 2.0 * a - b)
        raise ValueError(f'Unknown MA type: {k}')


@dataclass(frozen=True)
class SignalRow:
    long_condition: bool
    short_condition: bool
    breaker_trigger: bool
    blocked: bool
    vol20: float | None


class EWMAEngine:
    """Bar-by-bar causal signal generator for EWMA + Volatility Breaker."""

    def __init__(
        self,
        ma_type: str = 'EMA',
        entry_fast: int = 50,
        entry_slow: int = 150,
        exit_fast: int = 50,
        exit_slow: int = 150,
        filter_length: int = 90,
        breaker_vol: float = 0.0125,
        breaker_block: int = 3,
        source: str = 'close',
        direction: str = 'long_only',
    ):
        self.ma_type = ma_type
        self.lengths = (int(entry_fast), int(entry_slow), int(exit_fast), int(exit_slow))
        self.filter_length = int(filter_length)
        self.breaker_vol = float(breaker_vol)
        self.breaker_block = int(breaker_block)
        self.source = source
        self.direction = direction
        self.on_close = source == 'close'

        self.lines = {n: MovingAverage(ma_type, n) for n in set(self.lengths)}
        self.filter_ma = self.lines.get(self.filter_length) if self.on_close else None
        self.shared_filter = self.filter_ma is not None
        if self.filter_ma is None:
            self.filter_ma = MovingAverage(ma_type, self.filter_length)

        self.prev_close: float | None = None
        self.cooldown = 0
        self.returns: deque[float | None] = deque(maxlen=20)
        self.filters: deque[float | None] = deque(maxlen=6)
        self.previous: dict[int, float | None] = {}

    def step(self, bar: dict) -> SignalRow:
        close = float(bar['close'])
        volume = float(bar.get('volume', 0.0))
        src = close if self.on_close else _source_value(bar, self.source)

        values = {n: ma.step(src, volume) for n, ma in self.lines.items()}
        sewma = values[self.filter_length] if self.shared_filter else self.filter_ma.step(close, volume)

        self.returns.append(None if not self.prev_close else close / self.prev_close - 1.0)
        self.filters.append(sewma)

        vol20 = pine_stdev(list(self.returns), 20)
        slope_neg = (
            len(self.filters) == 6
            and self.filters[-1] is not None
            and self.filters[0] is not None
            and (self.filters[-1] - self.filters[0]) < 0.0
        )
        trigger = (
            sewma is not None
            and close < sewma
            and slope_neg
            and vol20 is not None
            and vol20 > self.breaker_vol
        )

        if self.cooldown > 0:
            self.cooldown -= 1
        if trigger:
            self.cooldown = self.breaker_block
        blocked = self.cooldown > 0

        l1, l2, l3, l4 = self.lengths
        p1, p2 = self.previous.get(l1), self.previous.get(l2)
        c1, c2 = values.get(l1), values.get(l2)
        cross_up = None not in (p1, p2, c1, c2) and c1 > c2 and p1 <= p2

        p3, p4 = self.previous.get(l3), self.previous.get(l4)
        c3, c4 = values.get(l3), values.get(l4)
        cross_dn = None not in (p3, p4, c3, c4) and c3 < c4 and p3 >= p4

        self.previous = values
        self.prev_close = close
        return SignalRow(
            long_condition=cross_up and not blocked,
            short_condition=cross_dn,
            breaker_trigger=trigger,
            blocked=blocked,
            vol20=vol20,
        )


def _compute_curve_metrics(
    curve: list[tuple[int, float]],
    rf_daily: list[float],
    initial_capital: float,
    annual_bars: float,
) -> dict:
    """Compute consistent Total Return, CAGR, Ann Vol, Excess Sharpe, Max DD, and Calmar."""
    n = len(curve)
    if n == 0:
        return {
            'total_return_pct': 0.0,
            'cagr_pct': 0.0,
            'ann_vol_pct': 0.0,
            'max_drawdown_pct': 0.0,
            'sharpe': 0.0,
            'calmar': 0.0,
        }

    final_eq = curve[-1][1]
    total_return_pct = (final_eq / initial_capital - 1.0) * 100.0

    # Calendar-year CAGR guarantees exact consistency with Total Return %
    elapsed_ms = curve[-1][0] - curve[0][0]
    years = elapsed_ms / _MS_PER_YEAR if elapsed_ms > 0 else max(1e-9, (n - 1) / annual_bars)
    if years > 0.0 and final_eq > 0.0:
        cagr_pct = ((final_eq / initial_capital) ** (1.0 / years) - 1.0) * 100.0
    else:
        cagr_pct = 0.0

    peak = initial_capital
    max_dd = 0.0
    for _, eq in curve:
        peak = max(peak, eq)
        if peak > 0.0:
            max_dd = max(max_dd, (peak - eq) / peak * 100.0)

    raw_rets = []
    excess_rets = []
    for i in range(1, n):
        prev_eq = curve[i - 1][1]
        if prev_eq > 0.0:
            r = curve[i][1] / prev_eq - 1.0
            rf = rf_daily[i] if i < len(rf_daily) else 0.0
            raw_rets.append(r)
            excess_rets.append(r - rf)

    if len(raw_rets) > 1:
        mean_raw = sum(raw_rets) / len(raw_rets)
        var_raw = sum((r - mean_raw) ** 2 for r in raw_rets) / (len(raw_rets) - 1)
        ann_vol_pct = math.sqrt(var_raw) * math.sqrt(annual_bars) * 100.0

        mean_ex = sum(excess_rets) / len(excess_rets)
        var_ex = sum((r - mean_ex) ** 2 for r in excess_rets) / (len(excess_rets) - 1)
        sharpe = (mean_ex / math.sqrt(var_ex)) * math.sqrt(annual_bars) if var_ex > 1e-18 else 0.0
    else:
        ann_vol_pct = 0.0
        sharpe = 0.0

    calmar = (cagr_pct / max_dd) if max_dd > 1e-9 else 0.0
    return {
        'total_return_pct': total_return_pct,
        'cagr_pct': cagr_pct,
        'ann_vol_pct': ann_vol_pct,
        'max_drawdown_pct': max_dd,
        'sharpe': sharpe,
        'calmar': calmar,
    }


def _daily_rf_lookup(
    ts_ms: int,
    cash_yield_series: dict[str, float] | None,
    last_ann_rate: float,
    cash_yield_annual: float,
    annual_bars: float,
) -> tuple[float, float]:
    """Return (daily_rf_rate, updated_last_ann_rate) with forward-fill on series."""
    if cash_yield_series is not None:
        day = _ts_to_date(ts_ms)
        ann = cash_yield_series.get(day, last_ann_rate)
        ann = max(0.0, float(ann))
        daily = (1.0 + ann) ** (1.0 / annual_bars) - 1.0 if ann > 0.0 else 0.0
        return daily, ann
    if cash_yield_annual:
        ann = max(0.0, float(cash_yield_annual))
        return (1.0 + ann) ** (1.0 / annual_bars) - 1.0, ann
    return 0.0, 0.0


def backtest(
    bars: list[dict],
    params: dict,
    *,
    signal_bars: list[dict] | None = None,
    sync_initial_position: bool = False,
    start_time: int | None = None,
    end_time: int | None = None,
    initial_capital: float = 10_000.0,
    commission_pct: float = 0.0,
    cash_yield_annual: float = 0.0,
    cash_yield_series: dict[str, float] | None = None,
    rf_series: dict[str, float] | None = None,
    leverage: float = 1.0,
    annual_bars: float = 365.0,
) -> dict:
    """Causal next-open backtest with 100% equity sizing at signal close.

    Parameters
    ----------
    bars : execution OHLCV bars (list of dicts with time/open/high/low/close/volume).
    params : dict of EWMAEngine parameters (e.g. PRESETS['SPY-3'] or PRESETS['BTC-1']).
    signal_bars : optional separate OHLCV bars for generating signals (e.g. SPY signals
        executed on SSO bars). Matched to `bars` by UTC calendar date (YYYY-MM-DD).
    sync_initial_position : if True, tracks the continuous signal position on all bars
        prior to the first evaluated execution bar and, if already in a position at the
        start of the evaluation window, enters at the first execution bar's open (paying
        normal entry commission) rather than sitting cold-flat until the next crossover.
    start_time / end_time : optional inclusive ms timestamp bounds. Indicators always
        warm up on all earlier bars; orders only execute inside [start_time, end_time].
    commission_pct : one-way fee in percent (e.g. 0.05 for 5 bps, 0.07 for 7 bps).
    cash_yield_annual : optional constant annualized risk-free rate earned while flat.
    cash_yield_series : optional dict mapping 'YYYY-MM-DD' -> annualized decimal yield
        earned on idle cash (e.g. Yahoo ^IRX / 100). Forward-fills missing dates.
    rf_series : optional dict mapping 'YYYY-MM-DD' -> annualized risk-free rate subtracted
        when computing excess-return Sharpe. Defaults to `cash_yield_series` if omitted.
    leverage : exposure multiplier while in a position (default 1.0).
    annual_bars : bars per year for volatility/Sharpe/daily yield (252 equities, 365 crypto).
    """
    cfg = {k: v for k, v in params.items() if k != 'market'}
    engine = EWMAEngine(**cfg)
    both = cfg.get('direction', 'long_only') == 'long_short'
    fee_rate = commission_pct / 100.0

    # If signal_bars is separate, drive the engine on signal_bars and map to execution bars by date.
    if signal_bars is not None:
        exec_by_day = {_ts_to_date(b['time']): b for b in bars}
        stream = [(sb, exec_by_day.get(_ts_to_date(sb['time']))) for sb in signal_bars]
    else:
        stream = [(b, b) for b in bars]

    cash = float(initial_capital)
    pos = 0
    qty = 0.0
    entry_price = 0.0
    entry_time = None
    entry_fee = 0.0
    pending: list[tuple[str, float, str]] = []

    peak = float(initial_capital)
    max_dd_intra = 0.0
    equity_curve: list[tuple[int, float]] = []
    bh_curve: list[tuple[int, float]] = []
    rf_daily_list: list[float] = []
    trades: list[dict] = []
    bars_in_market = 0
    last_ann_cash = 0.0
    last_ann_rf = 0.0
    effective_rf_series = rf_series if rf_series is not None else cash_yield_series
    bh_first: float | None = None
    # Track continuous pre-window signal position (used only when sync_initial_position=True)
    shadow_pos = 0
    shadow_pending: list[str] = []
    started = False

    def close_position(fill_price: float, fill_time: int, reason: str) -> None:
        nonlocal cash, pos, qty, entry_price, entry_time, entry_fee
        gross = qty * (fill_price - entry_price) * pos
        exit_fee = abs(qty * fill_price) * fee_rate
        net = gross - exit_fee
        cash += net
        trades.append({
            'side': 'long' if pos == 1 else 'short',
            'entry_time': entry_time,
            'exit_time': fill_time,
            'entry_price': entry_price,
            'exit_price': fill_price,
            'net_pnl': net - entry_fee,
            'return_pct': ((fill_price / entry_price - 1.0) * pos * leverage) * 100.0,
            'reason': reason,
        })
        pos = 0
        qty = 0.0
        entry_price = 0.0
        entry_time = None
        entry_fee = 0.0

    for sig_bar, exec_bar in stream:
        # Advance shadow state at this bar's open before stepping current close signal
        for sp in shadow_pending:
            if sp == 'close_long' and shadow_pos == 1:
                shadow_pos = 0
            elif sp == 'close_short' and shadow_pos == -1:
                shadow_pos = 0
            elif sp == 'long':
                shadow_pos = 1
            elif sp == 'short':
                shadow_pos = -1
        shadow_pending = []

        sig = engine.step(sig_bar)

        def _queue_shadow() -> None:
            if sig.breaker_trigger and shadow_pos == 1:
                shadow_pending.append('close_long')
            if sig.long_condition:
                if shadow_pos == -1:
                    shadow_pending.append('close_short')
                if shadow_pos != 1:
                    shadow_pending.append('long')
            if sig.short_condition:
                if shadow_pos == 1:
                    shadow_pending.append('close_long')
                if both and shadow_pos != -1:
                    shadow_pending.append('short')

        if exec_bar is None:
            _queue_shadow()
            continue
        t = exec_bar['time']
        if end_time is not None and t > end_time:
            break
        if start_time is not None and t < start_time:
            _, last_ann_cash = _daily_rf_lookup(t, cash_yield_series, last_ann_cash, cash_yield_annual, annual_bars)
            _, last_ann_rf = _daily_rf_lookup(t, effective_rf_series, last_ann_rf, cash_yield_annual if rf_series is None else 0.0, annual_bars)
            _queue_shadow()
            continue

        o, h, l, c = (
            float(exec_bar['open']),
            float(exec_bar['high']),
            float(exec_bar['low']),
            float(exec_bar['close']),
        )
        daily_cash, last_ann_cash = _daily_rf_lookup(t, cash_yield_series, last_ann_cash, cash_yield_annual, annual_bars)
        daily_rf, last_ann_rf = _daily_rf_lookup(t, effective_rf_series, last_ann_rf, cash_yield_annual if rf_series is None else 0.0, annual_bars)
        rf_daily_list.append(daily_rf)

        if not started:
            started = True
            if sync_initial_position and shadow_pos != 0 and o > 0.0:
                q_sync = float(initial_capital) * leverage / o
                open_fee = q_sync * o * fee_rate
                cash -= open_fee
                pos = shadow_pos
                qty = q_sync
                entry_price = o
                entry_time = t
                entry_fee = open_fee

        if bh_first is None:
            bh_first = o
        bh_curve.append((t, float(initial_capital) * (c / bh_first)))

        # Fill orders queued at the previous bar's close at this bar's open.
        for order, q_target, reason in pending:
            if (order == 'close_long' and pos == 1) or (order == 'close_short' and pos == -1):
                close_position(o, t, reason)
            elif (order == 'long' and pos != 1) or (order == 'short' and pos != -1):
                if pos != 0:
                    close_position(o, t, 'reversal')
                side = 1 if order == 'long' else -1
                if q_target > 0.0:
                    open_fee = q_target * o * fee_rate
                    cash -= open_fee
                    pos = side
                    qty = q_target
                    entry_price = o
                    entry_time = t
                    entry_fee = open_fee
        pending = []

        if pos == 0 and daily_cash > 0.0:
            cash *= 1.0 + daily_cash
        elif pos != 0:
            bars_in_market += 1

        mark = cash + (qty * (c - entry_price) * pos if pos != 0 else 0.0)
        peak = max(peak, mark)
        if peak > 0.0:
            worst_px = l if pos == 1 else (h if pos == -1 else c)
            worst_eq = cash + (qty * (worst_px - entry_price) * pos if pos != 0 else 0.0)
            max_dd_intra = max(max_dd_intra, (peak - worst_eq) / peak * 100.0)
        equity_curve.append((t, mark))

        # Queue new orders at this close, sized at 100% of current equity * leverage.
        size = max(0.0, mark) * leverage / c if c > 0.0 else 0.0
        if sig.breaker_trigger and pos == 1:
            pending.append(('close_long', 0.0, 'breaker'))
        if sig.long_condition:
            if pos == -1:
                pending.append(('close_short', 0.0, 'entry_crossover'))
            if pos != 1 and size > 0.0:
                pending.append(('long', size, 'long'))
        if sig.short_condition:
            if pos == 1:
                pending.append(('close_long', 0.0, 'exit_crossunder'))
            if both and pos != -1 and size > 0.0:
                pending.append(('short', size, 'short'))

    strat_m = _compute_curve_metrics(equity_curve, rf_daily_list, float(initial_capital), annual_bars)
    bh_m = _compute_curve_metrics(bh_curve, rf_daily_list, float(initial_capital), annual_bars)

    wins = [tr for tr in trades if tr['net_pnl'] > 0]
    losses = [tr for tr in trades if tr['net_pnl'] < 0]
    gross_win = sum(tr['net_pnl'] for tr in wins)
    gross_loss = abs(sum(tr['net_pnl'] for tr in losses))
    profit_factor = (gross_win / gross_loss) if gross_loss > 0 else (float('inf') if gross_win > 0 else 0.0)
    final_eq = equity_curve[-1][1] if equity_curve else float(initial_capital)
    n_bars = len(equity_curve)

    return {
        'start_date': _ts_to_date(equity_curve[0][0]) if equity_curve else None,
        'end_date': _ts_to_date(equity_curve[-1][0]) if equity_curve else None,
        'total_return_pct': strat_m['total_return_pct'],
        'cagr_pct': strat_m['cagr_pct'],
        'ann_vol_pct': strat_m['ann_vol_pct'],
        'max_drawdown_pct': strat_m['max_drawdown_pct'],
        'max_drawdown_intraday_pct': max_dd_intra,
        'sharpe': strat_m['sharpe'],
        'calmar': strat_m['calmar'],
        'closed_trades': len(trades),
        'open_trades': 1 if pos != 0 else 0,
        'win_rate_pct': (100.0 * len(wins) / len(trades)) if trades else 0.0,
        'win_rate_ci95': wilson_ci95(len(wins), len(trades)),
        'profit_factor': profit_factor,
        'exposure_pct': (100.0 * bars_in_market / n_bars) if n_bars else 0.0,
        'final_equity': final_eq,
        'buy_hold_return_pct': bh_m['total_return_pct'],
        'buy_hold_cagr_pct': bh_m['cagr_pct'],
        'buy_hold_ann_vol_pct': bh_m['ann_vol_pct'],
        'buy_hold_max_drawdown_pct': bh_m['max_drawdown_pct'],
        'buy_hold_sharpe': bh_m['sharpe'],
        'buy_hold_calmar': bh_m['calmar'],
        'trades': trades,
        'equity_curve': equity_curve,
        'bh_curve': bh_curve,
        'rf_daily': rf_daily_list,
    }


def slice_backtest(
    result: dict,
    *,
    start_time: int | None = None,
    end_time: int | None = None,
    annual_bars: float = 365.0,
    initial_capital: float = 10_000.0,
) -> dict:
    """Slice a continuous backtest over [start_time, end_time] with zero cold-start distortion.

    Anchors the sub-period to the closing equity immediately preceding `start_time` (when
    available), so consecutive non-overlapping sub-periods chain multiplicatively to the
    exact full-period return with 0.0% gap for both the strategy and Buy & Hold.
    """
    eq_full = result['equity_curve']
    bh_full = result.get('bh_curve', [])
    rf_full = result.get('rf_daily', [])

    idxs = [
        i for i, (t, _) in enumerate(eq_full)
        if (start_time is None or t >= start_time) and (end_time is None or t <= end_time)
    ]
    if not idxs:
        raise ValueError('No bars fall inside the requested slice window')

    first_i, last_i = idxs[0], idxs[-1]
    has_prev = first_i > 0
    base_idx = first_i - 1 if has_prev else first_i

    base_eq = eq_full[base_idx][1]
    scale_eq = float(initial_capital) / base_eq if base_eq > 0.0 else 1.0
    sub_eq = [(eq_full[i][0], eq_full[i][1] * scale_eq) for i in range(base_idx, last_i + 1)]
    sub_rf = [rf_full[i] if i < len(rf_full) else 0.0 for i in range(base_idx, last_i + 1)]
    strat_m = _compute_curve_metrics(sub_eq, sub_rf, float(initial_capital), annual_bars)

    if bh_full:
        base_bh = bh_full[base_idx][1]
        scale_bh = float(initial_capital) / base_bh if base_bh > 0.0 else 1.0
        sub_bh = [(bh_full[i][0], bh_full[i][1] * scale_bh) for i in range(base_idx, last_i + 1)]
        bh_m = _compute_curve_metrics(sub_bh, sub_rf, float(initial_capital), annual_bars)
    else:
        sub_bh = []
        bh_m = {
            'total_return_pct': 0.0,
            'cagr_pct': 0.0,
            'ann_vol_pct': 0.0,
            'max_drawdown_pct': 0.0,
            'sharpe': 0.0,
            'calmar': 0.0,
        }

    t_lo = eq_full[first_i][0]
    t_hi = eq_full[last_i][0]
    sub_trades = [
        tr for tr in result.get('trades', [])
        if tr.get('exit_time') is not None and t_lo <= tr['exit_time'] <= t_hi
    ]
    wins = [tr for tr in sub_trades if tr['net_pnl'] > 0]
    losses = [tr for tr in sub_trades if tr['net_pnl'] < 0]
    gw = sum(tr['net_pnl'] for tr in wins)
    gl = abs(sum(tr['net_pnl'] for tr in losses))
    pf = (gw / gl) if gl > 0 else (float('inf') if gw > 0 else 0.0)

    # Exposed equity curve covers the requested [first_i .. last_i] timestamps
    out_eq = sub_eq[1:] if has_prev else sub_eq
    out_bh = sub_bh[1:] if (has_prev and sub_bh) else sub_bh
    return {
        'start_date': _ts_to_date(t_lo),
        'end_date': _ts_to_date(t_hi),
        'total_return_pct': strat_m['total_return_pct'],
        'cagr_pct': strat_m['cagr_pct'],
        'ann_vol_pct': strat_m['ann_vol_pct'],
        'max_drawdown_pct': strat_m['max_drawdown_pct'],
        'sharpe': strat_m['sharpe'],
        'calmar': strat_m['calmar'],
        'closed_trades': len(sub_trades),
        'win_rate_pct': (100.0 * len(wins) / len(sub_trades)) if sub_trades else 0.0,
        'win_rate_ci95': wilson_ci95(len(wins), len(sub_trades)),
        'profit_factor': pf,
        'buy_hold_return_pct': bh_m['total_return_pct'],
        'buy_hold_cagr_pct': bh_m['cagr_pct'],
        'buy_hold_ann_vol_pct': bh_m['ann_vol_pct'],
        'buy_hold_max_drawdown_pct': bh_m['max_drawdown_pct'],
        'buy_hold_sharpe': bh_m['sharpe'],
        'buy_hold_calmar': bh_m['calmar'],
        'trades': sub_trades,
        'equity_curve': out_eq,
        'bh_curve': out_bh,
    }
