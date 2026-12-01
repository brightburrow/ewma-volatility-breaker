"""Reference implementation of the EWMA + Volatility Breaker trend model.

Zero external dependencies (Python standard library only). Arithmetic matches the
companion TradingView Pine Script v6 indicator (`pinescript/ewma_volatility_breaker.pine`)
operation for operation:
  - Causal signals evaluated strictly at bar close.
  - Market orders filled at the next bar's open (zero lookahead).
  - Volatility breaker: close < filterMA, 5-bar filter slope < 0, and
    20-bar population standard deviation of daily returns > breaker_vol.
"""
from collections import deque
from dataclasses import dataclass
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
        'market': 'BTCUSDT (1D)',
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
        cross_up = (
            None not in (p1, p2, c1, c2)
            and c1 > c2
            and p1 <= p2
        )

        p3, p4 = self.previous.get(l3), self.previous.get(l4)
        c3, c4 = values.get(l3), values.get(l4)
        cross_dn = (
            None not in (p3, p4, c3, c4)
            and c3 < c4
            and p3 >= p4
        )

        self.previous = values
        self.prev_close = close
        return SignalRow(
            long_condition=cross_up and not blocked,
            short_condition=cross_dn,
            breaker_trigger=trigger,
            blocked=blocked,
            vol20=vol20,
        )


def backtest(
    bars: list[dict],
    params: dict,
    *,
    start_time: int | None = None,
    end_time: int | None = None,
    initial_capital: float = 10_000.0,
    commission_pct: float = 0.0,
    cash_yield_annual: float = 0.0,
    leverage: float = 1.0,
    annual_bars: float = 365.0,
) -> dict:
    """Causal next-open backtest with 100% equity sizing at signal close.

    Parameters
    ----------
    bars : list of dicts with keys ('time', 'open', 'high', 'low', 'close', optional 'volume').
    params : dict of EWMAEngine parameters (e.g. PRESETS['SPY-3'] or PRESETS['BTC-1']).
    start_time / end_time : optional inclusive timestamp bounds matching bar['time'].
        Indicators always warm up on every bar before start_time; orders only execute inside the window.
    commission_pct : one-way fee in percent (e.g. 0.05 for 5 bps, 0.10 for 10 bps).
    cash_yield_annual : optional annualized risk-free yield earned while flat (e.g. 0.04 for 4%/yr).
    leverage : constant exposure multiplier applied while in a position (default 1.0).
    annual_bars : bars per year for Sharpe / cash yield (252 for equities, 365 for crypto).
    """
    cfg = {k: v for k, v in params.items() if k != 'market'}
    engine = EWMAEngine(**cfg)
    both = cfg.get('direction', 'long_only') == 'long_short'
    fee_rate = commission_pct / 100.0
    daily_cash_rate = (1.0 + cash_yield_annual) ** (1.0 / annual_bars) - 1.0 if cash_yield_annual else 0.0

    cash = float(initial_capital)
    pos = 0
    qty = 0.0
    entry_price = 0.0
    entry_time = None
    entry_fee = 0.0
    pending: list[tuple[str, float, str]] = []

    peak = float(initial_capital)
    max_dd = 0.0
    max_dd_intra = 0.0
    equity_curve: list[tuple[int, float]] = []
    trades: list[dict] = []

    bh_first: float | None = None
    bh_peak = 1.0
    bh_max_dd = 0.0
    bh_last = 1.0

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

    for bar in bars:
        t = bar['time']
        if end_time is not None and t > end_time:
            break
        inside = start_time is None or t >= start_time
        sig = engine.step(bar)
        if not inside:
            continue

        o, h, l, c = float(bar['open']), float(bar['high']), float(bar['low']), float(bar['close'])
        if bh_first is None:
            bh_first = o
        bh_last = c / bh_first
        bh_peak = max(bh_peak, bh_last)
        bh_max_dd = max(bh_max_dd, (bh_peak - bh_last) / bh_peak * 100.0)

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

        if pos == 0 and daily_cash_rate:
            cash *= 1.0 + daily_cash_rate

        mark = cash + (qty * (c - entry_price) * pos if pos != 0 else 0.0)
        peak = max(peak, mark)
        if peak > 0.0:
            max_dd = max(max_dd, (peak - mark) / peak * 100.0)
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

    final_eq = equity_curve[-1][1] if equity_curve else float(initial_capital)
    total_return_pct = (final_eq / initial_capital - 1.0) * 100.0
    n_bars = len(equity_curve)
    years = max(1e-9, (n_bars - 1) / annual_bars) if n_bars > 1 else 0.0
    cagr_pct = ((final_eq / initial_capital) ** (1.0 / years) - 1.0) * 100.0 if years > 0 and final_eq > 0 else 0.0

    # Annualized Sharpe on daily close-to-close returns
    rets = [equity_curve[i][1] / equity_curve[i - 1][1] - 1.0 for i in range(1, n_bars) if equity_curve[i - 1][1] > 0]
    if len(rets) > 1:
        mean_r = sum(rets) / len(rets)
        var_r = sum((r - mean_r) ** 2 for r in rets) / len(rets)
        sharpe = (mean_r / math.sqrt(var_r)) * math.sqrt(annual_bars) if var_r > 1e-18 else 0.0
    else:
        sharpe = 0.0

    wins = [tr for tr in trades if tr['net_pnl'] > 0]
    losses = [tr for tr in trades if tr['net_pnl'] < 0]
    gross_win = sum(tr['net_pnl'] for tr in wins)
    gross_loss = abs(sum(tr['net_pnl'] for tr in losses))
    profit_factor = (gross_win / gross_loss) if gross_loss > 0 else (float('inf') if gross_win > 0 else 0.0)

    return {
        'total_return_pct': total_return_pct,
        'cagr_pct': cagr_pct,
        'max_drawdown_pct': max_dd,
        'max_drawdown_intraday_pct': max_dd_intra,
        'sharpe': sharpe,
        'closed_trades': len(trades),
        'open_trades': 1 if pos != 0 else 0,
        'win_rate_pct': (100.0 * len(wins) / len(trades)) if trades else 0.0,
        'profit_factor': profit_factor,
        'final_equity': final_eq,
        'buy_hold_return_pct': (bh_last - 1.0) * 100.0,
        'buy_hold_max_drawdown_pct': bh_max_dd,
        'trades': trades,
        'equity_curve': equity_curve,
    }
