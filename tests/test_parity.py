"""Self-contained unit and behavioral parity tests for python/ewma.py.

Run with:
    python3 -m unittest discover -s tests -v
"""
import math
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))

import ewma  # noqa: E402


def _make_bars(closes: list[float], *, opens: list[float] | None = None, volumes: list[float] | None = None) -> list[dict]:
    bars = []
    for i, c in enumerate(closes):
        o = opens[i] if opens is not None else (closes[i - 1] if i > 0 else c)
        h = max(o, c) * 1.005
        l = min(o, c) * 0.995
        v = volumes[i] if volumes is not None else 1000.0 + (i % 7) * 50.0
        bars.append({
            'time': 1_700_000_000_000 + i * 86_400_000,
            'open': float(o),
            'high': float(h),
            'low': float(l),
            'close': float(c),
            'volume': float(v),
        })
    return bars


class TestMovingAverages(unittest.TestCase):
    def test_sma(self):
        ma = ewma.MovingAverage('SMA', 3)
        out = [ma.step(x) for x in [10.0, 20.0, 30.0, 40.0, 50.0]]
        self.assertIsNone(out[0])
        self.assertIsNone(out[1])
        self.assertAlmostEqual(out[2], 20.0, places=12)
        self.assertAlmostEqual(out[3], 30.0, places=12)
        self.assertAlmostEqual(out[4], 40.0, places=12)

    def test_ema_seeds_from_sma(self):
        ma = ewma.MovingAverage('EMA', 3)
        alpha = 2.0 / (3 + 1)
        out = [ma.step(x) for x in [10.0, 20.0, 30.0, 40.0, 50.0]]
        self.assertIsNone(out[0])
        self.assertIsNone(out[1])
        expected_2 = 20.0
        expected_3 = alpha * 40.0 + (1.0 - alpha) * expected_2
        expected_4 = alpha * 50.0 + (1.0 - alpha) * expected_3
        self.assertAlmostEqual(out[2], expected_2, places=12)
        self.assertAlmostEqual(out[3], expected_3, places=12)
        self.assertAlmostEqual(out[4], expected_4, places=12)

    def test_rma_wilder(self):
        ma = ewma.MovingAverage('SMMA (RMA)', 3)
        alpha = 1.0 / 3.0
        out = [ma.step(x) for x in [10.0, 20.0, 30.0, 40.0]]
        self.assertIsNone(out[0])
        self.assertIsNone(out[1])
        self.assertAlmostEqual(out[2], 20.0, places=12)
        self.assertAlmostEqual(out[3], alpha * 40.0 + (1.0 - alpha) * 20.0, places=12)

    def test_wma(self):
        ma = ewma.MovingAverage('WMA', 3)
        out = [ma.step(x) for x in [10.0, 20.0, 30.0, 40.0]]
        self.assertIsNone(out[0])
        self.assertIsNone(out[1])
        # (30*3 + 20*2 + 10*1) / 6 = 140/6
        self.assertAlmostEqual(out[2], 140.0 / 6.0, places=12)
        # (40*3 + 30*2 + 20*1) / 6 = 200/6
        self.assertAlmostEqual(out[3], 200.0 / 6.0, places=12)

    def test_vwma(self):
        ma = ewma.MovingAverage('VWMA', 2)
        out = [
            ma.step(10.0, 100.0),
            ma.step(20.0, 300.0),
            ma.step(30.0, 100.0),
        ]
        self.assertIsNone(out[0])
        self.assertAlmostEqual(out[1], (10.0 * 100.0 + 20.0 * 300.0) / 400.0, places=12)
        self.assertAlmostEqual(out[2], (20.0 * 300.0 + 30.0 * 100.0) / 400.0, places=12)

    def test_dema(self):
        dema = ewma.MovingAverage('DEMA', 3)
        e1 = ewma.MovingAverage('EMA', 3)
        e2 = ewma.MovingAverage('EMA', 3)
        xs = [10.0, 12.0, 15.0, 13.0, 18.0, 22.0, 21.0, 25.0]
        for x in xs:
            got = dema.step(x)
            v1 = e1.step(x)
            v2 = e2.step(v1)
            exp = None if (v1 is None or v2 is None) else 2.0 * v1 - v2
            if exp is None:
                self.assertIsNone(got)
            else:
                self.assertAlmostEqual(got, exp, places=12)

    def test_hma(self):
        hma = ewma.MovingAverage('HMA', 4)
        xs = [10.0, 11.0, 13.0, 16.0, 18.0, 21.0, 25.0]
        vals = [hma.step(x) for x in xs]
        # Length 4: half=2, full=4, root=2 -> first non-None at index 4 (5th bar)
        self.assertIsNone(vals[2])
        self.assertIsNone(vals[3])
        self.assertIsNotNone(vals[4])
        # On a linear ramp x_t = t, 2*WMA(5) - WMA(9) = t exactly,
        # and the outer WMA(3) introduces exact lag (3 - 1) / 3 = 2/3.
        ramp = ewma.MovingAverage('HMA', 9)
        ramp_vals = [ramp.step(float(i)) for i in range(1, 30)]
        self.assertAlmostEqual(ramp_vals[-1], 29.0 - 2.0 / 3.0, places=9)

    def test_carver_ewma_and_finite(self):
        ce = ewma.MovingAverage('Carver EWMA', 3)
        alpha = 2.0 / 4.0
        self.assertAlmostEqual(ce.step(10.0), 10.0, places=12)
        self.assertAlmostEqual(ce.step(20.0), alpha * 20.0 + (1.0 - alpha) * 10.0, places=12)

        cf = ewma.MovingAverage('Carver EWMA Finite', 3)
        self.assertAlmostEqual(cf.step(10.0), 10.0, places=12)
        # weights = [1.0, 0.5, 0.25]; after [10, 20], weighted = (20*1 + 10*0.5)/(1.5)
        self.assertAlmostEqual(cf.step(20.0), (20.0 * 1.0 + 10.0 * 0.5) / 1.5, places=12)
        # after [10, 20, 30]: (30*1 + 20*0.5 + 10*0.25) / 1.75
        self.assertAlmostEqual(cf.step(30.0), (30.0 + 10.0 + 2.5) / 1.75, places=12)

    def test_all_ma_types_constant_series(self):
        for kind in ewma.MA_TYPES:
            ma = ewma.MovingAverage(kind, 5)
            vals = [ma.step(42.5, 100.0) for _ in range(30)]
            self.assertAlmostEqual(vals[-1], 42.5, places=10, msg=f'Failed for {kind}')


class TestPineStdev(unittest.TestCase):
    def test_population_stdev_and_noise_clamp(self):
        self.assertIsNone(ewma.pine_stdev([0.01] * 19, 20))
        self.assertIsNone(ewma.pine_stdev([None] + [0.01] * 19, 20))
        # Constant series -> 0.0
        self.assertEqual(ewma.pine_stdev([0.02] * 20, 20), 0.0)
        # Alternating +0.01 / -0.01 -> population stdev == 0.01
        alt = [0.01 if i % 2 == 0 else -0.01 for i in range(20)]
        self.assertAlmostEqual(ewma.pine_stdev(alt, 20), 0.01, places=12)


class TestVolatilityBreakerAndCausality(unittest.TestCase):
    def test_breaker_trigger_and_cooldown(self):
        # Construct a gentle uptrend, then a sharp volatile drop below filterMA
        closes = [100.0 + 0.5 * i for i in range(40)]
        # Sharp volatile selloff
        crash = [115.0, 108.0, 112.0, 102.0, 107.0, 96.0, 101.0, 90.0, 94.0, 84.0]
        # Calm sideways after crash (returns = 0 -> vol decays, eventually untriggered)
        calm = [84.0] * 30
        bars = _make_bars(closes + crash + calm)

        engine = ewma.EWMAEngine(
            ma_type='EMA',
            entry_fast=5,
            entry_slow=15,
            exit_fast=5,
            exit_slow=15,
            filter_length=10,
            breaker_vol=0.02,
            breaker_block=3,
        )
        rows = [engine.step(b) for b in bars]
        trigger_idx = [i for i, r in enumerate(rows) if r.breaker_trigger]
        self.assertTrue(len(trigger_idx) > 0, 'Expected breaker to trigger during volatile selloff')

        # Immediately after the last trigger bar, blocked must remain True for
        # breaker_block - 1 subsequent non-trigger bars, then False.
        last_trig = trigger_idx[-1]
        self.assertTrue(rows[last_trig].blocked)
        self.assertTrue(rows[last_trig + 1].blocked)
        self.assertTrue(rows[last_trig + 2].blocked)
        self.assertFalse(rows[last_trig + 3].blocked)

    def test_next_open_execution_and_no_lookahead(self):
        # Build a series that crosses up, holds, and crosses down
        closes = (
            [100.0 - 0.5 * i for i in range(25)]
            + [88.0 + 1.5 * i for i in range(30)]
            + [133.0 - 1.5 * i for i in range(30)]
        )
        # Distinct opens so we can verify fills happen strictly at next bar's open
        opens = [c * 1.002 for c in closes]
        bars = _make_bars(closes, opens=opens)
        params = {
            'ma_type': 'EMA',
            'entry_fast': 5,
            'entry_slow': 15,
            'exit_fast': 5,
            'exit_slow': 15,
            'filter_length': 20,
            'breaker_vol': 10.0,  # disabled for pure crossover fill check
            'breaker_block': 3,
            'source': 'close',
            'direction': 'long_only',
        }
        res_full = ewma.backtest(bars, params)
        self.assertGreaterEqual(res_full['closed_trades'], 1)
        tr = res_full['trades'][0]

        # Locate the fill bar and verify exact open fill price
        by_time = {b['time']: b for b in bars}
        self.assertAlmostEqual(tr['entry_price'], by_time[tr['entry_time']]['open'], places=12)
        self.assertAlmostEqual(tr['exit_price'], by_time[tr['exit_time']]['open'], places=12)

        # Lookahead test: corrupt every bar after bar 50 and verify equity curve
        # through bar 50 is bit-for-bit identical.
        mutated = [dict(b) for b in bars]
        for i in range(51, len(mutated)):
            mutated[i]['open'] *= 3.0
            mutated[i]['high'] *= 3.0
            mutated[i]['low'] *= 3.0
            mutated[i]['close'] *= 3.0
        res_mut = ewma.backtest(mutated, params)
        self.assertEqual(res_full['equity_curve'][:51], res_mut['equity_curve'][:51])

    def test_presets_smoke_and_windowing(self):
        # 500-bar synthetic multi-regime path (uptrend, drawdown, rebound)
        closes = []
        px = 100.0
        for i in range(500):
            if i < 180:
                px *= 1.002 + 0.004 * math.sin(i / 7.0)
            elif i < 240:
                px *= 0.993 + 0.025 * math.sin(i * 1.3)
            else:
                px *= 1.003 + 0.005 * math.cos(i / 9.0)
            closes.append(px)
        bars = _make_bars(closes)

        for name in ('SPY-3', 'BTC-1'):
            res = ewma.backtest(bars, ewma.PRESETS[name], commission_pct=0.05)
            self.assertEqual(len(res['equity_curve']), len(bars))
            self.assertGreater(res['final_equity'], 0.0)
            self.assertGreaterEqual(res['max_drawdown_pct'], 0.0)
            self.assertGreaterEqual(res['max_drawdown_intraday_pct'], res['max_drawdown_pct'])

            # Windowed backtest still warms up on earlier bars
            start_t = bars[200]['time']
            end_t = bars[450]['time']
            res_win = ewma.backtest(bars, ewma.PRESETS[name], start_time=start_t, end_time=end_t)
            self.assertEqual(len(res_win['equity_curve']), 251)
            self.assertEqual(res_win['equity_curve'][0][0], start_t)
            self.assertEqual(res_win['equity_curve'][-1][0], end_t)


if __name__ == '__main__':
    unittest.main()
