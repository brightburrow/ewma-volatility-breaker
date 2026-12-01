"""Self-contained unit tests for the `ewma_vb` package.

Tests verify closed-form moving average definitions, population standard deviation,
volatility breaker cooldown transitions, zero-lookahead next-open fills, excess-return
Sharpe (subtracting risk-free cash yield), cross-instrument signal/execution alignment,
Wilson confidence intervals, and simple trend baselines.

Run with:
    python3 -m unittest discover -s tests -v
"""
import math
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import ewma_vb  # noqa: E402


def _make_bars(
    closes: list[float],
    *,
    opens: list[float] | None = None,
    volumes: list[float] | None = None,
    start_ms: int = 1_704_067_200_000,  # 2024-01-01T00:00:00Z
) -> list[dict]:
    bars = []
    for i, c in enumerate(closes):
        o = opens[i] if opens is not None else (closes[i - 1] if i > 0 else c)
        h = max(o, c) * 1.005
        l = min(o, c) * 0.995
        v = volumes[i] if volumes is not None else 1000.0 + (i % 7) * 50.0
        bars.append({
            'time': start_ms + i * 86_400_000,
            'open': float(o),
            'high': float(h),
            'low': float(l),
            'close': float(c),
            'volume': float(v),
        })
    return bars


class TestMovingAverages(unittest.TestCase):
    def test_sma(self):
        ma = ewma_vb.MovingAverage('SMA', 3)
        out = [ma.step(x) for x in [10.0, 20.0, 30.0, 40.0, 50.0]]
        self.assertIsNone(out[0])
        self.assertIsNone(out[1])
        self.assertAlmostEqual(out[2], 20.0, places=12)
        self.assertAlmostEqual(out[3], 30.0, places=12)
        self.assertAlmostEqual(out[4], 40.0, places=12)

    def test_ema_seeds_from_sma(self):
        ma = ewma_vb.MovingAverage('EMA', 3)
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
        ma = ewma_vb.MovingAverage('SMMA (RMA)', 3)
        alpha = 1.0 / 3.0
        out = [ma.step(x) for x in [10.0, 20.0, 30.0, 40.0]]
        self.assertIsNone(out[0])
        self.assertIsNone(out[1])
        self.assertAlmostEqual(out[2], 20.0, places=12)
        self.assertAlmostEqual(out[3], alpha * 40.0 + (1.0 - alpha) * 20.0, places=12)

    def test_wma(self):
        ma = ewma_vb.MovingAverage('WMA', 3)
        out = [ma.step(x) for x in [10.0, 20.0, 30.0, 40.0]]
        self.assertIsNone(out[0])
        self.assertIsNone(out[1])
        self.assertAlmostEqual(out[2], 140.0 / 6.0, places=12)
        self.assertAlmostEqual(out[3], 200.0 / 6.0, places=12)

    def test_vwma(self):
        ma = ewma_vb.MovingAverage('VWMA', 2)
        out = [
            ma.step(10.0, 100.0),
            ma.step(20.0, 300.0),
            ma.step(30.0, 100.0),
        ]
        self.assertIsNone(out[0])
        self.assertAlmostEqual(out[1], (10.0 * 100.0 + 20.0 * 300.0) / 400.0, places=12)
        self.assertAlmostEqual(out[2], (20.0 * 300.0 + 30.0 * 100.0) / 400.0, places=12)

    def test_dema(self):
        dema = ewma_vb.MovingAverage('DEMA', 3)
        e1 = ewma_vb.MovingAverage('EMA', 3)
        e2 = ewma_vb.MovingAverage('EMA', 3)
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
        hma = ewma_vb.MovingAverage('HMA', 4)
        xs = [10.0, 11.0, 13.0, 16.0, 18.0, 21.0, 25.0]
        vals = [hma.step(x) for x in xs]
        self.assertIsNone(vals[2])
        self.assertIsNone(vals[3])
        self.assertIsNotNone(vals[4])
        # On a linear ramp x_t = t, 2*WMA(5) - WMA(9) = t exactly,
        # and the outer WMA(3) introduces exact lag (3 - 1) / 3 = 2/3.
        ramp = ewma_vb.MovingAverage('HMA', 9)
        ramp_vals = [ramp.step(float(i)) for i in range(1, 30)]
        self.assertAlmostEqual(ramp_vals[-1], 29.0 - 2.0 / 3.0, places=9)

    def test_carver_ewma_and_finite(self):
        ce = ewma_vb.MovingAverage('Carver EWMA', 3)
        alpha = 2.0 / 4.0
        self.assertAlmostEqual(ce.step(10.0), 10.0, places=12)
        self.assertAlmostEqual(ce.step(20.0), alpha * 20.0 + (1.0 - alpha) * 10.0, places=12)

        cf = ewma_vb.MovingAverage('Carver EWMA Finite', 3)
        self.assertAlmostEqual(cf.step(10.0), 10.0, places=12)
        self.assertAlmostEqual(cf.step(20.0), (20.0 * 1.0 + 10.0 * 0.5) / 1.5, places=12)
        self.assertAlmostEqual(cf.step(30.0), (30.0 + 10.0 + 2.5) / 1.75, places=12)

    def test_all_ma_types_constant_series(self):
        for kind in ewma_vb.MA_TYPES:
            ma = ewma_vb.MovingAverage(kind, 5)
            vals = [ma.step(42.5, 100.0) for _ in range(30)]
            self.assertAlmostEqual(vals[-1], 42.5, places=10, msg=f'Failed for {kind}')


class TestPineStdev(unittest.TestCase):
    def test_population_stdev_and_noise_clamp(self):
        self.assertIsNone(ewma_vb.pine_stdev([0.01] * 19, 20))
        self.assertIsNone(ewma_vb.pine_stdev([None] + [0.01] * 19, 20))
        self.assertEqual(ewma_vb.pine_stdev([0.02] * 20, 20), 0.0)
        alt = [0.01 if i % 2 == 0 else -0.01 for i in range(20)]
        self.assertAlmostEqual(ewma_vb.pine_stdev(alt, 20), 0.01, places=12)


class TestBreakerExecutionAndMetrics(unittest.TestCase):
    def test_breaker_trigger_and_cooldown(self):
        closes = [100.0 + 0.5 * i for i in range(40)]
        crash = [115.0, 108.0, 112.0, 102.0, 107.0, 96.0, 101.0, 90.0, 94.0, 84.0]
        calm = [84.0] * 30
        bars = _make_bars(closes + crash + calm)

        engine = ewma_vb.EWMAEngine(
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
        self.assertTrue(len(trigger_idx) > 0)

        last_trig = trigger_idx[-1]
        self.assertTrue(rows[last_trig].blocked)
        self.assertTrue(rows[last_trig + 1].blocked)
        self.assertTrue(rows[last_trig + 2].blocked)
        self.assertFalse(rows[last_trig + 3].blocked)

    def test_next_open_execution_and_no_lookahead(self):
        closes = (
            [100.0 - 0.5 * i for i in range(25)]
            + [88.0 + 1.5 * i for i in range(30)]
            + [133.0 - 1.5 * i for i in range(30)]
        )
        opens = [c * 1.002 for c in closes]
        bars = _make_bars(closes, opens=opens)
        params = {
            'ma_type': 'EMA',
            'entry_fast': 5,
            'entry_slow': 15,
            'exit_fast': 5,
            'exit_slow': 15,
            'filter_length': 20,
            'breaker_vol': 10.0,
            'breaker_block': 3,
            'source': 'close',
            'direction': 'long_only',
        }
        res_full = ewma_vb.backtest(bars, params)
        self.assertGreaterEqual(res_full['closed_trades'], 1)
        tr = res_full['trades'][0]

        by_time = {b['time']: b for b in bars}
        self.assertAlmostEqual(tr['entry_price'], by_time[tr['entry_time']]['open'], places=12)
        self.assertAlmostEqual(tr['exit_price'], by_time[tr['exit_time']]['open'], places=12)

        mutated = [dict(b) for b in bars]
        for i in range(51, len(mutated)):
            for k in ('open', 'high', 'low', 'close'):
                mutated[i][k] *= 3.0
        res_mut = ewma_vb.backtest(mutated, params)
        self.assertEqual(res_full['equity_curve'][:51], res_mut['equity_curve'][:51])

    def test_excess_sharpe_subtracts_risk_free_rate(self):
        # A flat portfolio earning 5%/yr T-bills has 0 excess return -> Sharpe must be 0.0.
        bars = _make_bars([100.0] * 120)
        res = ewma_vb.backtest(bars, ewma_vb.PRESETS['SPY-3'], cash_yield_annual=0.05, annual_bars=252.0)
        self.assertEqual(res['closed_trades'], 0)
        self.assertGreater(res['total_return_pct'], 1.5)
        self.assertAlmostEqual(res['sharpe'], 0.0, places=9)

    def test_signal_bars_and_baselines(self):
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
        # Double-return synthetic execution sleeve
        exec_bars = _make_bars([c * 1.25 for c in closes])

        r_cross = ewma_vb.backtest(exec_bars, ewma_vb.PRESETS['SPY-3'], signal_bars=bars, commission_pct=0.10, annual_bars=252.0)
        self.assertEqual(len(r_cross['equity_curve']), len(bars))
        self.assertGreater(r_cross['ann_vol_pct'], 0.0)
        if r_cross['max_drawdown_pct'] > 0:
            self.assertAlmostEqual(r_cross['calmar'], r_cross['cagr_pct'] / r_cross['max_drawdown_pct'], places=9)

        # Baselines run cleanly and return consistent metric dicts
        b200 = ewma_vb.backtest_sma_filter(bars, 200, commission_pct=0.05, annual_bars=252.0)
        b50 = ewma_vb.backtest_sma_cross(bars, 50, 200, commission_pct=0.05, annual_bars=252.0)
        self.assertEqual(len(b200['equity_curve']), len(bars))
        self.assertEqual(len(b50['equity_curve']), len(bars))

    def test_wilson_ci95(self):
        lo, hi = ewma_vb.wilson_ci95(9, 12)
        self.assertAlmostEqual(lo, 46.8, delta=0.5)
        self.assertAlmostEqual(hi, 91.1, delta=0.5)
        self.assertEqual(ewma_vb.wilson_ci95(0, 0), (0.0, 0.0))

    def test_slice_backtest_chains_multiplicatively(self):
        closes = [100.0 * (1.001 ** i) * (1.0 + 0.02 * math.sin(i / 8.0)) for i in range(400)]
        bars = _make_bars(closes)
        full = ewma_vb.backtest(bars, ewma_vb.PRESETS['BTC-1'], commission_pct=0.07, annual_bars=365.0)
        t_start = bars[100]['time']
        t_mid_end = bars[249]['time']
        t_mid_next = bars[250]['time']
        t_end = bars[399]['time']

        whole = ewma_vb.slice_backtest(full, start_time=t_start, end_time=t_end, annual_bars=365.0)
        h1 = ewma_vb.slice_backtest(full, start_time=t_start, end_time=t_mid_end, annual_bars=365.0)
        h2 = ewma_vb.slice_backtest(full, start_time=t_mid_next, end_time=t_end, annual_bars=365.0)

        chained = (1.0 + h1['total_return_pct'] / 100.0) * (1.0 + h2['total_return_pct'] / 100.0)
        self.assertAlmostEqual(chained, 1.0 + whole['total_return_pct'] / 100.0, places=9)
        chained_bh = (1.0 + h1['buy_hold_return_pct'] / 100.0) * (1.0 + h2['buy_hold_return_pct'] / 100.0)
        self.assertAlmostEqual(chained_bh, 1.0 + whole['buy_hold_return_pct'] / 100.0, places=9)

    def test_sync_initial_position_enters_active_trend(self):
        # Downtrend -> strong uptrend -> crossunder
        closes = (
            [100.0 - 0.5 * i for i in range(25)]
            + [88.0 + 1.5 * i for i in range(40)]
            + [148.0 - 1.5 * i for i in range(30)]
        )
        bars = _make_bars(closes)
        params = {
            'ma_type': 'EMA',
            'entry_fast': 5,
            'entry_slow': 15,
            'exit_fast': 5,
            'exit_slow': 15,
            'filter_length': 20,
            'breaker_vol': 10.0,
            'breaker_block': 3,
            'source': 'close',
            'direction': 'long_only',
        }
        # Start mid-uptrend (bar 45): cold-start stays flat, synced enters at bar 45 open!
        t_mid = bars[45]['time']
        r_cold = ewma_vb.backtest(bars, params, start_time=t_mid, sync_initial_position=False)
        r_sync = ewma_vb.backtest(bars, params, start_time=t_mid, sync_initial_position=True)
        self.assertEqual(r_cold['closed_trades'], 0)
        self.assertEqual(r_sync['closed_trades'], 1)
        self.assertEqual(r_sync['trades'][0]['entry_time'], t_mid)


if __name__ == '__main__':
    unittest.main()
