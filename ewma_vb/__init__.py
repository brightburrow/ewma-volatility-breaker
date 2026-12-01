"""EWMA + Volatility Breaker trend-following research package."""
from .baselines import backtest_sma_cross, backtest_sma_filter
from .engine import (
    EWMAEngine,
    MA_TYPES,
    MovingAverage,
    PRESETS,
    SignalRow,
    backtest,
    pine_stdev,
    slice_backtest,
    wilson_ci95,
)

__all__ = [
    'EWMAEngine',
    'MA_TYPES',
    'MovingAverage',
    'PRESETS',
    'SignalRow',
    'backtest',
    'backtest_sma_cross',
    'backtest_sma_filter',
    'pine_stdev',
    'slice_backtest',
    'wilson_ci95',
]
