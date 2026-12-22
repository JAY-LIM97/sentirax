"""신호 계산과 성과 평가가 미래 정보나 학습·실행 차이에 오염되지 않는지 확인한다."""
import inspect
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from core import bars, scalping_training, swing_data
from core.backtest import swing_backtest
from core.feature_engineer import FeatureEngineer
from core.online_learner import OnlineLearner
from core.scalping_signals import create_scalping_features, trade_outcomes
from scripts.domestic_swing_bot import DomesticSwingBot

NY, SEOUL = ZoneInfo('America/New_York'), ZoneInfo('Asia/Seoul')


def minutes(days=2, per_day=390, seed=0, start='2026-12-14 09:30', vol=0.001):
    rng = np.random.default_rng(seed)
    index = pd.DatetimeIndex([])
    for d in range(days):
        index = index.append(pd.date_range(pd.Timestamp(start, tz=NY) + pd.Timedelta(days=d),
                                           periods=per_day, freq='1min'))
    close = 100 * np.exp(np.cumsum(rng.normal(0, vol, len(index))))
    open_ = np.r_[100, close[:-1]]
    return pd.DataFrame({'Open': open_, 'High': np.maximum(open_, close) * 1.0005,
                         'Low': np.minimum(open_, close) * 0.9995, 'Close': close,
                         'Volume': rng.integers(1000, 5000, len(index))}, index=index)


# ── 봉 ─────────────────────────────────────────────────────────────────

def daily(*days):
    return pd.DataFrame({'Close': range(len(days))},
                        index=pd.DatetimeIndex([pd.Timestamp(d, tz=NY) for d in days]))


def test_todays_bar_is_used_only_after_the_close():
    df = daily('2026-12-17', '2026-12-18')
    open_ = datetime(2026, 12, 18, 11, 0, tzinfo=NY)
    assert len(bars.completed_daily(df, 'US', open_)) == 1
    assert len(bars.completed_daily(df, 'US', open_.replace(hour=16, minute=1))) == 2
    assert len(bars.completed_daily(df, 'US', open_ + timedelta(days=1))) == 2


def test_running_minute_is_dropped():
    df = minutes(1, 10)
    now = df.index[-1].to_pydatetime() + timedelta(seconds=30)
    assert len(bars.completed_minutes(df, now)) == 9
    assert len(bars.completed_minutes(df, now + timedelta(seconds=31))) == 10


def test_data_age():
    df = minutes(1, 10)
    end = df.index[-1].to_pydatetime() + timedelta(minutes=1)
    assert bars.age_minutes(df, end + timedelta(minutes=20)) == pytest.approx(20)


# ── 스캘핑 피처 ────────────────────────────────────────────────────────

def test_vwap_restarts_every_day():
    """학습은 5일치, 실행은 더 짧은 자료를 쓴다. VWAP이 받은 기간에 따라 달라지면 안 된다."""
    df = minutes(3)
    last = df[df.index.date == df.index[-1].date()]
    a = create_scalping_features(df)['vwap_deviation'].loc[last.index]
    b = create_scalping_features(last)['vwap_deviation']
    pd.testing.assert_series_equal(a, b, check_freq=False)


def test_features_do_not_see_the_future():
    df = minutes(2)
    cut = 500
    full = create_scalping_features(df).iloc[:cut]
    part = create_scalping_features(df.iloc[:cut])
    pd.testing.assert_frame_equal(full, part, check_freq=False)


def test_volume_pressure_is_comparable_between_stocks():
    df = minutes(1)
    big = df.assign(Volume=df.Volume * 1000)
    a, b = create_scalping_features(df), create_scalping_features(big)
    np.testing.assert_allclose(a['cvd_10m'].dropna(), b['cvd_10m'].dropna(), rtol=1e-6)


def test_flat_price_has_neutral_rsi():
    df = minutes(1, 60)
    df[['Open', 'High', 'Low', 'Close']] = 100.0
    assert create_scalping_features(df)['rsi_14m'].iloc[-1] == pytest.approx(50)


def test_engulfing_signal_needs_a_bearish_candle_before_it():
    df = minutes(1, 300)
    df[['Open', 'Close']] = np.c_[np.linspace(100, 130, 300), np.linspace(100, 130, 300) + 0.05]
    df['High'], df['Low'] = df.Close + 0.01, df.Open - 0.01
    df.iloc[-1, df.columns.get_loc('Open')] = df.Close.iloc[-2] - 0.02   # 앞 봉도 양봉
    assert create_scalping_features(df)['s2_signal'].iloc[-1] == 0


# ── 스캘핑 결과 판정 ───────────────────────────────────────────────────

def candles(rows, start='2026-12-14 10:00'):
    return pd.DataFrame(rows, columns=['Open', 'High', 'Low', 'Close'],
                        index=pd.date_range(start, periods=len(rows), freq='1min', tz=NY),
                        dtype=float).assign(Volume=1)


FLAT = (100, 100, 100, 100)


def test_entry_is_next_open_not_signal_close():
    r = trade_outcomes(candles([FLAT, (110, 112, 110, 111), FLAT]), 1.5, 1.0)
    assert r['ret'].iloc[0] == pytest.approx(1.5)
    r = trade_outcomes(candles([FLAT, (110, 110.5, 110, 110), (110, 110, 100, 100)]), 1.5, 1.0)
    assert r['ret'].iloc[0] == pytest.approx(-1.0)


def test_both_levels_in_one_bar_counts_as_loss():
    r = trade_outcomes(candles([FLAT, (100, 105, 95, 104)]), 1.5, 1.0)
    assert r['ret'].iloc[0] == pytest.approx(-1.0)


def test_position_is_not_carried_overnight():
    a = candles([FLAT, FLAT, (100, 100.5, 100, 100.5)])
    b = candles([(120, 120, 120, 120)] * 40, start='2026-12-15 09:30')
    r = trade_outcomes(pd.concat([a, b]), 1.5, 1.0)
    assert r['ret'].iloc[0] == pytest.approx(0.5)
    assert np.isnan(r['ret'].iloc[2])                 # 마감 봉에서는 진입할 수 없다


def test_outcome_is_unknown_until_the_window_has_passed():
    r = trade_outcomes(candles([FLAT] * 40), 1.5, 1.0)
    assert r['ret'].notna().sum() == 10 and np.isnan(r['ret'].iloc[-5])


def test_training_on_noise_is_not_saved():
    saved = [scalping_training.train(minutes(5, seed=s, vol=0.002), cost_pct=0.2) for s in range(4)]
    assert not any(r and r['saved'] for r in saved)


def test_training_metrics_are_after_costs():
    free = scalping_training.train(minutes(5, seed=1, vol=0.002), cost_pct=0.0)
    paid = scalping_training.train(minutes(5, seed=1, vol=0.002), cost_pct=0.2)
    assert free['num_trades'] == paid['num_trades'] > 0
    assert free['avg_return'] - paid['avg_return'] == pytest.approx(0.2)


# ── 온라인 학습 ────────────────────────────────────────────────────────

def test_online_learner_probability_matches_base_rate(tmp_path):
    rng = np.random.default_rng(0)
    y = (rng.random(4000) < 0.2).astype(int)
    learner = OnlineLearner(str(tmp_path / 'ol.pkl'))
    learner.initialize_with_bulk(rng.normal(size=(4000, 3)), y, ['a', 'b', 'c'])
    p = learner.model.predict_proba(learner.scaler.transform(rng.normal(size=(500, 3))))[:, 1]
    assert p.mean() == pytest.approx(0.2, abs=0.08)


def test_online_label_means_take_profit_like_training(tmp_path):
    learner = OnlineLearner(str(tmp_path / 'ol.pkl'))
    learner.initialize_with_bulk(np.random.default_rng(0).normal(size=(100, 1)),
                                 np.tile([0, 1], 50), ['a'])
    learner.update(np.array([[0.1]]), 0.3, 'TIMEOUT', ol_prob=0.6, gbm_prob=0.6)
    assert learner.recent_trades[-1]['label'] == 0


# ── 스윙 ───────────────────────────────────────────────────────────────

def prices(n=300, seed=0, start='2025-06-02'):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    return pd.DataFrame({'Open': close, 'High': close, 'Low': close, 'Close': close,
                         'Volume': rng.integers(10**6, 5 * 10**6, n)},
                        index=pd.bdate_range(start, periods=n, tz=NY))


def frame(n=300, scale=1.0):
    p = prices(n)
    p[['Open', 'High', 'Low', 'Close']] *= scale
    return swing_data.build_frame(p, {m: prices(n, seed=i + 1)['Close']
                                      for i, m in enumerate(swing_data.MACROS)})


def test_macro_is_matched_by_date_even_if_its_clock_differs():
    p = prices(100)
    vix = pd.Series(np.arange(100.0), index=p.index + pd.Timedelta(hours=1))
    df = swing_data.build_frame(p, {m: vix for m in swing_data.MACROS})
    assert df['vix'].iloc[-1] == 99.0


def test_swing_features_do_not_depend_on_price_level():
    """주가가 학습 때 범위를 벗어나도 확률이 극단으로 튀지 않아야 한다."""
    eng = FeatureEngineer(1.0)
    a, _ = eng.prepare_ml_data(frame())
    b, _ = eng.prepare_ml_data(frame(scale=10))
    pd.testing.assert_frame_equal(a, b)


def test_backtest_counts_every_day_costs_and_next_open():
    idx = pd.bdate_range('2026-01-05', periods=5)
    open_ = pd.Series([100, 100, 110, 110, 121.0], idx)
    prob = pd.Series([0.9, 0.5, 0.1, 0.5, 0.5], idx)     # 매수 → 유지 → 매도
    r = swing_backtest(prob, open_, cost_pct=0.0)
    assert r['strategy_return'] == pytest.approx(10.0)    # 1일 시가 → 3일 시가 보유
    assert swing_backtest(prob, open_, cost_pct=0.1)['strategy_return'] < 9.9
    assert r['num_trades'] == 1


def test_retrained_swing_model_reports_all_days(tmp_path, monkeypatch):
    from core import model_manager
    (tmp_path / 'models').mkdir()
    monkeypatch.setattr(model_manager, 'load_swing_frame', lambda t, days: frame(400))
    result = model_manager.SwingModelRetrainer(str(tmp_path)).retrain_single('AAA')
    assert result['success']
    import pickle
    saved = pickle.loads((tmp_path / 'models' / 'aaa_top20_500d.pkl').read_bytes())
    assert saved['performance']['test_samples'] >= 60     # 1% 미만으로 움직인 날도 포함
    assert {'auc', 'ml_return', 'bh_return'} <= set(saved['performance'])


# ── 국내 스윙 규칙 ─────────────────────────────────────────────────────

def kr_bot():
    return DomesticSwingBot.__new__(DomesticSwingBot)


def kr_series(closes):
    return pd.DataFrame({'Close': closes, 'Volume': 1000.0},
                        index=pd.bdate_range('2026-01-05', periods=len(closes), tz=SEOUL))


LATER = datetime(2026, 12, 1, 12, tzinfo=SEOUL)


def test_pullback_in_an_uptrend_is_a_buy():
    """RSI 과매도와 5일선>20일선은 함께 일어나지 않아 매수가 사실상 불가능했다."""
    df = kr_series(np.r_[np.linspace(100, 200, 100), np.linspace(199, 185, 12)])
    s = kr_bot().compute_signals(df, {}, LATER)
    assert s['buy_signal'] and not s['sell_signal']


def test_missing_close_is_not_a_sell_signal():
    closes = np.linspace(100, 200, 100) + np.tile([0, 4], 50)
    closes[-15] = np.nan
    assert not kr_bot().compute_signals(kr_series(closes), {}, LATER)['sell_signal']


def test_too_little_history_gives_no_signal():
    s = kr_bot().compute_signals(kr_series(np.linspace(200, 100, 40)), {}, LATER)
    assert not s['buy_signal'] and not s['sell_signal']


def test_kr_order_price_is_latest_but_signal_uses_completed_bars():
    closes = np.linspace(100, 200, 100) + np.tile([0, 4], 50)
    df = kr_series(np.r_[closes, 50.0])                   # 장중 급락
    during = df.index[-1].to_pydatetime().replace(hour=11)
    s = kr_bot().compute_signals(df, {}, during)
    assert s['price'] == 50.0 and not s['sell_signal']


def test_us_bot_and_trainer_share_one_data_path():
    from core import model_manager
    from scripts import auto_trading_bot
    assert auto_trading_bot.load_swing_frame is model_manager.load_swing_frame
    assert 'pct_change' not in inspect.getsource(auto_trading_bot)
