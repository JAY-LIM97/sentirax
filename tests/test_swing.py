import pandas as pd
import pytest

import core.swing_orders as swing
from core.swing_orders import run_swing_orders
from scripts import auto_trading_bot, domestic_swing_bot
from tests.conftest import FakeBroker

pytestmark = pytest.mark.usefixtures('no_wait')

CONFIG = {
    'swing': {'max_positions': 2, 'min_probability': 0.55},
    'domestic_swing': {'max_positions': 2, 'min_volume_ratio': 0, 'universe_tickers': ['A', 'B', 'C']},
    'allocation': {'swing_pct': 0.25, 'swing_per_trade_pct': 0.2, 'cash_buffer_pct': 0.15,
                   'strong_signal_threshold': 0.7, 'strong_signal_swing_pct': 0.4},
    'risk': {},
}


@pytest.fixture(autouse=True)
def environment(monkeypatch, tmp_path):
    import copy
    cfg = copy.deepcopy(CONFIG)
    monkeypatch.setattr(auto_trading_bot, 'load_strategy_config', lambda: cfg)
    monkeypatch.setattr(domestic_swing_bot, 'load_strategy_config', lambda: cfg)
    monkeypatch.setattr(domestic_swing_bot, 'RESULTS_DIR', str(tmp_path))
    monkeypatch.setattr(swing, 'is_open', lambda m: True)
    return cfg


def orders(broker, sells=(), buys=(), max_positions=5, universe=('A', 'B', 'C')):
    return run_swing_orders(broker, 'US', list(sells), list(buys), universe, max_positions, 0.15)


def test_sell_sells_everything_held(broker):
    broker.holdings = {'A': 37}
    orders(broker, sells=[('A', 100.0)])
    assert broker.placed == [('SELL', 'A', 37, 100.0)]


def test_sell_signal_without_holding_sends_nothing(broker):
    orders(broker, sells=[('A', 100.0)])
    assert broker.placed == []


def test_already_held_ticker_is_not_bought_again(broker):
    broker.holdings = {'A': 1}
    orders(broker, buys=[('A', 100.0, 0.05)])
    assert broker.placed == []


def test_unknown_holdings_stop_all_orders(broker):
    broker.holdings_fail = True
    orders(broker, sells=[('A', 100.0)], buys=[('B', 100.0, 0.05)])
    assert broker.placed == []


def test_max_positions_counts_only_universe_and_frees_on_sell(broker):
    broker.holdings = {'A': 1, 'PERSONAL': 5}
    orders(broker, sells=[('A', 100.0)], buys=[('B', 100.0, 0.05), ('C', 100.0, 0.05)], max_positions=1)
    assert [o[:2] for o in broker.placed] == [('SELL', 'A'), ('BUY', 'B')]


def test_failed_sell_does_not_free_a_slot(broker):
    broker.holdings = {'A': 1}
    broker.reject.add(('SELL', 'A'))
    orders(broker, sells=[('A', 100.0)], buys=[('B', 100.0, 0.05)], max_positions=1)
    assert [o[:2] for o in broker.placed] == [('SELL', 'A')]


def test_no_buy_when_balance_unknown(broker):
    broker.summary = None
    orders(broker, buys=[('A', 100.0, 0.05)])
    assert broker.placed == []


def test_unknown_buy_takes_a_slot(broker):
    broker.unknown.add(('BUY', 'A'))
    orders(broker, buys=[('A', 100.0, 0.05), ('B', 100.0, 0.05)], max_positions=1)
    assert len(broker.placed) == 1


def test_no_orders_while_market_closed(broker, monkeypatch):
    monkeypatch.setattr(swing, 'is_open', lambda m: False)
    broker.holdings = {'A': 1}
    orders(broker, sells=[('A', 100.0)])
    assert broker.placed == []


# ── 미국 스윙 ──────────────────────────────────────────────────────────

def predictions(bot, table):
    bot.predict_signal = lambda t: table[t] and {
        'ticker': t, 'date': None, 'price': 100.0, 'signal': table[t][0], 'signal_text': '',
        'buy_probability': table[t][1], 'sell_probability': 1 - table[t][1]}


def test_us_sell_signal_actually_sells(broker):
    broker.holdings = {'A': 9}
    bot = auto_trading_bot.AutoTradingBot(broker)
    predictions(bot, {'A': (0, 0.2)})
    bot.run_once(['A'], execute=True)
    assert broker.placed == [('SELL', 'A', 9, 100.0)]


def test_us_strong_signals_first_and_bigger(broker):
    bot = auto_trading_bot.AutoTradingBot(broker)
    predictions(bot, {'A': (1, 0.56), 'B': (1, 0.60), 'C': (1, 0.90), 'D': (1, 0.52)})
    bot.run_once(['A', 'B', 'C', 'D'], execute=True)
    # C: 25%×40%, B: 25%×20%, 최대 2종목
    assert [o[:3] for o in broker.placed] == [('BUY', 'C', 100), ('BUY', 'B', 45)]


def test_us_prediction_only_sends_nothing(broker):
    broker.holdings = {'A': 9}
    bot = auto_trading_bot.AutoTradingBot(broker)
    predictions(bot, {'A': (0, 0.2)})
    bot.run_once(['A'], execute=False)
    assert broker.placed == []


def test_us_forced_sell_and_disabled(broker, environment):
    broker.holdings = {'A': 9, 'B': 3}
    environment['swing'].update(forced_sell_tickers=['A'], disabled_tickers=['B'])
    bot = auto_trading_bot.AutoTradingBot(broker)
    bot.latest_price = lambda t: 50.0
    predictions(bot, {'A': (1, 0.9)})
    bot.run_once(['A', 'B'], execute=True)
    assert broker.placed == [('SELL', 'A', 9, 50.0)]   # 강제 매도 종목은 되사지 않는다


def test_emergency_stop(broker, environment):
    environment['risk']['stop_all_trading'] = True
    broker.holdings = {'A': 9}
    bot = auto_trading_bot.AutoTradingBot(broker)
    predictions(bot, {'A': (0, 0.1)})
    bot.run_once(['A'], execute=True)
    assert broker.placed == []


# ── 국내 스윙 ──────────────────────────────────────────────────────────

def test_kr_swing_sells_full_holding_and_buys(broker, monkeypatch):
    broker.holdings = {'A': 12}
    bot = domestic_swing_bot.DomesticSwingBot(broker)
    bot.get_daily_data = lambda t: pd.DataFrame({'x': [t]})
    def compute(df, cfg):
        t = df['x'][0][0]
        return {'price': 1000.0, 'rsi': 50, 'uptrend': True, 'vol_ratio': 2,
                'buy_signal': t == 'B', 'sell_signal': t == 'A'}
    bot.compute_signals = compute
    bot.run_once(execute=True)
    assert [o[:2] for o in broker.placed] == [('SELL', 'A'), ('BUY', 'B')]
    assert broker.placed[0][2] == 12


def test_missing_price_is_skipped(broker):
    broker.holdings = {'A': 1}
    orders(broker, sells=[('A', float('nan'))], buys=[('B', float('nan'), 0.05), ('C', 10.0, 0.05)])
    assert [o[:2] for o in broker.placed] == [('BUY', 'C')]


def test_unknown_buy_is_not_repeated_by_next_run(broker):
    broker.fill_ratio, broker.cancel_ok = 0, False
    orders(broker, buys=[('A', 100.0, 0.05)])
    orders(broker, buys=[('A', 100.0, 0.05)])
    assert len(broker.placed) == 1
    broker.cancel_ok = True                       # 다음 실행에서 취소가 확인되면 풀린다
    orders(broker, buys=[('A', 100.0, 0.05)])
    assert len(broker.placed) == 2


def test_order_interrupted_by_crash_blocks_ticker(broker):
    class Killed(BaseException):
        pass

    def die(*a, **k):
        raise Killed
    real, broker.order_buy = broker.order_buy, die
    with pytest.raises(Killed):
        orders(broker, buys=[('A', 100.0, 0.05)])
    broker.order_buy = real
    orders(broker, buys=[('A', 100.0, 0.05), ('B', 100.0, 0.05)])
    assert [o[1] for o in broker.placed] == ['B']


def test_two_swing_runs_cannot_overlap(broker):
    seen = []

    def nested():
        seen.append(orders(FakeBroker(), buys=[('B', 100.0, 0.05)]))
        return {}
    broker.get_holdings = nested
    orders(broker)
    assert seen == [[]]


@pytest.mark.parametrize('approved', [False, True])
def test_live_buys_need_approval_but_sells_do_not(broker, environment, approved):
    broker.paper_trading = False
    broker.holdings = {'A': 9}
    environment['swing']['live_entry_approved'] = approved
    bot = auto_trading_bot.AutoTradingBot(broker)
    predictions(bot, {'A': (0, 0.2), 'B': (1, 0.9)})
    bot.run_once(['A', 'B'], execute=True)
    assert [o[:2] for o in broker.placed] == [('SELL', 'A')] + ([('BUY', 'B')] if approved else [])


def test_expired_swing_model_gives_no_signal(broker, monkeypatch):
    bot = auto_trading_bot.AutoTradingBot(broker)
    monkeypatch.setattr(bot, 'load_model', lambda t: {'train_date': '2026-01-01 00:00:00'})
    assert bot.predict_signal('A') is None
