from datetime import datetime, timedelta

import numpy as np
import pytest

import core.scalping_base as base
from scripts.domestic_scalping_bot import DomesticScalpingBot
from scripts.scalping_bot import ScalpingBot
from tests.conftest import FakeBroker

pytestmark = pytest.mark.usefixtures('no_wait')

CONFIG = {
    'scalping': {'max_positions': 5, 'min_probability': 0.55, 'only_tickers': ['AAPL', 'MSFT']},
    'domestic_scalping': {'max_positions': 5, 'min_probability': 0.55,
                          'only_tickers': ['AAPL', 'MSFT']},
    'allocation': {'scalping_pct': 0.6, 'scalping_step_pct': 0.1, 'cash_buffer_pct': 0.15,
                   'scalping_step2_min_profit_pct': 1.0},
    'risk': {'max_daily_loss_pct': -10.0, 'stop_all_trading': False},
}


class Learner:
    feature_names = []

    def __init__(self):
        self.updates = []

    def is_ready(self):
        return True

    def update(self, features, pnl, reason, **k):
        self.updates.append((round(pnl, 2), reason))


@pytest.fixture(autouse=True)
def config(monkeypatch, tmp_path):
    import copy
    cfg = copy.deepcopy(CONFIG)
    monkeypatch.setattr(base, 'load_strategy_config', lambda: cfg)
    monkeypatch.setattr(base, 'RESULTS_DIR', str(tmp_path / 'results'))
    monkeypatch.setattr(base, 'is_open', lambda m: True)
    monkeypatch.setattr(base, 'past_force_close', lambda m: False)
    return cfg


@pytest.fixture(params=[ScalpingBot, DomesticScalpingBot], ids=['US', 'KR'])
def bot(request, broker):
    b = request.param(broker)
    b.online_learner = Learner()
    b.prices = {'AAPL': 100.0, 'MSFT': 100.0}
    b.latest_price = lambda ticker: b.prices[ticker]
    return b


def signal(ticker, price=100.0, **over):
    return {'ticker': ticker, 'yf_ticker': ticker, 'name': ticker, 'signal': 1, 'buy_prob': 0.9,
            'buy_prob_adj': 0.9, 'price': price, 'tp': 3.0, 'sl': 2.0, 's1': 0, 's2': 0, 's3': 0,
            'signal_score': 0, 'breakdown_risk': False, 'w_ol': 0.0, 'ol_prob': None,
            'gbm_prob': 0.9, 'entry_features_raw': np.array([[1.0, 2.0]]), **over}


def enter(bot, ticker='AAPL', qty=10, execute=True):
    bot.enter_position(ticker, signal(ticker), qty, execute)


# ── 진입 ───────────────────────────────────────────────────────────────

def test_position_records_actual_fill(bot, broker):
    broker.fill_ratio, broker.fill_price = 0.4, 99.0
    enter(bot)
    assert bot.positions['AAPL']['quantity'] == 4
    assert bot.positions['AAPL']['entry_price'] == 99.0


def test_no_position_without_fill(bot, broker):
    broker.fill_ratio = 0
    enter(bot)
    assert bot.positions == {} and broker.cancelled == ['1']


def test_unknown_buy_blocks_further_orders_on_ticker(bot, broker, config):
    broker.unknown.add(('BUY', 'AAPL'))
    bot.predict_entry = lambda t, m: signal(t)
    models = {'AAPL': {'params': {}}}
    bot.run_scalping_cycle(models, execute=True)
    bot.run_scalping_cycle(models, execute=True)
    assert len(broker.placed) == 1 and bot.positions == {}


def test_unknown_buy_is_settled_next_cycle(bot, broker):
    broker.fill_ratio, broker.cancel_ok = 0, False
    enter(bot)
    assert bot.positions == {} and 'AAPL' in bot.unconfirmed
    broker.fill('1', 10)
    broker.cancel_ok = True
    bot.resolve_unconfirmed()
    assert bot.positions['AAPL']['quantity'] == 10 and bot.unconfirmed == {}


def test_partially_known_buy_is_not_double_counted(bot, broker):
    broker.fill_ratio, broker.cancel_ok = 0.4, False
    enter(bot)
    assert bot.positions['AAPL']['quantity'] == 4
    broker.fill('1', 3)
    broker.cancel_ok = True
    bot.resolve_unconfirmed()
    assert bot.positions['AAPL']['quantity'] == 7


def test_no_buy_when_balance_unknown(bot, broker):
    broker.summary = None
    bot.predict_entry = lambda t, m: signal(t)
    bot.run_scalping_cycle({'AAPL': {'params': {}}}, execute=True)
    assert broker.placed == []


def test_quantity_is_six_percent_of_account(bot, broker):
    bot.predict_entry = lambda t, m: signal(t)
    bot.run_scalping_cycle({'AAPL': {'params': {}}}, execute=True)
    assert broker.placed == [('BUY', 'AAPL', 60, 100.0)]


def test_prediction_error_does_not_stop_other_tickers(bot, broker):
    def predict(ticker, _):
        if ticker == 'AAPL':
            raise RuntimeError('yfinance')
        return signal(ticker)
    bot.predict_entry = predict
    bot.run_scalping_cycle({'AAPL': {'params': {}}, 'MSFT': {'params': {}}}, execute=True)
    assert list(bot.positions) == ['MSFT']


# ── 청산 ───────────────────────────────────────────────────────────────

def test_take_profit_closes_and_logs(bot, broker):
    enter(bot)
    bot.prices['AAPL'] = 104.0
    bot.check_positions(execute=True)
    assert bot.positions == {} and broker.holdings == {}
    assert bot.trade_log[0]['pnl_pct'] == pytest.approx(4.0)
    assert bot.online_learner.updates == [(4.0, 'TP')]


@pytest.mark.parametrize('failure', ['reject', 'unfilled'])
def test_failed_sell_keeps_position_and_retries(bot, broker, failure):
    enter(bot)
    bot.prices['AAPL'] = 95.0
    if failure == 'reject':
        broker.reject.add(('SELL', 'AAPL'))
    else:
        broker.fill_ratio = 0
    bot.check_positions(execute=True)
    assert bot.positions['AAPL']['quantity'] == 10 and bot.trade_log == []
    broker.reject.clear()
    broker.fill_ratio = 1
    bot.check_positions(execute=True)
    assert bot.positions == {} and len(bot.trade_log) == 1


def test_partial_sells_make_one_trade_with_average_price(bot, broker):
    enter(bot)
    bot.prices['AAPL'], broker.fill_ratio = 96.0, 0.5
    bot.check_positions(execute=True)
    assert bot.positions['AAPL']['quantity'] == 5
    bot.prices['AAPL'], broker.fill_ratio = 94.0, 1
    bot.check_positions(execute=True)
    assert [t['exit_price'] for t in bot.trade_log] == [95.0]


def test_never_sells_shares_it_does_not_own(bot, broker):
    broker.holdings['AAPL'] = 50        # 스윙 봇 또는 개인 보유분
    enter(bot)
    bot.prices['AAPL'] = 95.0
    bot.check_positions(execute=True)
    assert broker.holdings == {'AAPL': 50}


def test_externally_sold_position_is_dropped_without_fake_trade(bot, broker):
    enter(bot)
    broker.holdings.clear()
    bot.prices['AAPL'] = 95.0
    bot.check_positions(execute=True)
    assert 'AAPL' in bot.positions      # 체결 직후 조회가 늦을 수 있어 한 번 더 확인한다
    bot.check_positions(execute=True)
    assert bot.positions == {} and bot.trade_log == [] and len(broker.placed) == 1
    assert bot.online_learner.updates == []


def test_stop_loss_still_sells_when_holdings_query_fails(bot, broker):
    enter(bot)
    broker.holdings_fail = True
    bot.prices['AAPL'] = 95.0
    bot.check_positions(execute=True)
    assert broker.placed[-1][:3] == ('SELL', 'AAPL', 10)


def test_unknown_sell_is_not_repeated(bot, broker):
    enter(bot)
    bot.prices['AAPL'] = 95.0
    broker.unknown.add(('SELL', 'AAPL'))
    bot.check_positions(execute=True)
    bot.check_positions(execute=True)
    assert len(broker.placed) == 2 and 'AAPL' in bot.positions


def test_unknown_sell_without_order_number_clears_once_shares_are_gone(bot, broker):
    enter(bot)
    bot.prices['AAPL'] = 95.0
    broker.unknown.add(('SELL', 'AAPL'))
    bot.check_positions(execute=True)
    bot.resolve_unconfirmed()
    assert 'AAPL' in bot.unconfirmed
    broker.holdings.clear()
    bot.resolve_unconfirmed()
    assert bot.unconfirmed == {} and bot.positions == {}


def test_step2_adds_only_filled_quantity(bot, broker):
    enter(bot)
    bot.prices['AAPL'], broker.fill_ratio = 102.0, 0.5
    bot.check_positions(execute=True)
    added = broker.orders['2']['filled']
    pos = bot.positions['AAPL']
    assert added > 0 and pos['quantity'] == 10 + added and pos['step'] == 2
    assert pos['entry_price'] == pytest.approx((1000 + 102.0 * added) / (10 + added))


def test_timeout_after_30_minutes(bot):
    enter(bot)
    bot.positions['AAPL']['entry_time'] -= timedelta(minutes=31)
    bot.check_positions(execute=True)
    assert bot.trade_log[0]['reason'] == 'TIMEOUT'


# ── 시뮬레이션과 실주문 분리 ───────────────────────────────────────────

def test_simulation_never_sends_orders_even_past_loss_limit(bot, broker, config):
    enter(bot, execute=False)
    bot.trade_log.append({'ticker': 'X', 'pnl_pct': -50.0})
    bot.prices['AAPL'] = 90.0
    bot.run_scalping_cycle({}, execute=False)
    assert broker.placed == [] and bot.positions == {}


def test_simulated_position_is_not_restored(bot, broker):
    enter(bot, execute=False)
    bot._save_checkpoint()
    assert type(bot)(broker).positions == {}


def test_simulation_leaves_real_position_alone(bot, broker):
    enter(bot)
    bot.prices['AAPL'] = 90.0
    bot.check_positions(execute=False)
    assert 'AAPL' in bot.positions and len(broker.placed) == 1


def test_loss_limit_blocks_entries_but_manages_positions(bot, broker):
    enter(bot)
    bot.trade_log.append({'ticker': 'X', 'pnl_pct': -50.0})
    bot.prices['AAPL'] = 90.0
    bot.predict_entry = lambda t, m: signal(t)
    bot.run_scalping_cycle({'MSFT': {'params': {}}}, execute=True)
    assert bot.positions == {}
    assert [o[0] for o in broker.placed] == ['BUY', 'SELL']


# ── 체크포인트 ─────────────────────────────────────────────────────────

def test_old_position_is_restored_so_it_can_be_closed(bot, broker):
    enter(bot)
    bot.positions['AAPL']['entry_time'] -= timedelta(days=3)
    bot._save_checkpoint()
    again = type(bot)(broker)
    assert again.positions['AAPL']['quantity'] == 10
    assert again.positions['AAPL']['entry_features_raw'].tolist() == [[1.0, 2.0]]


def test_position_is_saved_immediately_after_fill(bot, broker):
    enter(bot)
    assert 'AAPL' in type(bot)(broker).positions


def test_unconfirmed_order_survives_restart(bot, broker):
    broker.fill_ratio, broker.cancel_ok = 0, False
    enter(bot)
    broker.fill('1', 10)
    broker.cancel_ok = True
    again = type(bot)(broker)
    again.resolve_unconfirmed()
    assert again.positions['AAPL']['quantity'] == 10


def test_paper_and_live_checkpoints_are_separate(bot):
    enter(bot)
    live = FakeBroker()
    live.paper_trading = False
    assert type(bot)(live).positions == {}


def test_yesterdays_losses_do_not_count_today(bot, broker):
    old = datetime.now() - timedelta(days=2)
    bot.trade_log.append({'ticker': 'X', 'name': 'X', 'entry_price': 1, 'exit_price': 1,
                          'pnl_pct': -50.0, 'reason': 'SL', 'entry_time': old, 'exit_time': old})
    bot._save_checkpoint()
    assert type(bot)(broker).trade_log == []


# ── 전체 청산·반복 실행 ────────────────────────────────────────────────

def test_force_close_keeps_positions_that_failed_to_sell(bot, broker):
    enter(bot, 'AAPL')
    enter(bot, 'MSFT')
    broker.reject.add(('SELL', 'AAPL'))
    bot.force_close_all('MARKET_CLOSE', execute=True)
    assert list(bot.positions) == ['AAPL']


def run_loop(bot, monkeypatch, is_open=True, past=False, holiday=False, **kwargs):
    monkeypatch.setattr(base, 'is_open', lambda m: is_open)
    monkeypatch.setattr(base, 'past_force_close', lambda m: past)
    monkeypatch.setattr(base, 'is_holiday', lambda m, d: holiday)
    cycles = []

    def sleep(_):
        cycles.append(1)
        if len(cycles) >= 3:
            raise KeyboardInterrupt
    monkeypatch.setattr(base.time, 'sleep', sleep)
    bot.run_continuous({}, execute=True, **kwargs)


def test_loop_closes_everything_before_market_close(bot, broker, monkeypatch):
    enter(bot)
    run_loop(bot, monkeypatch, past=True)
    assert bot.positions == {} and broker.holdings == {}


def test_loop_does_not_order_while_market_closed(bot, broker, monkeypatch):
    enter(bot)
    bot.prices['AAPL'] = 90.0
    run_loop(bot, monkeypatch, is_open=False)
    assert len(broker.placed) == 1


def test_loop_survives_cycle_error(bot, monkeypatch):
    calls = []
    def cycle(*a, **k):
        calls.append(1)
        raise RuntimeError('boom')
    bot.run_scalping_cycle = cycle
    run_loop(bot, monkeypatch)
    assert len(calls) == 3


def test_emergency_stop_liquidates(bot, broker, monkeypatch, config):
    enter(bot)
    config['risk']['stop_all_trading'] = True
    run_loop(bot, monkeypatch)
    assert broker.holdings == {}


def test_ctrl_c_during_order_records_fill_then_stops(bot, broker, monkeypatch):
    broker.fill_ratio = 0.4
    def interrupt(_):
        raise KeyboardInterrupt
    monkeypatch.setattr('core.order_execution.time.sleep', interrupt)
    with pytest.raises(KeyboardInterrupt):
        enter(bot)
    assert bot.positions['AAPL']['quantity'] == 4
    assert type(bot)(broker).positions['AAPL']['quantity'] == 4


def test_missing_price_never_trades(bot, broker):
    enter(bot)
    bot.prices['AAPL'] = float('nan')
    bot.positions['AAPL']['entry_time'] -= timedelta(minutes=31)
    bot.check_positions(execute=True)
    bot.force_close_all('MARKET_CLOSE', execute=True)   # 마지막으로 아는 가격으로 청산
    assert broker.placed[-1] == ('SELL', 'AAPL', 10, 100.0)
    assert len(broker.placed) == 2


# ── 전송 중 종료, 결과 미확인 ──────────────────────────────────────────

def later(monkeypatch, seconds=600):
    import time
    now = time.time() + seconds
    monkeypatch.setattr(base.time, 'time', lambda: now)


def test_order_is_recorded_before_it_is_sent(bot, broker):
    """전송 도중 프로세스가 죽어도 다시 켰을 때 그 주문을 찾는다."""
    class Killed(BaseException):
        pass

    def die(*a, **k):
        raise Killed
    broker.order_buy = broker.order_buy_domestic = die
    with pytest.raises(Killed):
        enter(bot)
    again = type(bot)(broker)
    assert again.unconfirmed['AAPL']['side'] == 'BUY'
    broker.orders['9'] = {'side': 'BUY', 'ticker': 'AAPL', 'qty': 10, 'filled': 10, 'price': 100.0}
    broker.find = {'output': {'ODNO': '9'}}
    again.resolve_unconfirmed()
    assert again.positions['AAPL']['quantity'] == 10 and again.unconfirmed == {}


def test_ctrl_c_during_cancel_keeps_the_order_on_record(bot, broker):
    broker.fill_ratio = 0.4

    def interrupt(*a, **k):
        raise KeyboardInterrupt
    broker.cancel_order = interrupt
    with pytest.raises(KeyboardInterrupt):
        enter(bot)
    again = type(bot)(broker)
    assert again.positions['AAPL']['quantity'] == 4
    assert again.unconfirmed['AAPL']['order'] == {'output': {'ODNO': '1'}}


def test_stop_loss_resumes_once_broker_shows_sell_never_arrived(bot, broker, monkeypatch):
    enter(bot)
    bot.prices['AAPL'] = 95.0
    broker.unknown.add(('SELL', 'AAPL'))
    bot.check_positions(execute=True)
    broker.unknown.clear()
    broker.find = False
    bot.resolve_unconfirmed()
    assert 'AAPL' in bot.unconfirmed        # 방금 보낸 주문은 목록에 늦게 나올 수 있다
    later(monkeypatch)
    bot.resolve_unconfirmed()
    bot.check_positions(execute=True)
    assert bot.positions == {} and broker.holdings == {}


def test_unresolved_order_alerts_every_cycle(bot, broker, monkeypatch):
    broker.unknown.add(('BUY', 'AAPL'))
    enter(bot)
    alerts = []
    monkeypatch.setattr(bot, '_alert', alerts.append)
    later(monkeypatch)
    bot.resolve_unconfirmed()
    bot.resolve_unconfirmed()
    assert len(alerts) == 2


# ── 장 시간, 중복 실행 ─────────────────────────────────────────────────

def test_single_cycle_does_not_order_while_market_closed(bot, broker, monkeypatch):
    enter(bot)
    bot.prices['AAPL'] = 90.0
    monkeypatch.setattr(base, 'is_open', lambda m: False)
    bot.predict_entry = lambda t, m: signal(t)
    bot.run_scalping_cycle({'MSFT': {'params': {}}}, execute=True)
    assert len(broker.placed) == 1


def test_no_new_entry_right_before_close(bot, broker, monkeypatch):
    monkeypatch.setattr(base, 'past_force_close', lambda m: True)
    bot.predict_entry = lambda t, m: signal(t)
    bot.run_scalping_cycle({'MSFT': {'params': {}}}, execute=True)
    assert broker.placed == []


def test_second_copy_refuses_to_trade(bot, broker):
    enter(bot)
    bot.prices['AAPL'] = 90.0
    other = type(bot)(broker)
    with bot.exclusive():
        with pytest.raises(RuntimeError, match='이미 실행 중'):
            with other.exclusive():
                pass


def test_checkpoint_is_reloaded_after_taking_the_lock(bot, broker):
    enter(bot)
    stale = type(bot)(broker)
    bot.force_close_all('X', execute=True)
    with stale.exclusive():
        assert stale.positions == {}


# ── 신호 자료의 신선도와 실전 승인 ─────────────────────────────────────

class Model:
    classes_ = [0, 1]

    def predict_proba(self, X):
        return np.array([[0.1, 0.9]])


class Scaler:
    def transform(self, X):
        return X


def model_data(days_old=1):
    when = datetime.now() - timedelta(days=days_old)
    return {'model': Model(), 'scaler': Scaler(), 'feature_names': ['rsi_14m'],
            'params': {'take_profit': 1.5, 'stop_loss': 1.0}, 'train_date': f'{when:%Y-%m-%d %H:%M:%S}'}


def recent_bars(minutes_late=0, days=2):
    import pandas as pd
    from tests.test_signals import minutes
    df = minutes(days)
    end = pd.Timestamp.now(tz='America/New_York').floor('min') - pd.Timedelta(minutes=1 + minutes_late)
    df.index = pd.date_range(end=end, periods=len(df), freq='1min')
    return df


@pytest.fixture
def signal_bot(bot):
    bot.online_learner = type('L', (Learner,), {'is_ready': lambda self: False})()
    return bot


def test_entry_uses_fresh_data(signal_bot):
    signal_bot.intraday = lambda ticker: recent_bars()
    assert signal_bot.predict_entry('AAPL', model_data())['buy_prob'] == pytest.approx(0.9)


def test_delayed_quotes_give_no_entry(signal_bot):
    """국내 yfinance 1분봉은 약 20분 늦다. 20분 전 가격으로 스캘핑하지 않는다."""
    signal_bot.intraday = lambda ticker: recent_bars(minutes_late=20)
    assert signal_bot.predict_entry('AAPL', model_data()) is None


def test_expired_model_gives_no_entry(signal_bot):
    signal_bot.intraday = lambda ticker: recent_bars()
    assert signal_bot.predict_entry('AAPL', model_data(days_old=30)) is None


def test_incomplete_latest_features_give_no_entry(signal_bot):
    df = recent_bars()
    df.iloc[-1, df.columns.get_loc('Close')] = np.nan
    signal_bot.intraday = lambda ticker: df
    assert signal_bot.predict_entry('AAPL', model_data()) is None


def test_live_entries_need_approval_but_exits_do_not(bot, broker, config):
    enter(bot)
    bot.paper_trading = False
    bot.predict_entry = lambda t, m: signal(t)
    bot.prices['AAPL'] = 90.0
    bot.run_scalping_cycle({'MSFT': {'params': {}}}, execute=True)
    assert [o[:2] for o in broker.placed] == [('BUY', 'AAPL'), ('SELL', 'AAPL')]
    config[bot.CONFIG_KEY]['live_entry_approved'] = True
    bot.run_scalping_cycle({'MSFT': {'params': {}}}, execute=True)
    assert broker.placed[-1][:2] == ('BUY', 'MSFT')
