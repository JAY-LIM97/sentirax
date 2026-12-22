"""공용 테스트 도구. 테스트는 절대 외부로 나가지 않는다."""
import itertools

import pytest
import requests

from core.order_execution import OrderStatusUnknown


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch, tmp_path):
    """실제 네트워크, 키 파일, 상태 파일을 건드리지 못하게 막는다."""
    def blocked(self, method, url, *args, **kwargs):
        raise AssertionError(f"테스트에서 네트워크 호출 시도: {method} {url}")

    monkeypatch.setattr(requests.Session, 'request', blocked)
    for name in ('PAPER_TRADING', 'TOSS_CLIENT_ID', 'TOSS_CLIENT_SECRET', 'TOSS_ACCOUNT_SEQ',
                 'PAPER_CASH_KRW', 'PAPER_CASH_USD'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('TOSS_KEY_FILE', str(tmp_path / 'no-such-key-file.txt'))
    monkeypatch.setenv('SENTIRAX_STATE_DIR', str(tmp_path / 'state'))
    monkeypatch.setattr('core.slack_notifier.SLACK_WEBHOOK_URL', '')


class FakeBroker:
    """봇이 쓰는 api 계약을 그대로 구현한 메모리 증권사.

    fill_ratio   : 접수 직후 체결되는 비율 (0이면 미체결)
    reject       : 거부할 (side, ticker) 집합
    unknown      : 접수 여부를 알 수 없는 (side, ticker) 집합
    """
    paper_trading = True

    def __init__(self, holdings=None, cash=100_000.0, fill_ratio=1.0):
        self.holdings = dict(holdings or {})
        self.cash = cash
        self.fill_ratio = fill_ratio
        self.reject = set()
        self.unknown = set()
        self.holdings_fail = False
        self.fill_query_fail = False
        self.cancel_ok = True
        self.find = None       # find_order 결과: 주문 dict / False(없음) / None(모름)
        self.find_calls = []
        self.summary = 'auto'
        self.fill_price = None
        self.placed = []       # (side, ticker, qty, price)
        self.cancelled = []
        self.orders = {}
        self._ids = itertools.count(1)

    def authenticate(self):
        return True

    def _order(self, side, ticker, qty, price):
        self.placed.append((side, ticker, qty, price))
        if (side, ticker) in self.unknown:
            raise OrderStatusUnknown(ticker, side)
        if (side, ticker) in self.reject:
            return None
        number = str(next(self._ids))
        self.orders[number] = {'side': side, 'ticker': ticker, 'qty': qty, 'filled': 0,
                               'price': self.fill_price or price}
        self.fill(number, int(qty * self.fill_ratio))
        return {'output': {'ODNO': number}}

    def fill(self, number, qty):
        order = self.orders[number]
        order['filled'] += qty
        sign = 1 if order['side'] == 'BUY' else -1
        held = self.holdings.get(order['ticker'], 0) + sign * qty
        self.holdings[order['ticker']] = held
        if held == 0:
            del self.holdings[order['ticker']]
        self.cash -= sign * qty * order['price']

    def order_buy(self, ticker, quantity, price=0):
        return self._order('BUY', ticker, quantity, price)

    def order_sell(self, ticker, quantity, price=0):
        return self._order('SELL', ticker, quantity, price)

    order_buy_domestic = order_buy
    order_sell_domestic = order_sell

    def get_order_fill(self, order_no, domestic=False):
        if self.fill_query_fail:
            return None
        order = self.orders[order_no]
        return {'filled_qty': order['filled'],
                'avg_price': order['price'] if order['filled'] else 0.0}

    def cancel_order(self, order, ticker, qty, price, domestic=False):
        self.cancelled.append(order['output']['ODNO'])
        return self.cancel_ok

    def find_order(self, side, ticker, qty, price, sent_at, domestic=False):
        self.find_calls.append((side, ticker, qty, price))
        return self.find

    def get_holdings(self):
        return None if self.holdings_fail else dict(self.holdings)

    get_holdings_domestic = get_holdings

    def get_holding_qty(self, ticker):
        return -1 if self.holdings_fail else self.holdings.get(ticker, 0)

    get_holding_qty_domestic = get_holding_qty

    def get_account_summary(self):
        if self.summary != 'auto':
            return self.summary
        return {'total_usd': self.cash, 'available_usd': self.cash}

    def get_account_summary_domestic(self):
        if self.summary != 'auto':
            return self.summary
        return {'total_krw': self.cash, 'available_krw': self.cash}


@pytest.fixture
def broker():
    return FakeBroker()


@pytest.fixture
def no_wait(monkeypatch):
    """체결 대기를 실제 시간 없이 진행시킨다."""
    clock = {'now': 0.0}
    monkeypatch.setattr('core.order_execution.time.monotonic', lambda: clock['now'])
    monkeypatch.setattr('core.order_execution.time.sleep',
                        lambda s: clock.__setitem__('now', clock['now'] + s))
    return clock
