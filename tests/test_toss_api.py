import re

import pytest
import requests

from core.order_execution import OrderStatusUnknown, execute_order
from core.toss_trading_api import TossAPIError, TossTradingAPI, load_credentials


class Reply:
    def __init__(self, status=200, body=None, headers=None):
        self.status_code, self._body, self.headers = status, body, headers or {}

    def json(self):
        if self._body is None:
            raise ValueError('not json')
        return self._body


def ok(result):
    return Reply(200, {'result': result})


def err(status, code, headers=None):
    return Reply(status, {'error': {'code': code, 'message': code}}, headers)


ACCOUNTS = ok([{'accountNo': '12345678901', 'accountSeq': 7, 'accountType': 'BROKERAGE'}])


class FakeToss:
    """경로별로 준비한 응답을 순서대로 돌려주는 가짜 서버. 마지막 응답은 반복된다."""

    def __init__(self):
        self.calls = []
        self.tokens = 0
        self.routes = {'GET /api/v1/accounts': [ACCOUNTS]}

    def on(self, route, *replies):
        self.routes[route] = list(replies)

    def request(self, method, url, headers=None, params=None, data=None, json=None, timeout=None):
        path = url.replace('https://openapi.tossinvest.com', '')
        call = {'route': f'{method} {path}', 'headers': headers or {}, 'params': params,
                'data': data, 'json': json}
        self.calls.append(call)
        assert timeout, '타임아웃 없는 요청'
        if path == '/oauth2/token' and call['route'] not in self.routes:
            self.tokens += 1
            return Reply(200, {'access_token': f'token-{self.tokens}', 'token_type': 'Bearer',
                               'expires_in': 86400})
        queue = self.routes[call['route']]
        reply = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(reply, BaseException):
            raise reply
        return reply

    def sent(self, route):
        return [c for c in self.calls if c['route'] == route]


@pytest.fixture
def server():
    return FakeToss()


@pytest.fixture
def clock():
    class Clock:
        now, sleeps = 1_000_000.0, []

        def time(self):
            return self.now

        def sleep(self, seconds):
            self.sleeps.append(seconds)
            self.now += seconds
    c = Clock()
    c.sleeps = []
    return c


@pytest.fixture
def make(server, clock):
    def build(**kwargs):
        return TossTradingAPI('my-client', 'my-secret', session=server,
                              sleep=clock.sleep, now=clock.time, **kwargs)
    return build


@pytest.fixture
def api(make):
    a = make()
    assert a.authenticate()
    return a


ORDERS = 'POST /api/v1/orders'
ACCEPTED = ok({'orderId': 'o-1', 'clientOrderId': 'x'})


# ── 키 파일 ────────────────────────────────────────────────────────────

def test_credentials_read_only_toss_entries(tmp_path, monkeypatch):
    path = tmp_path / 'keys.txt'
    path.write_text('\ufeffClient Id= abc\nClient Secret = "d=ef"\nPAPER_TRADING=false\n'
                    'HT_API_KEY=old\n', encoding='utf-8')
    monkeypatch.setenv('TOSS_KEY_FILE', str(path))
    assert load_credentials() == ('abc', 'd=ef')
    import os
    assert 'PAPER_TRADING' not in os.environ and 'HT_API_KEY' not in os.environ


def test_credentials_accept_toss_prefix(tmp_path, monkeypatch):
    path = tmp_path / 'keys.txt'
    path.write_text('TOSS_CLIENT_ID=abc\nTOSS_CLIENT_SECRET=def\n', encoding='utf-8')
    monkeypatch.setenv('TOSS_KEY_FILE', str(path))
    assert load_credentials() == ('abc', 'def')


def test_missing_credentials_error_does_not_leak_values(tmp_path, monkeypatch):
    path = tmp_path / 'keys.txt'
    path.write_text('Client Secret=TOPSECRET\n', encoding='utf-8')
    monkeypatch.setenv('TOSS_KEY_FILE', str(path))
    with pytest.raises(TossAPIError) as e:
        load_credentials()
    assert 'TOPSECRET' not in str(e.value)


# ── 토큰·계좌 ──────────────────────────────────────────────────────────

def test_authenticate_sends_form_and_selects_account(api, server):
    form = server.sent('POST /oauth2/token')[0]['data']
    assert form == {'grant_type': 'client_credentials', 'client_id': 'my-client',
                    'client_secret': 'my-secret'}
    server.on('GET /api/v1/holdings', ok({'items': [], 'marketValue': {'amount': {'krw': '0'}}}))
    api.get_holdings()
    headers = server.sent('GET /api/v1/holdings')[0]['headers']
    assert headers['Authorization'] == 'Bearer token-1'
    assert headers['X-Tossinvest-Account'] == '7'


def test_second_process_reuses_token_file(api, make, server):
    assert make().authenticate()
    assert server.tokens == 1


def test_expired_token_is_reissued(api, make, server, clock):
    clock.now += 86400
    assert make().authenticate()
    assert server.tokens == 2


def test_revoked_token_picks_up_token_from_other_process(make, server):
    a, b = make(), make()
    a.authenticate(), b.authenticate()
    server.on('GET /api/v1/holdings', err(401, 'token-revoked'),
              ok({'items': [], 'marketValue': {'amount': {'krw': '0'}}}))
    b._token = 'stale'           # 다른 프로세스가 이미 token-1로 바꿔 둔 상황
    assert b.get_holdings() == {}
    assert server.tokens == 1    # 새로 발급하면 a의 토큰이 죽는다


def test_revoked_shared_token_is_reissued(api, server):
    server.on('GET /api/v1/holdings', err(401, 'token-revoked'),
              ok({'items': [], 'marketValue': {'amount': {'krw': '0'}}}))
    assert api.get_holdings() == {}
    assert server.tokens == 2


def test_other_client_does_not_reuse_token(api, server, clock):
    TossTradingAPI('other', 's', session=server, sleep=clock.sleep, now=clock.time).authenticate()
    assert server.tokens == 2


def test_token_file_has_no_credentials(api, tmp_path):
    text = (tmp_path / 'state' / 'toss_token.json').read_text(encoding='utf-8')
    assert 'my-secret' not in text and 'my-client' not in text


def test_ip_not_allowed_explains_what_to_do(make, server, capsys):
    server.on('POST /oauth2/token', Reply(403, {'error': 'access_denied',
                                                'error_description': 'IP address not allowed'}))
    assert make().authenticate() is False
    out = capsys.readouterr().out
    assert '허용 IP' in out and 'my-secret' not in out


def test_multiple_accounts_are_not_chosen_automatically(make, server, capsys):
    two = [{'accountNo': '11111111111', 'accountSeq': 1, 'accountType': 'BROKERAGE'},
           {'accountNo': '22222222222', 'accountSeq': 2, 'accountType': 'BROKERAGE'}]
    server.on('GET /api/v1/accounts', ok(two))
    assert make().authenticate() is False
    out = capsys.readouterr().out
    assert '11111111111' not in out and '22222222222' not in out
    assert make(account_seq='2').authenticate() is True
    assert make(account_seq='9').authenticate() is False


# ── 조회 ───────────────────────────────────────────────────────────────

HOLDINGS = ok({
    'items': [
        {'symbol': 'AAPL', 'marketCountry': 'US', 'quantity': '3.7', 'lastPrice': '100'},
        {'symbol': 'TSLA', 'marketCountry': 'US', 'quantity': '0.5', 'lastPrice': '100'},
        {'symbol': '005930', 'marketCountry': 'KR', 'quantity': '10', 'lastPrice': '70000'},
    ],
    'marketValue': {'amount': {'krw': '700000', 'usd': '420'}},
})


def test_holdings_split_by_market_and_floor_fractions(api, server):
    server.on('GET /api/v1/holdings', HOLDINGS)
    assert api.get_holdings() == {'AAPL': 3}
    assert api.get_holdings_domestic() == {'005930': 10}
    assert api.get_holding_qty('AAPL') == 3
    assert api.get_holding_qty('MSFT') == 0
    assert api.get_holding_qty_domestic('005930') == 10


def test_query_failures_are_distinguishable_from_empty(api, server):
    server.on('GET /api/v1/holdings', err(500, 'internal-error'))
    server.on('GET /api/v1/buying-power', err(500, 'internal-error'))
    server.on('GET /api/v1/orders/o-1', err(500, 'internal-error'))
    assert api.get_holdings() is None
    assert api.get_holding_qty('AAPL') == -1
    assert api.get_holding_qty_domestic('005930') == -1
    assert api.get_account_summary() is None
    assert api.get_order_fill('o-1') is None


def test_malformed_response_is_a_failure(api, server):
    server.on('GET /api/v1/holdings', Reply(200, None))
    assert api.get_holdings() is None


def test_account_summaries(api, server):
    server.on('GET /api/v1/holdings', HOLDINGS)
    server.on('GET /api/v1/buying-power', ok({'currency': 'USD', 'cashBuyingPower': '80.5'}))
    assert api.get_account_summary() == {'total_usd': 500.5, 'available_usd': 80.5}
    assert server.sent('GET /api/v1/buying-power')[-1]['params'] == {'currency': 'USD'}
    server.on('GET /api/v1/buying-power', ok({'currency': 'KRW', 'cashBuyingPower': '300000'}))
    assert api.get_account_summary_domestic() == {'total_krw': 1000000.0, 'available_krw': 300000.0}


def test_null_usd_value_counts_as_zero(api, server):
    server.on('GET /api/v1/holdings', ok({'items': [], 'marketValue': {'amount': {'krw': '0', 'usd': None}}}))
    server.on('GET /api/v1/buying-power', ok({'cashBuyingPower': '80'}))
    assert api.get_account_summary() == {'total_usd': 80.0, 'available_usd': 80.0}


def test_rate_limit_waits_retry_after(api, server, clock):
    server.on('GET /api/v1/holdings', err(429, 'rate-limit-exceeded', {'Retry-After': '3'}), HOLDINGS)
    assert api.get_holdings() == {'AAPL': 3}
    assert clock.sleeps == [3.0]


# ── 주문 ───────────────────────────────────────────────────────────────

def test_us_order_body(api, server):
    server.on(ORDERS, ACCEPTED)
    assert api.order_buy('AAPL', 3, price=123.456) == {'output': {'ODNO': 'o-1'}}
    body = server.sent(ORDERS)[0]['json']
    cid = body.pop('clientOrderId')
    assert re.fullmatch(r'[a-zA-Z0-9\-_]{1,36}', cid)
    assert body == {'symbol': 'AAPL', 'side': 'BUY', 'orderType': 'LIMIT',
                    'quantity': '3', 'price': '123.45'}


def test_domestic_order_price_matches_tick(api, server):
    server.on(ORDERS, ACCEPTED)
    api.order_sell_domestic('005930', 2, price=70049)
    body = server.sent(ORDERS)[0]['json']
    assert (body['side'], body['price']) == ('SELL', '70000')


def test_each_order_has_its_own_client_id(api, server):
    server.on(ORDERS, ACCEPTED)
    api.order_buy('AAPL', 1, price=10)
    api.order_buy('AAPL', 1, price=10)
    a, b = (c['json']['clientOrderId'] for c in server.sent(ORDERS))
    assert a != b


@pytest.mark.parametrize('qty,price', [(0, 10), (1.5, 10), (1, 0), (-1, 10)])
def test_invalid_orders_are_not_sent(api, server, qty, price):
    assert api.order_buy('AAPL', qty, price=price) is None
    assert server.sent(ORDERS) == []


def test_high_value_order_is_not_auto_confirmed(api, server):
    assert api.order_buy_domestic('005930', 2000, price=70000) is None
    assert server.sent(ORDERS) == []


def test_business_rejection_is_none_and_not_retried(api, server):
    server.on(ORDERS, err(422, 'insufficient-buying-power'))
    assert api.order_buy('AAPL', 1, price=10) is None
    assert len(server.sent(ORDERS)) == 1


def test_opposite_pending_order_is_rejection(api, server):
    server.on(ORDERS, err(409, 'opposite-pending-order-exists'))
    assert api.order_buy('AAPL', 1, price=10) is None


@pytest.mark.parametrize('first', [
    requests.exceptions.ReadTimeout(), requests.exceptions.ConnectionError(),
    err(500, 'internal-error'), err(409, 'request-in-progress'), Reply(200, None),
])
def test_ambiguous_result_retries_same_request(api, server, first):
    server.on(ORDERS, first, ACCEPTED)
    assert api.order_buy('AAPL', 1, price=10) == {'output': {'ODNO': 'o-1'}}
    a, b = (c['json'] for c in server.sent(ORDERS))
    assert a == b


def test_never_resolved_order_is_unknown(api, server, clock):
    start = clock.now
    server.on(ORDERS, requests.exceptions.ReadTimeout())
    with pytest.raises(OrderStatusUnknown):
        api.order_buy('AAPL', 1, price=10)
    assert clock.now - start < 600   # 멱등 키 유효 시간(10분) 안에서만 재시도


def test_error_after_ambiguous_attempt_is_still_unknown(api, server):
    server.on(ORDERS, requests.exceptions.ReadTimeout(), err(422, 'order-hours-closed'))
    with pytest.raises(OrderStatusUnknown):
        api.order_buy('AAPL', 1, price=10)


def test_long_retry_after_does_not_outlive_idempotency_window(api, server, clock):
    start = clock.now
    server.on(ORDERS, requests.exceptions.ReadTimeout(),
              err(429, 'rate-limit-exceeded', {'Retry-After': '900'}))
    with pytest.raises(OrderStatusUnknown):
        api.order_buy('AAPL', 1, price=10)
    assert clock.now - start < 600


def test_rate_limited_only_order_is_rejected_not_unknown(api, server):
    server.on(ORDERS, err(429, 'rate-limit-exceeded', {'Retry-After': '1'}))
    assert api.order_buy('AAPL', 1, price=10) is None


def test_order_with_revoked_token_is_resent_with_new_token(api, server):
    server.on(ORDERS, err(401, 'token-revoked'), ACCEPTED)
    assert api.order_buy('AAPL', 1, price=10)
    a, b = server.sent(ORDERS)
    assert a['json'] == b['json'] and b['headers']['Authorization'] == 'Bearer token-2'


def test_ctrl_c_while_sending_is_unknown(api, server, no_wait):
    server.on(ORDERS, KeyboardInterrupt())
    r = execute_order(api, 'BUY', 'AAPL', 1, 10)
    assert (r.status, r.interrupted) == ('unknown', True)


# ── 체결·취소 ──────────────────────────────────────────────────────────

def order(status, filled='0', avg=None):
    return ok({'orderId': 'o-1', 'status': status,
               'execution': {'filledQuantity': filled, 'averageFilledPrice': avg}})


@pytest.mark.parametrize('status,final', [
    ('PENDING', False), ('PARTIAL_FILLED', False), ('PENDING_CANCEL', False),
    ('FILLED', True), ('CANCELED', True), ('REJECTED', True), ('SOMETHING_NEW', False),
])
def test_order_fill(api, server, status, final):
    server.on('GET /api/v1/orders/o-1', order(status, '2', '10.5'))
    assert api.get_order_fill('o-1') == {'filled_qty': 2, 'avg_price': 10.5, 'final': final}


def test_order_fill_without_price(api, server):
    server.on('GET /api/v1/orders/o-1', order('PENDING'))
    assert api.get_order_fill('o-1')['avg_price'] is None


ORDER = {'output': {'ODNO': 'o-1'}}
CANCEL = 'POST /api/v1/orders/o-1/cancel'


def test_cancel_waits_until_original_order_is_cancelled(api, server):
    server.on(CANCEL, ok({'orderId': 'o-2'}))
    server.on('GET /api/v1/orders/o-1', order('PENDING_CANCEL'), order('CANCELED'))
    assert api.cancel_order(ORDER, 'AAPL', 1, 10) is True
    assert server.sent(CANCEL)[0]['json'] == {}
    assert len(server.sent('GET /api/v1/orders/o-1')) == 2


def test_cancel_still_pending_is_failure(api, server):
    server.on(CANCEL, ok({'orderId': 'o-2'}))
    server.on('GET /api/v1/orders/o-1', order('PENDING_CANCEL'))
    assert api.cancel_order(ORDER, 'AAPL', 1, 10) is False


@pytest.mark.parametrize('reply', [err(409, 'already-filled'), requests.exceptions.ReadTimeout()])
def test_cancel_error_is_settled_by_order_status(api, server, reply):
    server.on(CANCEL, reply)
    server.on('GET /api/v1/orders/o-1', order('FILLED', '1', '10'))
    assert api.cancel_order(ORDER, 'AAPL', 1, 10) is True


def test_execute_order_through_adapter(api, server, no_wait):
    server.on(ORDERS, ACCEPTED)
    server.on(CANCEL, ok({'orderId': 'o-2'}))
    server.on('GET /api/v1/orders/o-1', *[order('PARTIAL_FILLED', '2', '9.99')] * 20,
              order('CANCELED', '2', '9.99'))
    r = execute_order(api, 'BUY', 'AAPL', 5, 10.0)
    assert (r.status, r.filled_qty, r.avg_price) == ('partial', 2, 9.99)


def test_nothing_secret_is_printed(api, server, capsys):
    server.on(ORDERS, err(422, 'account-restricted'))
    api.order_buy('AAPL', 1, price=10)
    make_out = capsys.readouterr().out
    for secret in ('my-secret', 'my-client', 'token-1', '12345678901'):
        assert secret not in make_out


# ── 결과를 모르는 주문 찾기 ────────────────────────────────────────────

LIST = 'GET /api/v1/orders'
SENT_AT = 1_000_000.0


def listed(order_id='o-9', seconds=3, **over):
    from datetime import datetime, timezone
    at = datetime.fromtimestamp(SENT_AT + seconds, timezone.utc).isoformat()
    return {'orderId': order_id, 'symbol': 'AAPL', 'side': 'SELL', 'quantity': '10',
            'price': '95.50', 'orderedAt': at, **over}


def page(*items, cursor=None):
    return ok({'orders': list(items), 'nextCursor': cursor, 'hasNext': bool(cursor)})


def find(api):
    return api.find_order('SELL', 'AAPL', 10, 95.5, SENT_AT)


def test_find_order_matches_side_quantity_price(api, server):
    server.on(LIST, page(listed('buy', side='BUY'), listed('qty', quantity='9'), listed('o-9')), page())
    assert find(api) == {'output': {'ODNO': 'o-9'}}
    assert [c['params']['status'] for c in server.sent(LIST)] == ['OPEN', 'CLOSED']


def test_find_order_reads_every_page(api, server):
    server.on(LIST, page(), page(cursor='c2'), page(listed()))
    assert find(api) == {'output': {'ODNO': 'o-9'}}


def test_find_order_reports_absence_only_when_certain(api, server):
    server.on(LIST, page())
    assert find(api) is False
    server.on(LIST, page(listed('a'), listed('b')), page())      # 어느 쪽인지 모름
    assert find(api) is None
    server.on(LIST, page(listed(seconds=-900)), page())          # PC 시계가 틀렸을 수 있음
    assert find(api) is None
    server.on(LIST, err(400, 'bad'))
    assert find(api) is None


def test_order_is_not_resent_after_pc_sleep(api, server, clock):
    """멱등 키는 10분이면 만료된다. 절전에서 깨어난 뒤 다시 보내면 새 주문이 된다."""
    server.on(ORDERS, requests.Timeout(), ACCEPTED)
    api._sleep = lambda s: setattr(clock, 'now', clock.now + 3600)
    with pytest.raises(OrderStatusUnknown):
        api.order_buy('AAPL', 1, price=10)
    assert len(server.sent(ORDERS)) == 1


def test_order_is_not_resent_when_token_refresh_took_too_long(api, server, clock):
    server.on(ORDERS, err(401, 'expired-token'), ACCEPTED)
    real = api._load_token

    def slow(rejected=None):
        clock.now += 3600
        real(rejected=rejected)
    api._load_token = slow
    with pytest.raises(OrderStatusUnknown):
        api.order_buy('AAPL', 1, price=10)
    assert len(server.sent(ORDERS)) == 1
