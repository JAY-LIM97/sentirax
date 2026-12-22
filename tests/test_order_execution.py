import pytest

from core.order_execution import cancel_and_settle, execute_order

pytestmark = pytest.mark.usefixtures('no_wait')


def test_full_fill_reports_actual_quantity_and_price(broker):
    broker.fill_price = 99.5
    r = execute_order(broker, 'BUY', 'AAPL', 10, 100.0)
    assert (r.status, r.filled_qty, r.avg_price) == ('filled', 10, 99.5)
    assert broker.cancelled == []


def test_rejected_order_has_no_fill(broker):
    broker.reject.add(('BUY', 'AAPL'))
    r = execute_order(broker, 'BUY', 'AAPL', 10, 100.0)
    assert (r.status, r.filled_qty) == ('rejected', 0)


def test_unfilled_order_is_cancelled_after_timeout(broker):
    broker.fill_ratio = 0
    r = execute_order(broker, 'BUY', 'AAPL', 10, 100.0)
    assert (r.status, r.filled_qty) == ('unfilled', 0)
    assert broker.cancelled == ['1']


def test_partial_fill_cancels_rest(broker):
    broker.fill_ratio = 0.4
    r = execute_order(broker, 'SELL', 'AAPL', 10, 100.0)
    assert (r.status, r.filled_qty) == ('partial', 4)
    assert broker.cancelled == ['1']


def test_fill_arriving_during_cancel_is_counted(broker):
    broker.fill_ratio = 0
    cancel = broker.cancel_order
    def racing(order, *a, **k):
        broker.fill('1', 10)
        return cancel(order, *a, **k)
    broker.cancel_order = racing
    r = execute_order(broker, 'BUY', 'AAPL', 10, 100.0)
    assert (r.status, r.filled_qty) == ('filled', 10)


def test_no_response_is_unknown_not_rejected(broker):
    broker.unknown.add(('BUY', 'AAPL'))
    r = execute_order(broker, 'BUY', 'AAPL', 10, 100.0)
    assert r.status == 'unknown'
    assert r.order is None


def test_failed_cancel_is_unknown_and_keeps_order_and_known_fill(broker):
    broker.fill_ratio, broker.cancel_ok = 0.4, False
    r = execute_order(broker, 'BUY', 'AAPL', 10, 100.0)
    assert (r.status, r.filled_qty) == ('unknown', 4)
    assert r.order == {'output': {'ODNO': '1'}}


def test_cancelled_but_fill_query_failing_is_unknown(broker):
    broker.fill_query_fail = True
    assert execute_order(broker, 'BUY', 'AAPL', 10, 100.0).status == 'unknown'


def test_query_exception_does_not_escape(broker):
    def boom(*a, **k):
        raise RuntimeError('network')
    broker.get_order_fill = boom
    assert execute_order(broker, 'BUY', 'AAPL', 10, 100.0).status == 'unknown'


def test_missing_average_price_falls_back_to_limit_price(broker):
    broker.get_order_fill = lambda *a, **k: {'filled_qty': 10, 'avg_price': None}
    assert execute_order(broker, 'BUY', 'AAPL', 10, 100.0).avg_price == 100.0


@pytest.mark.parametrize('qty,price', [(0, 100.0), (-1, 100.0), (5, 0)])
def test_invalid_order_is_never_sent(broker, qty, price):
    assert execute_order(broker, 'BUY', 'AAPL', qty, price).status == 'rejected'
    assert broker.placed == []


def test_final_state_skips_waiting_and_cancel(broker, no_wait):
    broker.get_order_fill = lambda *a, **k: {'filled_qty': 0, 'avg_price': None, 'final': True}
    r = execute_order(broker, 'BUY', 'AAPL', 10, 100.0)
    assert (r.status, broker.cancelled, no_wait['now']) == ('unfilled', [], 0.0)


def test_ctrl_c_while_waiting_cancels_and_reports(broker, monkeypatch):
    broker.fill_ratio = 0.4
    def interrupt(_):
        raise KeyboardInterrupt
    monkeypatch.setattr('core.order_execution.time.sleep', interrupt)
    r = execute_order(broker, 'BUY', 'AAPL', 10, 100.0)
    assert (r.status, r.filled_qty, r.interrupted) == ('partial', 4, True)
    assert broker.cancelled == ['1']


def test_domestic_uses_domestic_methods(broker):
    calls = []
    broker.order_buy_domestic = lambda t, q, price=0: calls.append((t, q, price))
    execute_order(broker, 'BUY', '005930', 3, 70000, domestic=True)
    assert calls == [('005930', 3, 70000)]


def test_settling_an_unknown_order_later(broker):
    broker.fill_ratio, broker.cancel_ok = 0, False
    r = execute_order(broker, 'BUY', 'AAPL', 10, 100.0)
    broker.fill('1', 7)
    broker.cancel_ok = True
    later = cancel_and_settle(broker, r.order, 'BUY', 'AAPL', 10, 100.0)
    assert (later.status, later.filled_qty) == ('partial', 7)
