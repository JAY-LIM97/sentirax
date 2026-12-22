import subprocess
import sys

import pytest

from core import broker as broker_module
from core.broker import create_broker, is_paper_trading
from core.order_execution import execute_order
from core.paper_broker import PaperBroker
from core.state import state_path


@pytest.fixture
def paper(monkeypatch):
    monkeypatch.setenv('PAPER_CASH_USD', '1000')
    monkeypatch.setenv('PAPER_CASH_KRW', '1000000')
    return PaperBroker()


def test_buy_charges_fee_and_survives_restart(paper):
    r = execute_order(paper, 'BUY', 'AAPL', 5, 100.0)
    assert (r.status, r.filled_qty, r.avg_price) == ('filled', 5, 100.0)
    again = PaperBroker()
    assert again.get_holdings() == {'AAPL': 5}
    assert again.get_account_summary() == {'total_usd': 999.5, 'available_usd': 499.5}


def test_sell_charges_fee(paper):
    paper.order_buy('AAPL', 5, price=100.0)
    paper.order_sell('AAPL', 5, price=110.0)
    assert paper.get_holdings() == {}
    assert paper.get_account_summary()['available_usd'] == pytest.approx(1000 - 500.5 + 549.45)


def test_domestic_sell_pays_transaction_tax(paper):
    paper.order_buy_domestic('005930', 10, price=70000)
    paper.order_sell_domestic('005930', 10, price=70000)
    # 매수 수수료 105 + 매도 수수료 105 + 거래세 1,400
    assert paper.get_account_summary_domestic()['available_krw'] == 1_000_000 - 105 - 105 - 1400


def test_markets_are_separate(paper):
    paper.order_buy_domestic('005930', 1, price=70000)
    assert paper.get_holdings() == {} and paper.get_holding_qty('005930') == 0
    assert paper.get_holding_qty_domestic('005930') == 1
    assert paper.get_account_summary()['available_usd'] == 1000


def test_cannot_overspend_or_oversell(paper):
    assert paper.order_buy('AAPL', 10, price=100.0) is None   # 수수료까지 1,001달러
    assert paper.order_sell('AAPL', 1, price=100.0) is None
    assert paper.get_account_summary()['available_usd'] == 1000


@pytest.mark.parametrize('qty,price', [(0, 10), (-1, 10), (1.5, 10), (1, 0)])
def test_invalid_orders_rejected(paper, qty, price):
    assert paper.order_buy('AAPL', qty, price=price) is None


def test_two_bots_share_one_account(paper):
    other = PaperBroker()
    paper.order_buy('AAPL', 5, price=100.0)
    assert other.order_buy('MSFT', 6, price=100.0) is None
    assert other.get_holding_qty('AAPL') == 5


def test_concurrent_processes_do_not_lose_orders(paper):
    code = ("from core.paper_broker import PaperBroker\n"
            "b = PaperBroker()\n"
            "for _ in range(10): assert b.order_buy('AAPL', 1, price=1.0)")
    procs = [subprocess.Popen([sys.executable, '-c', code]) for _ in range(3)]
    assert [p.wait() for p in procs] == [0, 0, 0]
    assert paper.get_holdings() == {'AAPL': 30}


def test_corrupt_state_is_not_silently_reset(paper):
    path = state_path('paper_account.json')
    with open(path, 'w') as f:
        f.write('{ broken')
    assert paper.get_holdings() is None
    assert paper.get_holding_qty('AAPL') == -1
    assert paper.get_account_summary() is None
    assert paper.order_buy('AAPL', 1, price=1.0) is None
    with pytest.raises(ValueError):
        PaperBroker()


def test_unknown_order_number(paper):
    assert paper.get_order_fill('nope') is None


# ── 팩토리 ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize('value', [None, '', 'true', 'True', '0', 'no', 'fals', 'real'])
def test_anything_but_false_is_paper(monkeypatch, value):
    if value is not None:
        monkeypatch.setenv('PAPER_TRADING', value)
    assert is_paper_trading()
    assert create_broker().paper_trading is True


@pytest.mark.parametrize('value', ['false', ' FALSE '])
def test_explicit_false_is_live(monkeypatch, value):
    monkeypatch.setenv('PAPER_TRADING', value)
    monkeypatch.setenv('TOSS_CLIENT_ID', 'a')
    monkeypatch.setenv('TOSS_CLIENT_SECRET', 'b')
    monkeypatch.setattr(broker_module.TossTradingAPI, 'authenticate', lambda self: True)
    assert create_broker().paper_trading is False


def test_live_connection_failure_does_not_fall_back_to_paper(monkeypatch):
    monkeypatch.setenv('PAPER_TRADING', 'false')
    monkeypatch.setenv('TOSS_CLIENT_ID', 'a')
    monkeypatch.setenv('TOSS_CLIENT_SECRET', 'b')
    monkeypatch.setattr(broker_module.TossTradingAPI, 'authenticate', lambda self: False)
    with pytest.raises(RuntimeError):
        create_broker()


def test_paper_mode_never_reads_keys(monkeypatch):
    def boom():
        raise AssertionError('키를 읽음')
    monkeypatch.setattr(broker_module, 'load_credentials', boom)
    create_broker()


def test_key_file_cannot_switch_to_live(monkeypatch, tmp_path):
    path = tmp_path / 'keys.txt'
    path.write_text('PAPER_TRADING=false\nClient Id=a\nClient Secret=b\n', encoding='utf-8')
    monkeypatch.setenv('TOSS_KEY_FILE', str(path))
    from core.toss_trading_api import load_credentials
    load_credentials()
    assert create_broker().paper_trading is True


@pytest.mark.parametrize('answer,expected', [('yes', False), ('실전', True), ('', False)])
def test_live_confirmation_needs_exact_word(monkeypatch, answer, expected):
    monkeypatch.setenv('PAPER_TRADING', 'false')
    monkeypatch.setattr('builtins.input', lambda *_: answer)
    assert broker_module.confirm_orders() is expected


def test_paper_confirmation_is_yes(monkeypatch):
    monkeypatch.setattr('builtins.input', lambda *_: 'yes')
    assert broker_module.confirm_orders() is True


def test_paper_order_can_be_found_again():
    import time
    from core.paper_broker import PaperBroker
    api, start = PaperBroker(), time.time()
    assert api.find_order('BUY', 'AAPL', 3, 10.0, start) is False
    order = api.order_buy('AAPL', 3, price=10.0)
    assert api.find_order('BUY', 'AAPL', 3, 10.0, start) == order
