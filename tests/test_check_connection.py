import pytest

from core.toss_trading_api import TossTradingAPI
from scripts import check_toss_connection
from tests.test_toss_api import HOLDINGS, FakeToss, Reply, ok


@pytest.fixture
def server(monkeypatch):
    s = FakeToss()
    s.on('GET /api/v1/holdings', HOLDINGS)
    s.on('GET /api/v1/buying-power', ok({'cashBuyingPower': '10'}))
    monkeypatch.setattr(check_toss_connection, 'load_credentials', lambda: ('my-client', 'my-secret'))
    monkeypatch.setattr(check_toss_connection, 'TossTradingAPI',
                        lambda i, s_, **k: TossTradingAPI(i, s_, session=s, **k))
    return s


def test_only_reads_and_masks(server, capsys):
    assert check_toss_connection.main() == 0
    routes = {c['route'] for c in server.calls}
    assert routes == {'POST /oauth2/token', 'GET /api/v1/accounts', 'GET /api/v1/holdings'}
    out = capsys.readouterr().out
    assert 'AAPL' in out and '*901' in out
    for secret in ('12345678901', 'my-secret', 'my-client', 'token-1'):
        assert secret not in out


def test_multiple_accounts_are_listed_masked(server, capsys):
    server.on('GET /api/v1/accounts', ok([
        {'accountNo': '11111111111', 'accountSeq': 1, 'accountType': 'BROKERAGE'},
        {'accountNo': '22222222222', 'accountSeq': 2, 'accountType': 'BROKERAGE'}]))
    assert check_toss_connection.main() == 1
    out = capsys.readouterr().out
    assert 'TOSS_ACCOUNT_SEQ' in out and '22222222222' not in out


def test_blocked_ip(server, capsys):
    server.on('POST /oauth2/token', Reply(403, {'error': 'access_denied'}))
    assert check_toss_connection.main() == 1
    assert '허용 IP' in capsys.readouterr().out
