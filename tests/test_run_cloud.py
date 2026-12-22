import re
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def cloud(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'cloud'))
    import run_cloud
    monkeypatch.setattr(run_cloud, 'save_daily_report', lambda *a: None)
    return run_cloud


def run(cloud, monkeypatch, *args):
    monkeypatch.setattr(sys, 'argv', ['run_cloud.py', *args])
    ran = []
    for name in ('run_swing_trading', 'run_kr_swing_trading', 'run_swing_retrain'):
        monkeypatch.setattr(cloud, name, lambda n=name: ran.append(n) or True)
    cloud.main()
    return ran


def test_trading_is_skipped_on_market_holiday(cloud, monkeypatch):
    monkeypatch.setattr(cloud, 'is_holiday', lambda m, d: m == 'US')
    assert run(cloud, monkeypatch, '--swing') == []
    assert run(cloud, monkeypatch, '--kr-swing') == ['run_kr_swing_trading']


def test_retrain_runs_on_holiday(cloud, monkeypatch):
    monkeypatch.setattr(cloud, 'is_holiday', lambda m, d: True)
    assert run(cloud, monkeypatch, '--retrain') == ['run_swing_retrain']


@pytest.mark.parametrize('market,now,minutes', [
    ('US', datetime(2026, 7, 1, 9, 0, tzinfo=ZoneInfo('America/New_York')), 60),
    ('US', datetime(2026, 1, 7, 9, 0, tzinfo=ZoneInfo('America/New_York')), 60),
    ('KR', datetime(2026, 7, 1, 8, 35, tzinfo=ZoneInfo('Asia/Seoul')), 55),
    ('KR', datetime(2026, 7, 1, 10, 0, tzinfo=ZoneInfo('Asia/Seoul')), 0),
])
def test_wait_until_30_minutes_after_open(cloud, market, now, minutes):
    assert cloud.seconds_until_opening_scan(market, now) == minutes * 60


def test_env_is_never_written(cloud, monkeypatch):
    assert not hasattr(cloud, 'load_env_from_github')
    assert not hasattr(cloud, 'get_trading_config')


def test_no_kis_code_left():
    pattern = re.compile(r'KISTradingAPI|kis_trading_api|HT_API|koreainvestment', re.I)
    files = [p for d in ('core', 'scripts', 'cloud', 'config') for p in (ROOT / d).rglob('*')
             if p.suffix in ('.py', '.sh', '.json', '.md', '.example')]
    files += [*ROOT.glob('*.md'), *ROOT.glob('*.txt'), *ROOT.glob('*.bat')]
    assert [str(p) for p in files if pattern.search(p.read_text(encoding='utf-8'))] == []


def test_no_hardcoded_account_numbers():
    pattern = re.compile(r'account_no\s*=\s*["\']\d|계좌번호:\s*\d')
    files = [p for d in ('core', 'scripts', 'cloud') for p in (ROOT / d).rglob('*.py')]
    files += [*ROOT.glob('*.md'), *ROOT.glob('*.txt')]
    assert [str(p) for p in files if pattern.search(p.read_text(encoding='utf-8'))] == []
