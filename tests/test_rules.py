import json
from datetime import date, datetime
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from core import strategy
from core.market_hours import is_holiday, is_open, market_today, past_force_close
from core.price_rules import krw_price, usd_price
from core.sizing import affordable_quantity


@pytest.mark.parametrize('raw,expected', [
    (1999, 1999), (2003, 2000), (5007, 5000), (20049, 20000), (50099, 50000),
    (199950, 199900), (200499, 200000), (500999, 500000), (70000.0, 70000),
])
def test_krw_price_floors_to_tick(raw, expected):
    assert krw_price(raw) == expected


@pytest.mark.parametrize('raw,expected', [
    (123.456, '123.45'), (0.12349, '0.1234'), (1.0, '1.00'), (np.float64(150.1), '150.10'),
    (4.35, '4.35'),
])
def test_usd_price_decimals(raw, expected):
    assert str(usd_price(raw)) == expected


def test_quantity_uses_budget_share():
    assert affordable_quantity({'total': 10_000, 'available': 10_000}, 0.06, 100, 0.15) == 6


def test_quantity_is_zero_when_one_share_exceeds_budget():
    assert affordable_quantity({'total': 1_000, 'available': 1_000}, 0.06, 100, 0.15) == 0


def test_quantity_keeps_cash_buffer():
    # 현금 2,000 중 1,500(총액의 15%)은 쓰지 않는다
    assert affordable_quantity({'total': 10_000, 'available': 2_000}, 0.10, 100, 0.15) == 5


def test_quantity_is_zero_when_balance_unknown():
    assert affordable_quantity(None, 0.06, 100, 0.15) == 0


NY, SEOUL = ZoneInfo('America/New_York'), ZoneInfo('Asia/Seoul')


@pytest.mark.parametrize('now,expected', [
    (datetime(2026, 7, 1, 15, 49, tzinfo=NY), False),   # 서머타임
    (datetime(2026, 7, 1, 15, 50, tzinfo=NY), True),
    (datetime(2026, 1, 7, 15, 49, tzinfo=NY), False),   # 겨울
    (datetime(2026, 1, 7, 15, 50, tzinfo=NY), True),
    (datetime(2026, 12, 24, 12, 50, tzinfo=NY), True),  # 13:00 조기 폐장
])
def test_us_force_close_time(now, expected):
    assert past_force_close('US', now) is expected


def test_kr_force_close_not_triggered_before_open():
    assert not past_force_close('KR', datetime(2026, 7, 1, 8, 30, tzinfo=SEOUL))
    assert past_force_close('KR', datetime(2026, 7, 1, 15, 20, tzinfo=SEOUL))


def test_us_date_after_midnight_in_korea_is_previous_day():
    now = datetime(2026, 7, 4, 1, 0, tzinfo=SEOUL)
    assert market_today('US', now) == date(2026, 7, 3)


@pytest.mark.parametrize('market,now,expected', [
    ('US', datetime(2026, 7, 1, 22, 30, tzinfo=SEOUL), True),
    ('US', datetime(2026, 7, 1, 22, 29, tzinfo=SEOUL), False),
    ('US', datetime(2026, 7, 4, 12, 0, tzinfo=NY), False),    # 토요일
    ('KR', datetime(2026, 7, 1, 9, 0, tzinfo=SEOUL), True),
    ('KR', datetime(2026, 7, 1, 15, 30, tzinfo=SEOUL), False),
    ('KR', datetime(2026, 12, 31, 10, 0, tzinfo=SEOUL), False),  # 연말 휴장
])
def test_is_open(market, now, expected):
    assert is_open(market, now) is expected


def test_2027_holidays_known():
    assert is_holiday('US', date(2027, 1, 1)) and is_holiday('KR', date(2027, 1, 1))
    assert is_holiday('US', date(2027, 3, 26))


def test_strategy_reads_utf8_and_keeps_last_good(tmp_path, monkeypatch):
    path = tmp_path / 'strategy.json'
    path.write_text(json.dumps({'메모': '한글', 'a': 1}, ensure_ascii=False), encoding='utf-8')
    monkeypatch.setattr(strategy, 'CONFIG_PATH', str(path))
    monkeypatch.setattr(strategy, '_last_good', None)
    assert strategy.load_strategy_config()['메모'] == '한글'
    path.write_text('{ 편집 중', encoding='utf-8')
    assert strategy.load_strategy_config()['a'] == 1


def test_broken_strategy_without_history_raises(tmp_path, monkeypatch):
    path = tmp_path / 'strategy.json'
    path.write_text('{', encoding='utf-8')
    monkeypatch.setattr(strategy, 'CONFIG_PATH', str(path))
    monkeypatch.setattr(strategy, '_last_good', None)
    with pytest.raises(ValueError):
        strategy.load_strategy_config()
