"""미국/국내 정규장 시간과 휴장일 (각 시장의 현지 시각 기준)"""

from datetime import date, datetime, time, timedelta
from typing import Optional
from zoneinfo import ZoneInfo

_ZONES = {'US': ZoneInfo('America/New_York'), 'KR': ZoneInfo('Asia/Seoul')}
_OPEN = {'US': time(9, 30), 'KR': time(9, 0)}
_CLOSE = {'US': time(16, 0), 'KR': time(15, 30)}
_FORCE_CLOSE_BEFORE = timedelta(minutes=10)

# 미국 13:00 조기 폐장일
_US_EARLY_CLOSE = {
    date(2025, 7, 3), date(2025, 11, 28), date(2025, 12, 24),
    date(2026, 11, 27), date(2026, 12, 24),
    date(2027, 11, 26),
}

# 평일 휴장일. 매년 말 다음 해를 추가해야 한다. 임시공휴일은 거래소 공지를 확인할 것.
_HOLIDAYS = {
    'US': {
        date(2025, 1, 1), date(2025, 1, 20), date(2025, 2, 17), date(2025, 4, 18),
        date(2025, 5, 26), date(2025, 6, 19), date(2025, 7, 4), date(2025, 9, 1),
        date(2025, 11, 27), date(2025, 12, 25),
        date(2026, 1, 1), date(2026, 1, 19), date(2026, 2, 16), date(2026, 4, 3),
        date(2026, 5, 25), date(2026, 6, 19), date(2026, 7, 3), date(2026, 9, 7),
        date(2026, 11, 26), date(2026, 12, 25),
        date(2027, 1, 1), date(2027, 1, 18), date(2027, 2, 15), date(2027, 3, 26),
        date(2027, 5, 31), date(2027, 6, 18), date(2027, 7, 5), date(2027, 9, 6),
        date(2027, 11, 25), date(2027, 12, 24),
    },
    'KR': {
        date(2025, 1, 1), date(2025, 1, 28), date(2025, 1, 29), date(2025, 1, 30),
        date(2025, 3, 3), date(2025, 5, 1), date(2025, 5, 5), date(2025, 5, 6),
        date(2025, 6, 6), date(2025, 8, 15), date(2025, 10, 3), date(2025, 10, 6),
        date(2025, 10, 7), date(2025, 10, 8), date(2025, 10, 9), date(2025, 12, 25),
        date(2025, 12, 31),
        date(2026, 1, 1), date(2026, 2, 16), date(2026, 2, 17), date(2026, 2, 18),
        date(2026, 3, 2), date(2026, 5, 1), date(2026, 5, 5), date(2026, 5, 25),
        date(2026, 6, 3), date(2026, 8, 17), date(2026, 9, 24), date(2026, 9, 25),
        date(2026, 10, 5), date(2026, 10, 9), date(2026, 12, 25), date(2026, 12, 31),
        date(2027, 1, 1), date(2027, 2, 8), date(2027, 2, 9), date(2027, 3, 1),
        date(2027, 5, 5), date(2027, 5, 13), date(2027, 8, 16), date(2027, 9, 14),
        date(2027, 9, 15), date(2027, 9, 16), date(2027, 10, 4), date(2027, 10, 11),
        date(2027, 12, 27), date(2027, 12, 31),
    },
}


def market_now(market: str, now: Optional[datetime] = None) -> datetime:
    zone = _ZONES[market]
    return now.astimezone(zone) if now else datetime.now(zone)


def market_today(market: str, now: Optional[datetime] = None) -> date:
    """시장 현지 날짜. 한국에서 자정을 넘겨도 미국 장은 전날이다."""
    return market_now(market, now).date()


def is_holiday(market: str, day: date) -> bool:
    return day.weekday() >= 5 or day in _HOLIDAYS[market]


def _at(local: datetime, clock: time) -> datetime:
    return datetime.combine(local.date(), clock, tzinfo=local.tzinfo)


def open_time(market: str, now: Optional[datetime] = None) -> datetime:
    return _at(market_now(market, now), _OPEN[market])


def close_time(market: str, now: Optional[datetime] = None) -> datetime:
    local = market_now(market, now)
    early = market == 'US' and local.date() in _US_EARLY_CLOSE
    return _at(local, time(13, 0) if early else _CLOSE[market])


def is_open(market: str, now: Optional[datetime] = None) -> bool:
    local = market_now(market, now)
    return (not is_holiday(market, local.date())
            and open_time(market, local) <= local < close_time(market, local))


def past_force_close(market: str, now: Optional[datetime] = None) -> bool:
    """장 마감 10분 전을 지났는가"""
    local = market_now(market, now)
    return local >= close_time(market, local) - _FORCE_CLOSE_BEFORE
