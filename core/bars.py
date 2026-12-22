"""시세 봉 정리: 아직 끝나지 않은 봉과 늦은 자료를 신호 계산에서 뺀다."""

from datetime import datetime, timedelta, timezone
from typing import Optional

import pandas as pd

from core.market_hours import close_time, market_now


def completed_daily(df: pd.DataFrame, market: str, now: Optional[datetime] = None) -> pd.DataFrame:
    """장중에는 오늘 봉을 뺀다. 거래량과 종가가 아직 하루치가 아니다."""
    local = market_now(market, now)
    if len(df) and df.index[-1].date() == local.date() and local < close_time(market, local):
        return df.iloc[:-1]
    return df


def completed_minutes(df: pd.DataFrame, now: Optional[datetime] = None) -> pd.DataFrame:
    """진행 중인 1분봉을 뺀다."""
    now = now or datetime.now(timezone.utc)
    if len(df) and df.index[-1] + timedelta(minutes=1) > now:
        return df.iloc[:-1]
    return df


def age_minutes(df: pd.DataFrame, now: Optional[datetime] = None) -> float:
    """마지막 1분봉이 끝난 뒤 지난 시간(분)"""
    now = now or datetime.now(timezone.utc)
    return (now - (df.index[-1] + timedelta(minutes=1))).total_seconds() / 60
