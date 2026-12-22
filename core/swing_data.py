"""미국 스윙 모델의 입력 자료. 학습과 실행이 반드시 같은 함수를 쓴다."""

from datetime import date, timedelta
from functools import lru_cache
from typing import Dict, Optional

import pandas as pd
import yfinance as yf

from core.bars import completed_daily
from core.market_hours import market_today

MACROS = {'vix': '^VIX', 'treasury_10y': '^TNX', 'oil': 'CL=F', 'nasdaq': '^IXIC', 'sp500': '^GSPC'}

# 매매 대상이자 재학습 대상
SWING_TICKERS = [
    # Mega Cap Tech (10)
    'NVDA', 'AAPL', 'GOOGL', 'MSFT', 'AMZN', 'META', 'TSLA', 'AVGO', 'AMD', 'NFLX',
    # 반도체 / 하드웨어 (5)
    'QCOM', 'TXN', 'MU', 'AMAT', 'MRVL',
    # 클라우드 / 사이버보안 (5)
    'CRM', 'ORCL', 'CRWD', 'PANW', 'NET',
    # 금융 (5)
    'JPM', 'BAC', 'GS', 'MS', 'AXP',
    # 헬스케어 (5)
    'ABBV', 'LLY', 'UNH', 'JNJ', 'MRK',
    # 소비재 / 리테일 (5)
    'HD', 'COST', 'WMT', 'MCD', 'NKE',
    # 에너지 / 산업재 (3)
    'CVX', 'PG', 'UNP',
    # 고변동성 성장주 (2)
    'PLTR', 'SMCI',
]


def _by_date(data):
    """지수마다 봉 시각의 시간대가 달라 날짜로 맞춘다. 안 그러면 하루 밀린다."""
    data = data.copy()
    data.index = pd.DatetimeIndex([pd.Timestamp(t.date()) for t in data.index])
    return data


def build_frame(prices: pd.DataFrame, macros: Dict[str, pd.Series]) -> pd.DataFrame:
    df = _by_date(prices[['Open', 'Close', 'Volume']])
    for name, series in macros.items():
        df[name] = _by_date(series).reindex(df.index, method='ffill')

    delta = df['Close'].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    df['rsi'] = 100 - 100 / (1 + gain / loss)
    for period in (5, 20, 50):
        df[f'ma_{period}'] = df['Close'].rolling(period).mean()
    df['volume_ratio'] = df['Volume'] / df['Volume'].rolling(20).mean()
    df['next_day_return'] = df['Close'].pct_change().shift(-1) * 100
    return df.dropna(subset=['ma_50'])


@lru_cache(maxsize=32)
def _macro(symbol: str, start: date, end: date) -> pd.Series:
    return yf.Ticker(symbol).history(start=start, end=end)['Close'].dropna()


def load_swing_frame(ticker: str, days: int) -> Optional[pd.DataFrame]:
    """최근 days일(달력일)의 완료된 일봉. 받지 못하면 None."""
    end = market_today('US') + timedelta(days=1)
    start = end - timedelta(days=days)
    try:
        prices = yf.Ticker(ticker).history(start=start, end=end).dropna(subset=['Close'])
        if prices.empty:
            print(f"❌ {ticker} 데이터 없음")
            return None
        macros = {name: _macro(symbol, start, end) for name, symbol in MACROS.items()}
        return build_frame(completed_daily(prices, 'US'), macros)
    except Exception as e:
        print(f"❌ {ticker} 데이터 수집 오류: {e}")
        return None
