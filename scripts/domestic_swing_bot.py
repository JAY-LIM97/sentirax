"""
국내주식 스윙 봇 (기술적 분석 기반)

- 매수: RSI < 임계값 AND 5MA > 20MA (과매도 + 상승추세)
- 매도: RSI > 임계값 OR 5MA < 20MA (과매수 또는 하락추세) → 보유 전량 매도

기본은 모의 계좌, PAPER_TRADING=false일 때만 실주문
⚠️ 매도는 같은 계좌에 있는 개인 보유분까지 전부 판다.
"""

import json
import os
import sys
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import yfinance as yf

from core.broker import create_broker
from core.strategy import PROJECT_ROOT, load_strategy_config
from core.swing_orders import run_swing_orders
from scripts.get_domestic_surging_stocks import KR_UNIVERSE

RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')


class DomesticSwingBot:
    """국내주식 스윙 봇 (RSI + MA 기반)"""

    def __init__(self, api=None):
        print("=" * 70)
        print("Sentirax 국내주식 스윙 봇")
        print("=" * 70)
        self.api = api or create_broker()
        self.paper_trading = self.api.paper_trading

    def get_daily_data(self, yf_ticker: str, days: int = 60) -> pd.DataFrame:
        """일봉 데이터 수집"""
        try:
            stock = yf.Ticker(yf_ticker)
            df = stock.history(period=f'{days}d', interval='1d')
            if df.empty or len(df) < 20:
                return None
            return df
        except Exception as e:
            print(f"  데이터 오류 {yf_ticker}: {e}")
            return None

    def compute_signals(self, df: pd.DataFrame, cfg: dict) -> dict:
        """RSI + MA 기반 매매 신호 계산"""
        rsi_buy = cfg.get('rsi_buy_threshold', 35)
        rsi_sell = cfg.get('rsi_sell_threshold', 70)

        # RSI (14일)
        delta = df['Close'].diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))

        # 이동평균
        ma5 = df['Close'].rolling(5).mean()
        ma20 = df['Close'].rolling(20).mean()

        # 최신 값
        current_price = float(df['Close'].iloc[-1])
        current_rsi = float(rsi.iloc[-1]) if not pd.isna(rsi.iloc[-1]) else 50.0
        uptrend = bool(ma5.iloc[-1] > ma20.iloc[-1]) if not (
            pd.isna(ma5.iloc[-1]) or pd.isna(ma20.iloc[-1])) else False

        # 거래량 비율
        vol_ratio = float(df['Volume'].iloc[-1] / df['Volume'].rolling(20).mean().iloc[-1]) \
            if df['Volume'].rolling(20).mean().iloc[-1] > 0 else 1.0

        # 매수 조건: RSI 과매도 + 상승추세
        buy_signal = (current_rsi < rsi_buy) and uptrend

        # 매도 조건: RSI 과매수 OR 하락추세
        sell_signal = (current_rsi > rsi_sell) or not uptrend

        return {
            'price': current_price,
            'rsi': round(current_rsi, 1),
            'uptrend': uptrend,
            'vol_ratio': round(vol_ratio, 2),
            'buy_signal': buy_signal,
            'sell_signal': sell_signal,
        }

    def run_once(self, execute: bool = False):
        """1회 실행. execute=False면 신호만 계산한다."""
        config = load_strategy_config()
        cfg = config.get('domestic_swing', {})
        alloc = config.get('allocation', {})

        if config.get('risk', {}).get('stop_all_trading', False):
            print("\n  !! EMERGENCY STOP")
            return
        if not cfg.get('enabled', True):
            print("\n  !! 국내 스윙 비활성화됨")
            return

        disabled = cfg.get('disabled_tickers', [])
        forced_buy = cfg.get('forced_buy_tickers', [])
        forced_sell = cfg.get('forced_sell_tickers', [])
        custom = cfg.get('universe_tickers', [])
        universe = [(t, t + '.KS', t) for t in custom] if custom else KR_UNIVERSE
        print(f"\n  유니버스 {len(universe)}개 | {datetime.now():%Y-%m-%d %H:%M}")

        signals = {}
        for ticker, yf_ticker, name in universe:
            if ticker in disabled:
                continue
            df = self.get_daily_data(yf_ticker)
            if df is None:
                continue
            sig = self.compute_signals(df, cfg)
            if sig['buy_signal'] and sig['vol_ratio'] >= cfg.get('min_volume_ratio', 1.5):
                sig['action'] = 'BUY'
            else:
                sig['action'] = 'SELL' if sig['sell_signal'] else 'HOLD'
            sig['name'] = name
            signals[ticker] = sig
            print(f"  [{sig['action']}] {name}({ticker}): {sig['price']:,.0f}원 "
                  f"RSI={sig['rsi']} vol×{sig['vol_ratio']}")

        if execute:
            for ticker in set(forced_buy + forced_sell) - set(signals):
                print(f"  ⚠️  강제 주문 종목 {ticker}: 시세가 없어 건너뜀")
            sells = forced_sell + [t for t, s in signals.items()
                                   if s['action'] == 'SELL' and t not in forced_sell]
            buys = [t for t in forced_buy if t not in forced_sell]
            buys += [t for t, s in signals.items()
                     if s['action'] == 'BUY' and t not in forced_buy + forced_sell]
            sells = [t for t in sells if t not in buys]
            share = alloc.get('swing_pct', 0.30) * alloc.get('swing_per_trade_pct', 0.30)
            run_swing_orders(self.api, 'KR',
                             [(t, signals[t]['price']) for t in sells if t in signals],
                             [(t, signals[t]['price'], share) for t in buys if t in signals],
                             [u[0] for u in universe], cfg.get('max_positions', 10),
                             alloc.get('cash_buffer_pct', 0.15))

        def listing(action):
            return [{'ticker': t, 'name': s['name'], 'price': round(s['price']), 'rsi': s['rsi']}
                    for t, s in signals.items() if s['action'] == action]

        os.makedirs(RESULTS_DIR, exist_ok=True)
        path = os.path.join(RESULTS_DIR, f'domestic_swing_report_{datetime.now():%Y%m%d}.json')
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({'date': f'{datetime.now():%Y-%m-%d}', 'buy_signals': listing('BUY'),
                       'sell_signals': listing('SELL'), 'total_scanned': len(universe)},
                      f, indent=2, ensure_ascii=False)
        print(f"\n  매수신호 {len(listing('BUY'))}개 / 매도신호 {len(listing('SELL'))}개 / 리포트: {path}")
