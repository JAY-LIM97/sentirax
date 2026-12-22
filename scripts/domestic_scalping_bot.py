"""
국내주식 스캘핑 봇

- KOSPI/KOSDAQ 급등주 ML 모델 대상, 1분 간격 점검
- 포지션·주문 처리는 core/scalping_base.py
- 기본은 모의 계좌, PAPER_TRADING=false일 때만 실주문
"""

import os
import pickle
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yfinance as yf

from core.online_learner import OnlineLearner
from core.scalping_base import ScalpingBotBase


class DomesticScalpingBot(ScalpingBotBase):
    """국내주식 스캘핑 봇"""

    MARKET = 'KR'
    DOMESTIC = True
    CURRENCY = 'krw'
    CONFIG_KEY = 'domestic_scalping'

    def __init__(self, api=None):
        print("=" * 70)
        print("Sentirax 국내주식 스캘핑 봇")
        print("=" * 70)
        super().__init__(api)
        self.online_learner = OnlineLearner(os.path.join(self.models_dir, 'kr_scalping_online.pkl'))
        if not self.online_learner.is_ready():
            print("  [OnlineLearner] 모델 없음 — GBM 단독 모드")

    def latest_price(self, ticker: str):
        pos = self.positions.get(ticker, {})
        yf_ticker = pos.get('yf_ticker') or f'{ticker}.KS'
        df = yf.Ticker(yf_ticker).history(period='1d', interval='1m')
        return None if df.empty else float(df['Close'].iloc[-1])

    def load_kr_models(self) -> dict:
        """국내 스캘핑 모델 로드 (*_kr_scalping.pkl)"""
        models = {}

        for f in os.listdir(self.models_dir):
            if not f.endswith('_kr_scalping.pkl'):
                continue

            model_path = os.path.join(self.models_dir, f)
            with open(model_path, 'rb') as fp:
                model_data = pickle.load(fp)

            api_ticker = model_data.get('api_ticker', f.replace('_kr_scalping.pkl', ''))
            models[api_ticker] = model_data
            perf = model_data['performance']
            params = model_data['params']
            name = model_data.get('name', api_ticker)
            print(f"  [{api_ticker}] {name}: Acc={perf['accuracy']*100:.1f}%, "
                  f"WinR={perf['win_rate']:.1f}%, "
                  f"TP={params['take_profit']}%, SL={params['stop_loss']}%")

        return models

    def select_targets(self, models: dict, max_n: int) -> dict:
        """
        실시간 거래량 + 가격 모멘텀 기준 상위 N개 국내 종목 선정
        거래량만 높고 하락 중인 종목(역선택) 방지
        """
        volume_scores: dict[str, float] = {}
        for api_ticker, model_data in models.items():
            yf_ticker = model_data.get('yf_ticker', api_ticker + '.KS')
            try:
                fi = yf.Ticker(yf_ticker).fast_info
                today_vol = getattr(fi, 'last_volume', None) or 0
                avg_vol = getattr(fi, 'three_month_average_volume', None) or today_vol or 1
                vol_ratio = today_vol / avg_vol if avg_vol > 0 else 0.0

                # 당일 수익률 체크 (하락 종목 필터링)
                prev_close = getattr(fi, 'previous_close', None) or 0
                last_price = getattr(fi, 'last_price', None) or 0
                day_return = ((last_price / prev_close) - 1) * 100 if prev_close > 0 else 0.0

                if day_return < -1.0:
                    volume_scores[api_ticker] = 0.0
                elif day_return < 0:
                    volume_scores[api_ticker] = vol_ratio * 0.5
                else:
                    volume_scores[api_ticker] = vol_ratio * (1 + day_return * 0.1)
            except Exception:
                volume_scores[api_ticker] = 0.0

        sorted_tickers = sorted(volume_scores, key=lambda t: volume_scores[t], reverse=True)
        top = sorted_tickers[:max_n]

        print(f"\n  [볼륨 스캐너] 상위 {max_n}개 타겟 (전체 {len(models)}개 중):")
        for i, t in enumerate(top):
            name = models[t].get('name', t) if t in models else t
            print(f"    {i+1}. {t}({name}): score={volume_scores.get(t, 0):.2f}")

        return {t: models[t] for t in top if t in models}
