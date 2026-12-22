"""
국내주식 스캘핑 봇

- KOSPI/KOSDAQ 급등주 ML 모델 대상, 1분 간격 점검
- 포지션·주문 처리는 core/scalping_base.py
- 기본은 모의 계좌, PAPER_TRADING=false일 때만 실주문
"""

import os
import pickle
import sys
import time
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import yfinance as yf

from core.online_learner import OnlineLearner
from core.scalping_base import ScalpingBotBase
from core.scalping_signals import compute_rule_signals, create_scalping_features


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

    def get_latest_1min_kr(self, yf_ticker: str, max_retries: int = 3) -> pd.DataFrame:
        """1분봉 데이터 수집 (KS/KQ 종목)"""
        for attempt in range(max_retries):
            try:
                stock = yf.Ticker(yf_ticker)
                df = stock.history(period='1d', interval='1m')
                if df.empty:
                    df = stock.history(period='2d', interval='1m')
                return df
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(2)
                else:
                    print(f"  데이터 오류 {yf_ticker} ({max_retries}회 재시도): {e}")
                    return None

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

    def predict_entry(self, api_ticker: str, model_data: dict) -> dict:
        """
        매수 진입 신호 예측 (OnlineLearner + GBM + Rule 앙상블)

        진입 조건 (OR):
          A) ML 신호(1) AND ML확률 >= min_prob  [기본]
          B) ML확률 >= min_prob-0.10 AND 룰점수 >= 2 AND 거짓돌파 아님  [룰 보조]
          C) 룰점수 == 3 AND ML확률 >= 0.40  [3전략 모두 일치]
        """
        yf_ticker = model_data.get('yf_ticker', api_ticker + '.KS')
        df = self.get_latest_1min_kr(yf_ticker)
        if df is None or len(df) < 60:
            return None

        features = create_scalping_features(df)
        current_price = float(df['Close'].iloc[-1])

        # ── OnlineLearner (Universal SGD) ─────────────────────────────────────
        ol_prob: float | None = None
        ol_signal: int | None = None
        entry_features_raw: np.ndarray | None = None

        ol = self.online_learner
        if ol.is_ready():
            ol_cols = [f for f in ol.feature_names if f in features.columns]
            X_ol = features[ol_cols].dropna()
            if len(X_ol) > 0:
                X_raw = X_ol.iloc[-1:].values
                ol_signal, ol_prob = ol.predict(X_raw)
                entry_features_raw = X_raw

        # ── Per-ticker GBM ────────────────────────────────────────────────────
        gbm_prob: float | None = None
        gbm_signal: int | None = None
        params = model_data['params']
        tp = params['take_profit']
        sl = params['stop_loss']

        available = [f for f in model_data['feature_names'] if f in features.columns]
        X_gbm = features[available]
        X_clean = X_gbm[X_gbm.notna().all(axis=1)]
        if len(X_clean) > 0:
            X_scaled = model_data['scaler'].transform(X_clean.iloc[-1:])
            gbm_pred = model_data['model'].predict(X_scaled)[0]
            gbm_proba = model_data['model'].predict_proba(X_scaled)[0]
            gbm_signal = int(gbm_pred)
            gbm_prob = float(gbm_proba[1]) if len(gbm_proba) > 1 else 0.0

        # ── 신호 결합 (Variance-Inverted Dynamic Blending) ───────────────────
        w_ol, w_gbm = ol.get_dynamic_weights() if ol.is_ready() else (0.0, 1.0)

        if ol_prob is not None and gbm_prob is not None:
            buy_prob = ol_prob * w_ol + gbm_prob * w_gbm
            signal = ol_signal if w_ol >= 0.5 else gbm_signal
        elif ol_prob is not None:
            buy_prob = ol_prob
            signal = ol_signal
        elif gbm_prob is not None:
            buy_prob = gbm_prob
            signal = gbm_signal
        else:
            return None

        # ── Rule-based 신호 (3전략) ───────────────────────────────────────────
        rule  = compute_rule_signals(df)
        score = rule['signal_score']

        if score >= 2:
            tp = rule['dynamic_tp']
            sl = rule['dynamic_sl']

        buy_prob_adj = min(buy_prob * (1 + 0.10 * score), 0.99)

        return {
            'ticker':             api_ticker,
            'yf_ticker':          yf_ticker,
            'name':               model_data.get('name', api_ticker),
            'signal':             int(signal),
            'buy_prob':           buy_prob,
            'buy_prob_adj':       buy_prob_adj,
            'ol_prob':            ol_prob,
            'gbm_prob':           gbm_prob,
            'w_ol':               w_ol,
            'price':              current_price,
            'tp':                 tp,
            'sl':                 sl,
            's1':                 rule['s1'],
            's2':                 rule['s2'],
            's3':                 rule['s3'],
            's3_src':             rule.get('s3_src'),
            'signal_score':       score,
            'breakdown_risk':     rule['breakdown_risk'],
            'entry_features_raw': entry_features_raw,
            'time':               datetime.now()
        }
