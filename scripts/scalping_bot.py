"""
Sentirax Scalping Bot - 미국 급등주 스캘핑

- 급등주 TOP 20 중 ML 모델이 있는 종목 대상, 1분 간격 점검
- 포지션·주문 처리는 core/scalping_base.py
- 기본은 모의 계좌, PAPER_TRADING=false일 때만 실주문
"""

import os
import pickle
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yfinance as yf

from core.broker import confirm_orders, is_paper_trading
from core.online_learner import OnlineLearner
from core.scalping_base import ScalpingBotBase


class ScalpingBot(ScalpingBotBase):
    """미국 스캘핑 봇"""

    MARKET = 'US'
    DOMESTIC = False
    CURRENCY = 'usd'
    CONFIG_KEY = 'scalping'

    def __init__(self, api=None):
        print("=" * 70)
        print("Sentirax Scalping Bot")
        print("=" * 70)
        super().__init__(api)
        self.online_learner = OnlineLearner(os.path.join(self.models_dir, 'scalping_online.pkl'))
        if not self.online_learner.is_ready():
            print("  [OnlineLearner] 모델 없음 — GBM 단독 모드")

    def latest_price(self, ticker: str):
        df = yf.Ticker(ticker).history(period='1d', interval='1m')
        return None if df.empty else float(df['Close'].iloc[-1])

    def load_scalping_models(self) -> dict:
        """저장된 스캘핑 모델 로드"""
        models = {}

        for f in os.listdir(self.models_dir):
            if f.endswith('_scalping.pkl') and not f.endswith('_kr_scalping.pkl'):
                ticker = f.replace('_scalping.pkl', '').upper()
                model_path = os.path.join(self.models_dir, f)

                with open(model_path, 'rb') as fp:
                    model_data = pickle.load(fp)

                models[ticker] = model_data
                perf = model_data['performance']
                params = model_data['params']
                print(f"  Loaded {ticker}: Acc={perf['accuracy']*100:.1f}%, "
                      f"WinR={perf['win_rate']:.1f}%, "
                      f"TP={params['take_profit']}%, SL={params['stop_loss']}%")

        return models

    def select_targets(self, models: dict, max_n: int) -> dict:
        """
        실시간 거래량 + 가격 모멘텀 기준 상위 N개 종목 선정 (다이나믹 스캐너)
        거래량 비율(today/avg) × 당일 수익률(양수만) 가중 스코어
        거래량만 높고 하락 중인 종목(역선택) 방지
        """
        volume_scores: dict[str, float] = {}
        for ticker in models:
            try:
                stock = yf.Ticker(ticker)
                fi = stock.fast_info
                today_vol = getattr(fi, 'last_volume', None) or 0
                avg_vol = getattr(fi, 'three_month_average_volume', None) or today_vol or 1
                vol_ratio = today_vol / avg_vol if avg_vol > 0 else 0.0

                # 당일 수익률 체크 (하락 종목 필터링)
                prev_close = getattr(fi, 'previous_close', None) or 0
                last_price = getattr(fi, 'last_price', None) or 0
                day_return = ((last_price / prev_close) - 1) * 100 if prev_close > 0 else 0.0

                # 하락 중인 종목은 거래량 높아도 패널티 (역선택 방지)
                if day_return < -1.0:
                    volume_scores[ticker] = 0.0  # 1% 이상 하락 → 제외
                elif day_return < 0:
                    volume_scores[ticker] = vol_ratio * 0.5  # 약한 하락 → 절반
                else:
                    volume_scores[ticker] = vol_ratio * (1 + day_return * 0.1)  # 상승 시 가산
            except Exception:
                volume_scores[ticker] = 0.0

        sorted_tickers = sorted(volume_scores, key=lambda t: volume_scores[t], reverse=True)
        top = sorted_tickers[:max_n]

        print(f"\n  [Volume Scanner] Top {max_n} targets (of {len(models)}):")
        for i, t in enumerate(top):
            print(f"    {i+1}. {t}: score={volume_scores.get(t, 0):.2f}")

        return {t: models[t] for t in top if t in models}

    def run_once(self, models: dict, execute: bool = False):
        """1회 실행. 주문을 켜면 포지션 점검과 진입을 포함한 1사이클을 돈다."""
        if execute:
            self.run_single_cycle(models)
            return

        buy_signals = []
        no_signals = []

        for ticker, model_data in models.items():
            result = self.predict_entry(ticker, model_data)
            if result is None:
                continue

            if result['signal'] == 1:
                buy_signals.append(result)
                emoji = "BUY"
            else:
                no_signals.append(result)
                emoji = "---"

            print(f"  {emoji} {ticker}: ${result['price']:.2f} "
                  f"(prob={result['buy_prob']*100:.1f}%, "
                  f"TP={result['tp']}%/SL={result['sl']}%)")

        print(f"\n  BUY signals: {len(buy_signals)} / NO signals: {len(no_signals)}")


def main():
    print("\n" + "=" * 70)
    print(f"Sentirax Scalping Bot — {'모의 계좌' if is_paper_trading() else '🚨 실전 계좌'}")
    print("=" * 70)
    print("  [1] Single scan (1회 스캔)")
    print("  [2] Continuous mode (연속 실행 - 2시간)")
    mode = input("  Select mode (1/2): ").strip()
    execute = confirm_orders()
    if not execute:
        print("  주문 없이 예측만 실행합니다.")

    bot = ScalpingBot()
    models = bot.load_scalping_models()
    if not models:
        print("  스캘핑 모델이 없습니다. train_scalping_model.py를 먼저 실행하세요.")
        return

    if mode == '2':
        bot.run_continuous(models, duration_minutes=120, interval_seconds=60, execute=execute)
    else:
        bot.run_once(models, execute=execute)


if __name__ == "__main__":
    main()
