"""
Sentirax 미국 스윙 봇

1. 저장된 ML 모델 로드 → 2. 최신 데이터 수집 → 3. 종목별 신호 예측
4. 매도 신호 종목은 보유 전량 매도, 매수 신호 종목은 확률 높은 순으로 매수

기본은 모의 계좌, PAPER_TRADING=false일 때만 실주문
⚠️ 매도는 같은 계좌에 있는 개인 보유분까지 전부 판다.
"""

import os
import pickle
import sys
import traceback

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yfinance as yf

from core.broker import confirm_orders, create_broker, is_paper_trading
from core.feature_engineer import FeatureEngineer
from core.market_hours import market_today
from core.strategy import entries_allowed, load_strategy_config, model_age_days
from core.swing_data import SWING_TICKERS, load_swing_frame
from core.swing_orders import run_swing_orders

TOP20_TICKERS = SWING_TICKERS
MAX_MODEL_AGE_DAYS = 45
MAX_DATA_AGE_DAYS = 5      # 연휴를 넘겨도 이보다 오래된 일봉은 쓰지 않는다


class AutoTradingBot:
    """자동매매 봇"""

    def __init__(self, api=None):
        print("=" * 70)
        print("🤖 Sentirax 미국 스윙 봇")
        print("=" * 70)
        self.api = api or create_broker()
        self.paper_trading = self.api.paper_trading
        self.models_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
        self.engineer = FeatureEngineer(label_threshold=1.0)

    def load_model(self, ticker: str) -> dict:
        """
        저장된 모델 로드

        Args:
            ticker: 종목 티커

        Returns:
            모델 데이터
        """
        model_path = os.path.join(self.models_dir, f'{ticker.lower()}_top20_500d.pkl')

        if not os.path.exists(model_path):
            print(f"⚠️  {ticker} 모델 파일 없음")
            return None

        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)

        return model_data

    def predict_signal(self, ticker: str) -> dict:
        """마지막으로 완료된 일봉으로 신호를 계산한다. 믿을 수 없으면 None."""
        model_data = self.load_model(ticker)
        if not model_data:
            return None
        age = model_age_days(model_data)
        if age > MAX_MODEL_AGE_DAYS:
            print(f"  {ticker}: 모델이 {age:.0f}일 전 것이라 쓰지 않음 (재학습 필요)")
            return None
        df = load_swing_frame(ticker, 190)
        if df is None or df.empty:
            return None
        latest_day = df.index[-1].date()
        if (market_today('US') - latest_day).days > MAX_DATA_AGE_DAYS:
            print(f"  {ticker}: 마지막 일봉이 {latest_day}라 쓰지 않음")
            return None
        row = self.engineer.create_features(df)[model_data['feature_names']].iloc[[-1]]
        if not row.notna().all(axis=None):
            print(f"  {ticker}: 최신 피처가 비어 있어 건너뜀")
            return None
        price = self.latest_price(ticker)
        if not price or not price > 0:
            print(f"  {ticker}: 현재가를 받지 못해 건너뜀")
            return None

        sell, buy = model_data['model'].predict_proba(model_data['scaler'].transform(row))[0]
        signal = int(buy >= 0.5)
        print(f"  {ticker}: {'🟢 매수' if signal else '🔴 매도'} 확률 {max(buy, sell) * 100:.1f}% "
              f"(기준일 {latest_day}, 현재가 ${price:,.2f})")
        return {'ticker': ticker, 'date': latest_day, 'price': price, 'signal': signal,
                'signal_text': '매수' if signal else '매도',
                'buy_probability': float(buy), 'sell_probability': float(sell)}

    def latest_price(self, ticker: str):
        try:
            df = yf.Ticker(ticker).history(period='1d', interval='1m')
            return None if df.empty else float(df['Close'].iloc[-1])
        except Exception as e:
            print(f"  {ticker} 시세 오류: {e}")
            return None

    def run_once(self, tickers: list = None, execute: bool = False):
        """1회 실행. execute=False면 예측만 한다."""
        config = load_strategy_config()
        cfg = config.get('swing', {})
        alloc = config.get('allocation', {})

        if config.get('risk', {}).get('stop_all_trading', False):
            print("\n  !! EMERGENCY STOP - stop_all_trading=true")
            return
        if not cfg.get('enabled', True):
            print("\n  !! Swing trading disabled in strategy.json")
            return

        min_prob = cfg.get('min_probability', 0.55)
        disabled, forced_buy, forced_sell = (
            [t.upper() for t in cfg.get(key, [])]
            for key in ('disabled_tickers', 'forced_buy_tickers', 'forced_sell_tickers'))
        tickers = [t for t in (tickers or TOP20_TICKERS) if t not in disabled]
        print(f"\n  종목 {len(tickers)}개 | 최소 확률 {min_prob} | "
              f"강제 매수 {forced_buy} | 강제 매도 {forced_sell} | 제외 {disabled}")

        results = []
        for ticker in tickers:
            try:
                prediction = self.predict_signal(ticker)
                if prediction:
                    results.append(prediction)
            except Exception as e:
                print(f"\n❌ {ticker} 오류: {e}")
                traceback.print_exc()

        if execute:
            swing_pct = alloc.get('swing_pct', 0.30)
            normal = swing_pct * alloc.get('swing_per_trade_pct', 0.30)
            strong = swing_pct * alloc.get('strong_signal_swing_pct', 0.50)
            strong_prob = alloc.get('strong_signal_threshold', 0.70)

            sells = [(t, self.latest_price(t)) for t in forced_sell]
            sells += [(r['ticker'], r['price']) for r in results
                      if r['signal'] == 0 and r['sell_probability'] >= min_prob
                      and r['ticker'] not in forced_sell]
            buys = [(t, self.latest_price(t), normal) for t in forced_buy if t not in forced_sell]
            if not entries_allowed(self.paper_trading, cfg):
                print("\n  검증되지 않은 신호라 실전 매수를 막음 (swing.live_entry_approved)")
                results_to_buy = []
            else:
                results_to_buy = sorted(results, key=lambda r: -r['buy_probability'])
            buys += [(r['ticker'], r['price'],
                      strong if r['buy_probability'] >= strong_prob else normal)
                     for r in results_to_buy
                     if r['signal'] == 1 and r['buy_probability'] >= min_prob
                     and r['ticker'] not in forced_sell + forced_buy]
            run_swing_orders(self.api, 'US',
                             [s for s in sells if s[1]], [b for b in buys if b[1]],
                             set(TOP20_TICKERS) | set(tickers) | set(forced_buy),
                             cfg.get('max_positions', 14), alloc.get('cash_buffer_pct', 0.15))

        print("\n" + "=" * 70)
        print("📊 신호 요약")
        print("=" * 70)
        for value, label, key in ((1, '🟢 매수', 'buy_probability'), (0, '🔴 매도', 'sell_probability')):
            matching = [r for r in results if r['signal'] == value]
            print(f"\n{label} 신호 ({len(matching)}개):")
            for r in matching:
                print(f"  - {r['ticker']:6s}: ${r['price']:8.2f} (확률: {r[key] * 100:.1f}%)")


def main():
    print(f"\nSentirax 미국 스윙 봇 — {'모의 계좌' if is_paper_trading() else '🚨 실전 계좌'}")
    print(f"  종목 {len(TOP20_TICKERS)}개, 미국 정규장에만 주문합니다.")
    if not confirm_orders():
        print("\n취소했습니다.")
        return
    AutoTradingBot().run_once(execute=True)


if __name__ == "__main__":
    main()
