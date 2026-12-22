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
from datetime import datetime, timedelta

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import yfinance as yf

from core.broker import confirm_orders, create_broker, is_paper_trading
from core.feature_engineer import FeatureEngineer
from core.strategy import load_strategy_config
from core.swing_orders import run_swing_orders

# 해외 스윙 40개 유니버스 (500일 백테스팅 대상)
TOP20_TICKERS = [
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

    def collect_latest_data(self, ticker: str, days: int = 90) -> pd.DataFrame:
        """
        최신 시장 데이터 수집

        Args:
            ticker: 종목 티커
            days: 수집 기간 (일)

        Returns:
            DataFrame
        """
        print(f"\n📊 {ticker} 최신 데이터 수집 중...")

        try:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=days + 100)

            # 주가 데이터
            stock = yf.Ticker(ticker)
            df_stock = stock.history(start=start_date, end=end_date)

            if df_stock.empty:
                print(f"❌ {ticker} 데이터 없음")
                return None

            df = pd.DataFrame({
                'Close': df_stock['Close'],
                'Volume': df_stock['Volume']
            })

            # 거시경제 지표
            vix = yf.Ticker("^VIX")
            df_vix = vix.history(start=start_date, end=end_date)
            df['vix'] = df_vix['Close'].reindex(df.index, method='ffill')

            treasury = yf.Ticker("^TNX")
            df_treasury = treasury.history(start=start_date, end=end_date)
            df['treasury_10y'] = df_treasury['Close'].reindex(df.index, method='ffill')

            oil = yf.Ticker("CL=F")
            df_oil = oil.history(start=start_date, end=end_date)
            df['oil'] = df_oil['Close'].reindex(df.index, method='ffill')

            nasdaq = yf.Ticker("^IXIC")
            df_nasdaq = nasdaq.history(start=start_date, end=end_date)
            df['nasdaq'] = df_nasdaq['Close'].reindex(df.index, method='ffill')

            sp500 = yf.Ticker("^GSPC")
            df_sp500 = sp500.history(start=start_date, end=end_date)
            df['sp500'] = df_sp500['Close'].reindex(df.index, method='ffill')

            # 기술 지표
            delta = df['Close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            df['rsi'] = 100 - (100 / (1 + rs))

            df['ma_5'] = df['Close'].rolling(window=5).mean()
            df['ma_20'] = df['Close'].rolling(window=20).mean()
            df['ma_50'] = df['Close'].rolling(window=50).mean()

            df['volume_ratio'] = df['Volume'] / df['Volume'].rolling(window=20).mean()
            df['volume_ma_5'] = df['Volume'].rolling(window=5).mean()
            df['volume_ma_20'] = df['Volume'].rolling(window=20).mean()
            df['volume_trend'] = (df['volume_ma_5'] / df['volume_ma_20']).fillna(1)

            df['next_day_return'] = df['Close'].pct_change().shift(-1) * 100

            # 변화율 초기화
            df['vix_change'] = None
            df['treasury_10y_change'] = None
            df['oil_change'] = None
            df['nasdaq_change'] = None
            df['sp500_change'] = None

            # 결측치 처리
            df = df.dropna(subset=['ma_50'])

            print(f"✅ 데이터 수집 완료: {len(df)}개 행")

            return df

        except Exception as e:
            print(f"❌ 데이터 수집 오류: {e}")
            return None

    def predict_signal(self, ticker: str) -> dict:
        """
        특정 종목의 매매 신호 예측

        Args:
            ticker: 종목 티커

        Returns:
            예측 결과 딕셔너리
        """
        print(f"\n{'='*70}")
        print(f"🔮 {ticker} 매매 신호 예측")
        print(f"{'='*70}")

        # 1. 모델 로드
        model_data = self.load_model(ticker)
        if not model_data:
            return None

        model = model_data['model']
        scaler = model_data['scaler']
        feature_names = model_data['feature_names']

        print(f"✅ 모델 로드 완료")
        print(f"  - 학습 날짜: {model_data['train_date']}")
        print(f"  - Test 정확도: {model_data['performance']['test_accuracy']*100:.2f}%")

        # 2. 최신 데이터 수집
        df = self.collect_latest_data(ticker)
        if df is None:
            return None

        # 3. Feature Engineering
        print(f"\n🔧 Feature Engineering...")
        df_features = self.engineer.create_features(df)

        # 최신 날짜 데이터만 사용
        X = df_features[feature_names]
        valid_idx = X.notna().all(axis=1)
        X_clean = X[valid_idx]
        df_clean = df_features[valid_idx]

        if len(X_clean) == 0:
            print(f"❌ 유효한 데이터 없음")
            return None

        # 가장 최신 데이터
        latest_date = df_clean.index[-1]
        X_latest = X_clean.iloc[-1:].copy()
        current_price = df_clean['Close'].iloc[-1]

        print(f"✅ Feature 생성 완료")
        print(f"  - 최신 날짜: {latest_date}")
        print(f"  - 현재가: ${current_price:.2f}")

        # 4. 예측
        print(f"\n🎯 예측 수행...")
        X_scaled = scaler.transform(X_latest)
        prediction = model.predict(X_scaled)[0]
        probability = model.predict_proba(X_scaled)[0]

        signal_text = "매수 (BUY)" if prediction == 1 else "매도 (SELL)"
        signal_emoji = "🟢" if prediction == 1 else "🔴"

        print(f"\n{signal_emoji} 신호: {signal_text}")
        print(f"  - 매도 확률: {probability[0]*100:.1f}%")
        print(f"  - 매수 확률: {probability[1]*100:.1f}%")

        return {
            'ticker': ticker,
            'date': latest_date,
            'price': current_price,
            'signal': int(prediction),
            'signal_text': signal_text,
            'buy_probability': probability[1],
            'sell_probability': probability[0]
        }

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
            buys += [(r['ticker'], r['price'],
                      strong if r['buy_probability'] >= strong_prob else normal)
                     for r in sorted(results, key=lambda r: -r['buy_probability'])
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
