"""
Scalping Model - 1분봉 기반 스캘핑 ML 모델

- 급등주 TOP 20 대상 1분봉 데이터 수집 (최근 5일)
- High/Low 기반 TP/SL 레이블링 (현실적 스캘핑 범위)
- ML 모델로 진입 타이밍 예측
- 백테스팅으로 검증

yfinance 최소 단위가 1분이므로 1분봉 사용 (10초 데이터 미지원)
"""

import sys
import os


sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import pickle
import yfinance as yf

from core.scalping_training import model_record, summary, train, train_online
from core.slack_notifier import notify_retrain_complete
from core.online_learner import OnlineLearner

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models')
COST_PCT = 0.2    # 왕복 수수료(%). 슬리피지는 들어 있지 않다.


def collect_intraday_data(ticker: str, period: str = '5d') -> pd.DataFrame:
    """1분봉 인트라데이 데이터 수집"""

    try:
        stock = yf.Ticker(ticker)
        df = stock.history(period=period, interval='1m')

        if df.empty or len(df) < 100:
            return None

        return df
    except Exception as e:
        print(f"  Error collecting {ticker}: {e}")
        return None


def train_scalping_model(ticker: str, df_raw: pd.DataFrame) -> dict:
    """단일 종목 학습. 기준을 넘으면 저장한다."""
    print(f"\n  [{ticker}] 학습")
    result = train(df_raw, COST_PCT)
    if result is None:
        return None
    if result['saved']:
        with open(os.path.join(MODELS_DIR, f'{ticker.lower()}_scalping.pkl'), 'wb') as f:
            pickle.dump(model_record(result, model_type='scalping'), f)
    return {'ticker': ticker, **summary(result)}


def train_universal_scalping_model(tickers: list, models_dir: str) -> bool:
    """전체 종목을 합쳐 온라인 학습 모델(scalping_online.pkl)을 초기화한다."""
    frames = [df for df in map(collect_intraday_data, tickers) if df is not None and len(df) >= 200]
    return train_online(OnlineLearner(os.path.join(models_dir, 'scalping_online.pkl')), frames)


def main():
    print("=" * 70)
    print("Scalping Model Training - Surging Stocks TOP 20")
    print("=" * 70)
    print("  TP=adaptive, SL=adaptive, MaxHold=30min, Interval=1min")
    print()

    # 급등주 목록 로드 (오프닝 서지 우선, 없으면 기존 파일)
    results_dir = os.path.join(os.path.dirname(__file__), '..', 'results')
    opening_file = os.path.join(results_dir, 'opening_surge_today.csv')
    surging_file = os.path.join(results_dir, 'surging_stocks_today.csv')

    if os.path.exists(opening_file):
        df_surging = pd.read_csv(opening_file)
        tickers = df_surging['ticker'].tolist()
        print(f"  Loaded {len(tickers)} stocks from opening surge scan")
    elif os.path.exists(surging_file):
        df_surging = pd.read_csv(surging_file)
        tickers = df_surging['ticker'].tolist()
        print(f"  Loaded {len(tickers)} surging stocks from file")
    else:
        print("  No surging stocks file found. Running scan...")
        from get_surging_stocks import scan_surging_stocks
        df_surging = scan_surging_stocks(top_n=20)
        tickers = df_surging['ticker'].tolist()

    print(f"  Tickers: {tickers}")
    print()

    # 각 종목별 학습
    all_results = []

    for ticker in tickers:
        print(f"\n  Collecting 1min data for {ticker}...")
        df_raw = collect_intraday_data(ticker, period='5d')

        if df_raw is None or len(df_raw) < 200:
            print(f"  Skipping {ticker}: insufficient data")
            continue

        print(f"  Data: {len(df_raw)} 1-min candles")

        result = train_scalping_model(ticker, df_raw)
        if result:
            all_results.append(result)

    # 최종 요약
    print("\n\n" + "=" * 70)
    print("SCALPING MODEL SUMMARY")
    print("=" * 70)

    if all_results:
        print(f"\n{'Ticker':<8} {'Acc':>7} {'F1':>6} {'Trades':>7} {'WinR':>7} {'AvgRet':>8} {'TotRet':>8} {'Saved'}")
        print("-" * 65)

        for r in all_results:
            saved_mark = "YES" if r['saved'] else "NO"
            print(f"{r['ticker']:<8} {r['accuracy']*100:>6.1f}% {r['f1']:>5.3f} "
                  f"{r['num_trades']:>7} {r['win_rate']:>6.1f}% "
                  f"{r['avg_return']:>+7.2f}% {r['total_return']:>+7.2f}% {saved_mark:>5}")

        saved_models = [r for r in all_results if r['saved']]
        print(f"\n  Total: {len(all_results)} trained, {len(saved_models)} saved")

        if saved_models:
            avg_win = np.mean([r['win_rate'] for r in saved_models])
            avg_ret = np.mean([r['avg_return'] for r in saved_models])
            print(f"  Saved models avg win rate: {avg_win:.1f}%")
            print(f"  Saved models avg return/trade: {avg_ret:+.2f}%")

        # 결과 저장
        df_results = pd.DataFrame(all_results)
        save_path = os.path.join(results_dir, 'scalping_model_results.csv')
        df_results.to_csv(save_path, index=False)
        print(f"\n  Results saved: {save_path}")

    print("\n" + "=" * 70)
    print("Training Complete!")
    print("=" * 70)

    # 유니버설 SGD 온라인 모델 초기 학습
    models_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
    train_universal_scalping_model(tickers, models_dir)

    # 재학습 완료 Slack 알림
    if all_results:
        notify_retrain_complete(all_results, market="US")


if __name__ == "__main__":
    main()
