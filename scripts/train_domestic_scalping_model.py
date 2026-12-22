"""
국내주식 스캘핑 모델 학습

- 국내 급등주 TOP 20 대상 1분봉 데이터 학습
- 해외 scalping_model과 동일한 feature engineering
- 저장: models/{api_ticker}_kr_scalping.pkl
"""

import sys
import os


sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import pickle
import yfinance as yf

# 공유 Feature Engineering (core/scalping_signals.py)
from core.scalping_training import model_record, summary, train, train_online
from core.slack_notifier import notify_retrain_complete
from core.online_learner import OnlineLearner


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COST_PCT = 0.23   # 왕복 수수료와 매도세(%). 슬리피지는 들어 있지 않다.


def collect_kr_intraday(yf_ticker: str, period: str = '5d') -> pd.DataFrame:
    """1분봉 데이터 수집 (KS/KQ 종목)"""
    try:
        stock = yf.Ticker(yf_ticker)
        df = stock.history(period=period, interval='1m')
        if df.empty or len(df) < 100:
            return None
        return df
    except Exception as e:
        print(f"  데이터 수집 오류 {yf_ticker}: {e}")
        return None


def train_kr_scalping_model(api_ticker: str, yf_ticker: str, name: str,
                            df_raw: pd.DataFrame) -> dict:
    """단일 종목 학습. 기준을 넘으면 저장한다."""
    print(f"\n  [{api_ticker}] {name} 학습")
    result = train(df_raw, COST_PCT)
    if result is None:
        return None
    if result['saved']:
        record = model_record(result, model_type='kr_scalping', api_ticker=api_ticker,
                              yf_ticker=yf_ticker, name=name)
        with open(os.path.join(PROJECT_ROOT, 'models', f'{api_ticker}_kr_scalping.pkl'), 'wb') as f:
            pickle.dump(record, f)
    return {'api_ticker': api_ticker, 'name': name, **summary(result)}


def train_universal_kr_scalping_model(ticker_list: list, models_dir: str) -> bool:
    """전체 종목을 합쳐 온라인 학습 모델(kr_scalping_online.pkl)을 초기화한다."""
    frames = [collect_kr_intraday(item['yf_ticker']) for item in ticker_list]
    frames = [df for df in frames if df is not None and len(df) >= 200]
    return train_online(OnlineLearner(os.path.join(models_dir, 'kr_scalping_online.pkl')), frames)


def main():
    print("=" * 70)
    print("국내주식 스캘핑 모델 학습 - 급등주 TOP 20")
    print("=" * 70)

    results_dir = os.path.join(PROJECT_ROOT, 'results')
    surge_file = os.path.join(results_dir, 'domestic_surge_today.csv')

    if os.path.exists(surge_file):
        df_surge = pd.read_csv(surge_file)
        stocks = list(zip(df_surge['api_ticker'].astype(str).str.zfill(6),
                          df_surge['yf_ticker'],
                          df_surge['name']))
        print(f"  급등주 {len(stocks)}개 로드 완료")
    else:
        print("  domestic_surge_today.csv 없음. 스캔 실행...")
        from get_domestic_surging_stocks import scan_domestic_surging_stocks
        df_surge = scan_domestic_surging_stocks(top_n=20, opening_surge=False)
        if df_surge.empty:
            print("  급등주 없음. 종료.")
            return
        stocks = list(zip(df_surge['api_ticker'].astype(str).str.zfill(6),
                          df_surge['yf_ticker'],
                          df_surge['name']))

    all_results = []

    for api_ticker, yf_ticker, name in stocks:
        print(f"\n  {name}({yf_ticker}) 1분봉 데이터 수집 중...")
        df_raw = collect_kr_intraday(yf_ticker, period='5d')

        if df_raw is None or len(df_raw) < 200:
            print(f"  건너뜀: 데이터 부족")
            continue

        print(f"  데이터: {len(df_raw)}개 1분봉")
        result = train_kr_scalping_model(api_ticker, yf_ticker, name, df_raw)
        if result:
            all_results.append(result)

    print("\n\n" + "=" * 70)
    print("국내 스캘핑 모델 학습 요약")
    print("=" * 70)

    if all_results:
        saved = [r for r in all_results if r['saved']]
        print(f"\n  총 {len(all_results)}개 학습, {len(saved)}개 저장")
        print(f"\n  {'종목':12s} {'Acc':>7} {'WinR':>7} {'AvgRet':>8} {'Saved'}")
        print("  " + "-" * 45)
        for r in all_results:
            mark = "YES" if r['saved'] else "NO"
            print(f"  {r['name']:12s} {r['accuracy']*100:>6.1f}% {r['win_rate']:>6.1f}% "
                  f"{r['avg_return']:>+7.2f}% {mark:>5}")
    else:
        print("  저장된 모델 없음")

    # 유니버설 KR SGD 온라인 모델 초기 학습
    models_dir = os.path.join(PROJECT_ROOT, 'models')
    ticker_list = [{'api_ticker': t[0], 'yf_ticker': t[1], 'name': t[2]}
                   for t in stocks]
    train_universal_kr_scalping_model(ticker_list, models_dir)

    # 재학습 완료 Slack 알림
    if all_results:
        notify_retrain_complete(all_results, market="KR")


if __name__ == '__main__':
    main()
