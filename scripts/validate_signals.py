"""
매매 신호 재검증 (시세만 내려받으며 주문과 모델 저장은 하지 않는다)

과거 자료로만 학습하고 그다음 기간을 예측하기를 반복해, 봇과 같은 순서로 거래했을 때의
성과를 단순 보유와 비교한다. 비용은 넣지만 슬리피지는 넣지 않으므로 실제는 이보다 나쁘다.
종목 목록이 지금 살아남은 대형주라 보유와 전략 모두 과거 수익이 부풀려져 있다.

    python scripts/validate_signals.py            # 전부
    python scripts/validate_signals.py kr-swing   # us-swing, kr-swing, us-scalping, kr-scalping
"""

import contextlib
import io
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from core.backtest import swing_backtest
from core.feature_engineer import FeatureEngineer
from core.scalping_training import training_table
from core.swing_data import SWING_TICKERS, load_swing_frame
from scripts.domestic_swing_bot import DomesticSwingBot
from scripts.get_domestic_surging_stocks import KR_UNIVERSE

YEARS = 5
TRAIN_DAYS, STEP_DAYS = 500, 21
SCALPING_TICKERS = ['AMAT', 'ARM', 'COIN', 'CRWD', 'DKNG', 'FSLR', 'HOOD', 'MARA', 'MRNA', 'PINS']


def us_swing():
    engineer, results, probs, ups = FeatureEngineer(1.0), [], [], []
    for ticker in SWING_TICKERS:
        df = load_swing_frame(ticker, YEARS * 365)
        if df is None:
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            X, y = engineer.prepare_ml_data(df)
        every_day = engineer.create_features(df)[X.columns].dropna()
        parts = []
        for start in range(TRAIN_DAYS, len(every_day), STEP_DAYS):
            past = every_day.index[start - TRAIN_DAYS:start - 1]
            fit = X.loc[X.index.intersection(past)]
            if y[fit.index].nunique() < 2:
                continue
            scaler = StandardScaler().fit(fit)
            model = LogisticRegression(max_iter=1000).fit(scaler.transform(fit), y[fit.index])
            now = every_day.iloc[start:start + STEP_DAYS]
            parts.append(pd.Series(model.predict_proba(scaler.transform(now))[:, 1], now.index))
        if not parts:
            continue
        prob = pd.concat(parts)
        open_ = df['Open'].reindex(prob.index)
        results.append(swing_backtest(prob, open_, cost_pct=0.1))
        forward = open_.shift(-2) / open_.shift(-1) - 1
        probs.append(prob[forward.notna()])
        ups.append(forward.dropna() > 0)
    r = pd.DataFrame(results)
    print(f"\n[미국 스윙] {len(r)}종목, 종목당 평균 {r['days'].mean():.0f}일")
    print(f"  AUC {roc_auc_score(pd.concat(ups), pd.concat(probs)):.3f} (0.5는 우위 없음), "
          f"적중률 {r['accuracy'].mean() * 100:.1f}%")
    print(f"  종목 평균 전략 {r['strategy_return'].mean():+.1f}% / 보유 {r['hold_return'].mean():+.1f}%, "
          f"보유보다 나은 종목 {(r['strategy_return'] > r['hold_return']).sum()}개")


def kr_swing():
    """봇의 compute_signals를 그대로 하루씩 돌린다."""
    bot, trades, hold = DomesticSwingBot.__new__(DomesticSwingBot), [], []
    for _, yf_ticker, _ in KR_UNIVERSE:
        df = yf.Ticker(yf_ticker).history(period=f'{YEARS}y').dropna(subset=['Close'])
        if len(df) < 100:
            continue
        hold.append(df['Close'].pct_change().mean() * 100)
        entry = None
        for i in range(61, len(df) - 1):
            signal = bot.compute_signals(df.iloc[i - 61:i + 1], {})
            price = df['Open'].iloc[i + 1]
            if entry is None and signal['buy_signal'] and signal['vol_ratio'] >= 1.5:
                entry = (i, price)
            elif entry is not None and signal['sell_signal']:
                trades.append(((price / entry[1] - 1) * 100 - 0.23, i - entry[0]))
                entry = None
    t = pd.DataFrame(trades, columns=['ret', 'days'])
    print(f"\n[국내 스윙] {len(t)}건, 평균 {t['ret'].mean():+.2f}% (비용 후), "
          f"승률 {(t['ret'] > 0).mean() * 100:.0f}%, 평균 {t['days'].mean():.0f}일 보유")
    print(f"  같은 일수만큼 아무 때나 보유했을 때의 기대 {np.mean(hold) * t['days'].mean():+.2f}%")


def scalping(market: str):
    cost = 0.2 if market == 'US' else 0.23
    tickers = SCALPING_TICKERS if market == 'US' else [u[1] for u in KR_UNIVERSE[:10]]
    out = []
    for ticker in tickers:
        chunks = []
        end = pd.Timestamp.now(tz='UTC')
        for week in range(4):       # 1분봉은 한 번에 7일, 최근 30일까지만 받을 수 있다
            stop = end - pd.Timedelta(days=7 * week)
            chunks.append(yf.Ticker(ticker).history(start=stop - pd.Timedelta(days=7), end=stop,
                                                    interval='1m'))
        df = pd.concat([c for c in chunks if not c.empty]).sort_index()
        df = df[~df.index.duplicated()].dropna(subset=['Close'])
        table, columns, _, _ = training_table(df)
        day = np.array(table.index.date)
        days = sorted(set(day))
        for i in range(5, len(days)):
            fit = table[np.isin(day, days[i - 5:i])]
            now = table[day == days[i]]
            if fit['label'].sum() < 20 or now.empty:
                continue
            model = HistGradientBoostingClassifier(max_depth=4, random_state=42)
            model.fit(fit[columns], fit['label'])
            out.append(pd.DataFrame({'p': model.predict_proba(now[columns])[:, 1],
                                     'label': now['label'], 'net': now['ret'] - cost}))
    r = pd.concat(out)
    picked = r[r['p'] >= 0.55]
    print(f"\n[{'미국' if market == 'US' else '국내'} 스캘핑] {len(tickers)}종목, 최근 4주 {len(r)}봉")
    print(f"  AUC {roc_auc_score(r['label'], r['p']):.3f}, 아무 때나 진입 {r['net'].mean():+.3f}%, "
          f"확률 0.55 이상 {len(picked)}건 평균 {picked['net'].mean():+.3f}% (비용 후)")


CHECKS = {'us-swing': us_swing, 'kr-swing': kr_swing,
          'us-scalping': lambda: scalping('US'), 'kr-scalping': lambda: scalping('KR')}


if __name__ == '__main__':
    names = sys.argv[1:] or list(CHECKS)
    if unknown := set(names) - set(CHECKS):
        sys.exit(f"알 수 없는 항목: {', '.join(unknown)} (가능: {', '.join(CHECKS)})")
    for name in names:
        CHECKS[name]()
