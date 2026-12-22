"""스캘핑 모델 학습 공통부 (미국·국내)"""

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from core.scalping_signals import MAX_HOLD_BARS, create_scalping_features, trade_outcomes

# 종목마다 단위가 다른 값은 학습에서 뺀다
RAW_COLUMNS = ['close', 'volume', 'ma_5m', 'ma_10m', 'ma_20m', 'ma_60m', 'atr_14m']
MIN_TRADES = 10


def adaptive_levels(df: pd.DataFrame) -> Tuple[float, float]:
    """평균 봉 변동폭에 맞춘 (익절%, 손절%)"""
    avg_range = (df['High'] / df['Low'] - 1).mean() * 100
    return (min(max(round(avg_range * 1.2, 1), 0.8), 3.0),
            min(max(round(avg_range * 0.8, 1), 0.5), 2.0))


def training_table(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str], float, float]:
    """피처와 결과(label, ret, bars)를 합친 표"""
    tp, sl = adaptive_levels(df)
    features = create_scalping_features(df)
    columns = [c for c in features.columns if c not in RAW_COLUMNS]
    outcome = trade_outcomes(df, tp, sl)
    table = features[columns].join(outcome).replace([np.inf, -np.inf], np.nan).dropna()
    table['label'] = (table['ret'] >= tp).astype(int)
    return table, columns, tp, sl


def backtest(table: pd.DataFrame, buy: np.ndarray, cost_pct: float) -> List[float]:
    """신호대로 거래했을 때의 비용 차감 수익률(%). 보유 중에는 새로 사지 않는다."""
    trades, free_at = [], 0
    for i, (ret, held) in enumerate(zip(table['ret'].values, table['bars'].values)):
        if buy[i] and i >= free_at:
            trades.append(ret - cost_pct)
            free_at = i + int(held) + 1
    return trades


def train(df: pd.DataFrame, cost_pct: float) -> Optional[dict]:
    """
    앞 80%로 학습하고 뒤 20%로 평가한다. cost_pct는 왕복 비용(%).

    saved=True는 저장 기준을 넘었다는 뜻일 뿐 우위가 검증됐다는 뜻이 아니다.
    평가 구간이 하루 정도라 우연히 통과할 수 있다.
    """
    table, columns, tp, sl = training_table(df)
    if len(table) < 100:
        print(f"  데이터 부족: {len(table)}행")
        return None
    split = int(len(table) * 0.8)
    # 경계 앞 30봉의 결과는 평가 구간의 가격으로 정해지므로 학습에서 뺀다
    fit, test = table.iloc[:split - MAX_HOLD_BARS], table.iloc[split:]
    if fit['label'].sum() < 10 or fit['label'].nunique() < 2:
        print("  익절 사례가 부족해 학습하지 않음")
        return None

    scaler = StandardScaler().fit(fit[columns])
    model = GradientBoostingClassifier(n_estimators=150, max_depth=4, learning_rate=0.1,
                                       subsample=0.8, random_state=42)
    model.fit(scaler.transform(fit[columns]), fit['label'])

    predicted = model.predict(scaler.transform(test[columns]))
    trades = backtest(test, predicted == 1, cost_pct)
    average = float(np.mean(trades)) if trades else 0.0
    result = {
        'model': model, 'scaler': scaler, 'feature_names': columns,
        'take_profit': tp, 'stop_loss': sl, 'data_points': len(table),
        'accuracy': accuracy_score(test['label'], predicted),
        'f1': f1_score(test['label'], predicted, zero_division=0),
        'num_trades': len(trades),
        'win_rate': float(np.mean([t > 0 for t in trades])) * 100 if trades else 0.0,
        'avg_return': average,
        'total_return': float(sum(trades)),
        'saved': len(trades) >= MIN_TRADES and average > 0,
    }
    print(f"  {len(table)}행, 익절 비율 {table['label'].mean() * 100:.1f}%, TP={tp}% SL={sl}% | "
          f"평가 {len(trades)}건 승률 {result['win_rate']:.1f}% 비용 후 평균 {average:+.2f}% | "
          f"{'저장' if result['saved'] else '저장 안 함'}")
    return result


def model_record(result: dict, **extra) -> dict:
    """pkl로 저장할 형식"""
    from datetime import datetime
    return {
        'model': result['model'], 'scaler': result['scaler'],
        'feature_names': result['feature_names'],
        'train_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'params': {'take_profit': result['take_profit'], 'stop_loss': result['stop_loss'],
                   'max_hold_minutes': MAX_HOLD_BARS},
        'performance': {k: result[k] for k in ('accuracy', 'f1', 'num_trades', 'win_rate',
                                               'avg_return', 'total_return')},
        **extra,
    }


def summary(result: dict) -> dict:
    return {k: v for k, v in result.items() if k not in ('model', 'scaler', 'feature_names')}


def train_online(learner, frames: List[pd.DataFrame]) -> bool:
    """여러 종목을 합쳐 온라인 학습 모델을 초기화한다."""
    tables, columns = [], None
    for df in frames:
        table, columns, _, _ = training_table(df)
        if len(table) >= 50:
            tables.append(table)
    if not tables:
        print("  데이터가 없어 온라인 모델을 학습하지 않음")
        return False
    merged = pd.concat(tables)
    return learner.initialize_with_bulk(merged[columns].values, merged['label'].values, columns)
