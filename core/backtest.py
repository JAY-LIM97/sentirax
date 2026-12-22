"""스윙 신호 평가. 봇이 실제로 하는 것과 같은 순서로 계산한다."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

BUY_PROB = 0.55
SELL_PROB = 0.45    # 매도 확률 0.55 이상과 같다


def swing_backtest(prob: pd.Series, open_: pd.Series, cost_pct: float = 0.1) -> dict:
    """
    t일 종가로 신호를 내고 t+1일 시가에 체결한다. 신호가 없는 날도 빠짐없이 센다.

    prob: 날짜별 매수 확률, open_: 같은 날짜의 시가, cost_pct: 편도 비용(%)
    """
    forward = (open_.shift(-2) / open_.shift(-1) - 1) * 100
    position = pd.Series(np.where(prob >= BUY_PROB, 1.0, np.where(prob <= SELL_PROB, 0.0, np.nan)),
                         index=prob.index).ffill().fillna(0.0)
    turnover = position.diff().abs().fillna(position)
    known = forward.notna()
    daily = (position * forward - turnover * cost_pct)[known]
    up = forward[known] > 0
    return {
        'strategy_return': ((1 + daily / 100).prod() - 1) * 100,
        'hold_return': ((1 + forward[known] / 100).prod() - 1) * 100,
        'accuracy': float(((prob[known] >= 0.5) == up).mean()),
        'auc': float(roc_auc_score(up, prob[known])) if up.nunique() == 2 else float('nan'),
        'num_trades': int((position.diff().fillna(position) > 0).sum()),
        'days': int(known.sum()),
    }
