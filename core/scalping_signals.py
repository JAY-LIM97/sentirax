"""
Sentirax 스캘핑 신호 엔진 (1분봉)

[전략 1] 5분봉 박스 돌파
  - 직전 5분봉의 고점·저점을 '박스'로 정의
  - 1분봉이 박스 상단을 종가 돌파 시 매수
  - SL: 매수 캔들 저점 / TP: SL 범위의 1.5배

[전략 2] EMA200 + RSI50 + 상승장악형 캔들
  - 가격이 EMA200 위 (상승추세)
  - RSI > 50 (상승 모멘텀)
  - 상승장악형 캔들 발생
  - SL: 최근 저점 / TP: SL 범위의 2배

[전략 3] 유동성 채널 패턴 돌파
  - 상승추세 확인 (5봉 고점·저점 연속 상승)
  - 시장장학 캔들 발생 후 8봉 이상 수렴 채널 형성
  - 채널 상단 돌파 매수 (망치형 캔들 = 거짓 돌파 → 제외)
  - SL: 채널 하단 / TP: SL 범위의 2배

앙상블 방식:
  - GradientBoosting ML 모델 (기존, 기본 필터)
  - Rule-based Signal Score 0~3 (전략별 합산)
  - 최종 진입: ML + Rule 복합 조건 판단
  - 동적 TP/SL: ATR 기반, 전략 수에 따라 배율 상향
"""

import numpy as np
import pandas as pd


# ──────────────────────────────────────────────────────────────────────────────
# Feature Engineering  (학습·실행 파일 공유)
# ──────────────────────────────────────────────────────────────────────────────

def create_scalping_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    1분봉 스캘핑 Feature Engineering

    기존 피처 (하위 호환) + 전략별 신호 피처 추가
    기존 모델은 저장된 feature_names만 사용 → 새 피처 무시 (하위 호환)
    재학습 시 새 피처까지 포함하여 성능 향상
    """
    feat = pd.DataFrame(index=df.index)

    # ── 기존 피처 (하위 호환) ────────────────────────────────────────────────
    feat['close']  = df['Close']
    feat['volume'] = df['Volume']

    for p in [1, 3, 5, 10, 15, 30]:
        feat[f'return_{p}m'] = df['Close'].pct_change(p) * 100

    for p in [5, 10, 20, 60]:
        feat[f'ma_{p}m']          = df['Close'].rolling(p).mean()
        feat[f'price_to_ma_{p}m'] = (df['Close'] / feat[f'ma_{p}m'] - 1) * 100

    ma20  = df['Close'].rolling(20).mean()
    std20 = df['Close'].rolling(20).std()
    feat['bb_upper'] = (df['Close'] - (ma20 + 2 * std20)) / (df['Close'] + 1e-9) * 100
    feat['bb_lower'] = (df['Close'] - (ma20 - 2 * std20)) / (df['Close'] + 1e-9) * 100
    feat['bb_width'] = (4 * std20) / (ma20 + 1e-9) * 100

    delta = df['Close'].diff()
    gain  = delta.where(delta > 0, 0).rolling(14).mean()
    loss  = (-delta.where(delta < 0, 0)).rolling(14).mean()
    move  = gain + loss
    feat['rsi_14m'] = (100 * gain / move).where(move > 1e-9, 50.0).where(move.notna())

    feat['volume_ratio_5m']  = df['Volume'] / (df['Volume'].rolling(5).mean()  + 1e-9)
    feat['volume_ratio_20m'] = df['Volume'] / (df['Volume'].rolling(20).mean() + 1e-9)
    feat['volume_spike']     = (df['Volume'] > df['Volume'].rolling(20).mean() * 2).astype(int)

    feat['candle_body']       = (df['Close'] - df['Open']) / (df['Open'] + 1e-9) * 100
    feat['candle_wick_upper'] = (
        df['High'] - df[['Open', 'Close']].max(axis=1)
    ) / (df['Open'] + 1e-9) * 100
    feat['candle_wick_lower'] = (
        df[['Open', 'Close']].min(axis=1) - df['Low']
    ) / (df['Open'] + 1e-9) * 100

    day_high = df['High'].rolling(60).max()
    day_low  = df['Low'].rolling(60).min()
    feat['price_position'] = (df['Close'] - day_low) / (day_high - day_low + 0.001) * 100

    ret_1m = df['Close'].pct_change() * 100
    feat['momentum_accel'] = ret_1m.diff()

    feat['volatility_5m']  = df['Close'].pct_change().rolling(5).std()  * 100
    feat['volatility_20m'] = df['Close'].pct_change().rolling(20).std() * 100

    typical_price = (df['High'] + df['Low'] + df['Close']) / 3
    # 매일 새로 시작한다. 안 그러면 받은 자료 기간에 따라 값이 달라진다.
    day = df.index.date
    cum_vol  = df['Volume'].groupby(day).cumsum()
    cum_vwap = (typical_price * df['Volume']).groupby(day).cumsum()
    feat['vwap_deviation'] = (df['Close'] / (cum_vwap / (cum_vol + 1e-9)) - 1) * 100

    # ── ATR (전략 공통 — 동적 TP/SL) ─────────────────────────────────────────
    tr = pd.concat([
        df['High'] - df['Low'],
        (df['High'] - df['Close'].shift(1)).abs(),
        (df['Low']  - df['Close'].shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()
    feat['atr_14m']   = atr14
    feat['atr_ratio'] = atr14 / (df['Close'] + 1e-9) * 100   # 변동성 정규화(%)

    # ── 전략 1: 5분봉 박스 돌파 ─────────────────────────────────────────────
    # 직전 5봉 고점·저점 = 박스 상단·하단
    box_high = df['High'].rolling(5).max().shift(1)
    box_low  = df['Low'].rolling(5).min().shift(1)
    feat['box_breakout_5m']  = (df['Close'] > box_high).astype(int)
    feat['box_breakdown_5m'] = (df['Close'] < box_low).astype(int)
    feat['box_breakout_pct'] = (df['Close'] - box_high) / (box_high + 1e-9) * 100  # 돌파 강도

    # ── 전략 2: EMA200 + RSI50 + 상승장악형 ─────────────────────────────────
    ema200 = df['Close'].ewm(span=200, adjust=False).mean()
    feat['ema200_dev']         = (df['Close'] / (ema200 + 1e-9) - 1) * 100
    feat['price_above_ema200'] = (df['Close'] > ema200).astype(int)
    feat['rsi_above_50']       = (feat['rsi_14m'] > 50).astype(int)

    # 상승장악형: 양봉 + 현재 시가 < 전봉 종가 + 현재 종가 > 전봉 시가
    curr_bull = df['Close'] > df['Open']
    engulf_o  = df['Open']  < df['Close'].shift(1)
    engulf_c  = df['Close'] > df['Open'].shift(1)
    feat['bullish_engulfing']        = (curr_bull & engulf_o & engulf_c).astype(int)
    # 강력 장악형: 전봉이 음봉 + 완전 장악
    feat['strong_bullish_engulfing'] = (
        curr_bull &
        (df['Close'].shift(1) < df['Open'].shift(1)) &
        engulf_o & engulf_c
    ).astype(int)

    # 전략 2 통합 플래그
    feat['s2_signal'] = (
        feat['price_above_ema200'] &
        feat['rsi_above_50'] &
        feat['strong_bullish_engulfing']    # 장악형은 앞 봉이 음봉이어야 성립한다
    ).astype(int)

    # ── 전략 3 (구): 유동성 채널 — 하위호환 피처 유지 ───────────────────────
    candle_range = df['High'] - df['Low']
    avg_range    = candle_range.rolling(20).mean()
    feat['market_maker_candle'] = (candle_range > avg_range * 2.0).astype(int)

    mm_range_ref            = candle_range.rolling(10).max().shift(1)
    is_conv                 = (candle_range < mm_range_ref * 0.5).astype(int)
    feat['channel_convergence'] = is_conv
    feat['convergence_count']   = is_conv.rolling(8).sum()

    ch_high = df['High'].rolling(10).max().shift(1)
    ch_low  = df['Low'].rolling(10).min().shift(1)
    feat['channel_breakout_up']       = (df['Close'] > ch_high).astype(int)
    feat['channel_breakout_strength'] = (df['Close'] - ch_high) / (ch_high + 1e-9) * 100

    body_abs   = (df['Close'] - df['Open']).abs()
    lower_wick = df[['Open', 'Close']].min(axis=1) - df['Low']
    upper_wick = df['High'] - df[['Open', 'Close']].max(axis=1)
    feat['hammer_candle'] = (
        (lower_wick > body_abs * 2) &
        (upper_wick < body_abs * 0.5) &
        (body_abs > 0)
    ).astype(int)

    highs_up = (df['High'] > df['High'].shift(1)).rolling(5).sum() >= 4
    lows_up  = (df['Low']  > df['Low'].shift(1)).rolling(5).sum()  >= 4
    feat['uptrend_5bar'] = (highs_up & lows_up).astype(int)

    # 구 s3_signal: 하위호환 유지
    feat['s3_signal'] = (
        feat['channel_breakout_up'] &
        feat['uptrend_5bar'] &
        (feat['hammer_candle'] == 0)
    ).astype(int)

    # ── 전략 3 (신): Liquidity Sweep — 저점 스윕 + 즉시 흡수 ──────────────
    # Delta Proxy: OHLCV로 매수압력 근사
    # = ((Close - Low) - (High - Close)) / (High - Low) × Volume
    hl_range    = df['High'] - df['Low'] + 1e-9
    delta_proxy = (
        (df['Close'] - df['Low']) - (df['High'] - df['Close'])
    ) / hl_range * df['Volume'] / (df['Volume'].rolling(20).mean() + 1e-9)   # 평균 거래량 대비
    feat['delta_proxy'] = delta_proxy
    feat['cvd_10m']     = delta_proxy.rolling(10).sum()  # 10봉 누적 CVD

    # Stop Run: 직전 20봉 저점 스윕 (look-ahead 방지: shift(1))
    prev_low_20 = df['Low'].rolling(20).min().shift(1)
    swept       = df['Low'] < prev_low_20

    # Reclaim 1봉: 스윕 동시에 종가 복귀
    reclaim_1bar = swept & (df['Close'] > prev_low_20)
    # Reclaim 2봉: 전봉 스윕 + 현봉 종가 복귀
    reclaim_2bar = swept.shift(1).fillna(False) & (df['Close'] > prev_low_20)
    feat['sweep_below_low']     = swept.astype(int)
    feat['reclaim_after_sweep'] = reclaim_1bar.astype(int)
    feat['reclaim_2bar']        = reclaim_2bar.astype(int)

    # Volume Spike > 2× avg (Stop Run 거래량 확인)
    avg_vol_20 = df['Volume'].rolling(20).mean()
    feat['volume_spike_2x'] = (df['Volume'] > avg_vol_20 * 2).astype(int)

    # Absorption Candle: 아래 꼬리 > 몸통 (저가 스윕 후 매수세 흡수)
    feat['absorption_candle'] = (lower_wick > body_abs).astype(int)

    # RSI Bullish Divergence: 가격 신저점 + RSI 고저점 (5봉)
    price_lower_low = df['Low'] < df['Low'].rolling(5).min().shift(1)
    rsi_higher_low  = feat['rsi_14m'] > feat['rsi_14m'].rolling(5).min().shift(1)
    feat['rsi_bullish_div'] = (price_lower_low & rsi_higher_low).astype(int)

    # S3 Liquidity Sweep 통합 플래그
    # 필수: (1봉 or 2봉 회복) + 거래량 스파이크 + 흡수 캔들
    # 보조: RSI 다이버전스 OR CVD 양수 (둘 중 하나)
    feat['s3_liq_signal'] = (
        (reclaim_1bar | reclaim_2bar) &
        feat['volume_spike_2x'].astype(bool) &
        feat['absorption_candle'].astype(bool) &
        (feat['rsi_bullish_div'].astype(bool) | (feat['cvd_10m'] > 0))
    ).astype(int)

    return feat


# ──────────────────────────────────────────────────────────────────────────────
# 거래 결과 (학습 라벨·백테스트 공용)
# ──────────────────────────────────────────────────────────────────────────────

MAX_HOLD_BARS = 30


def trade_outcomes(df: pd.DataFrame, take_profit: float, stop_loss: float,
                   max_hold: int = MAX_HOLD_BARS) -> pd.DataFrame:
    """
    각 봉에서 신호가 났다고 할 때의 수익률(%)과 보유 봉 수 (비용 제외)

    - 다음 봉 시가에 산다. 신호 봉의 종가로는 살 수 없다.
    - 한 봉에서 익절·손절에 모두 닿으면 순서를 알 수 없으므로 손절로 본다.
    - 당일 안에 끝낸다. 아직 결과를 알 수 없는 봉은 NaN.
    """
    open_, high, low, close = (df[c].to_numpy(dtype=float) for c in ('Open', 'High', 'Low', 'Close'))
    day = np.array(df.index.date)
    n = len(df)
    ret, held = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(n - 1):
        if day[i + 1] != day[i]:
            continue
        entry = open_[i + 1]
        tp, sl = entry * (1 + take_profit / 100), entry * (1 - stop_loss / 100)
        for j in range(i + 1, i + 1 + max_hold):
            if j >= n:
                break                       # 자료가 여기서 끝나 결과를 모른다
            if day[j] != day[i]:
                ret[i], held[i] = (close[j - 1] / entry - 1) * 100, j - 1 - i
                break
            if low[j] <= sl:
                ret[i], held[i] = -stop_loss, j - i
                break
            if high[j] >= tp:
                ret[i], held[i] = take_profit, j - i
                break
        else:
            ret[i], held[i] = (close[j] / entry - 1) * 100, j - i
    return pd.DataFrame({'ret': ret, 'bars': held}, index=df.index)


# ──────────────────────────────────────────────────────────────────────────────
# Rule-based Signal Engine
# ──────────────────────────────────────────────────────────────────────────────

def compute_rule_signals(df: pd.DataFrame) -> dict:
    """
    최신 1분봉 기준 3전략 룰 신호 계산

    Returns dict:
        s1 (bool)            전략1 — 5분봉 박스 돌파
        s2 (bool)            전략2 — EMA200+RSI50+장악형
        s3 (bool)            전략3 — 유동성 채널 돌파
        signal_score (int)   0~3 (부합 전략 수)
        dynamic_tp (float)   ATR 기반 동적 TP%
        dynamic_sl (float)   ATR 기반 동적 SL%
        breakdown_risk (bool) 거짓 돌파 위험 여부
    """
    default = {
        's1': False, 's2': False, 's3': False,
        'signal_score': 0,
        'dynamic_tp': 1.5, 'dynamic_sl': 1.0,
        'breakdown_risk': False,
    }

    if df is None or len(df) < 210:   # EMA200 계산 최소 봉 수
        return default

    try:
        feat    = create_scalping_features(df)
        latest  = feat.iloc[-1]
        current = float(df['Close'].iloc[-1])

        s1 = bool(latest.get('box_breakout_5m', 0))
        s2 = bool(latest.get('s2_signal', 0))

        # S3: Liquidity Sweep 신호 우선, 없으면 구 채널 신호 폴백
        # (2봉 회복 여부는 최신 봉 데이터로 직접 체크)
        s3_liq = bool(latest.get('s3_liq_signal', 0))
        s3_old = bool(latest.get('s3_signal', 0))
        s3 = s3_liq or s3_old
        score = int(s1) + int(s2) + int(s3)

        # S3 디버그 정보
        if s3:
            s3_src = 'LIQ' if s3_liq else 'CH'
        else:
            s3_src = None

        # 거짓 돌파 위험: 망치형이면서 채널 상향 돌파인 경우
        # Liquidity Sweep S3는 absorption_candle로 걸러지므로 제외
        breakdown_risk = (
            bool(latest.get('hammer_candle', 0)) and
            bool(latest.get('channel_breakout_up', 0)) and
            not s3_liq   # liq 스윕 신호가 있으면 hammer를 false break로 보지 않음
        )

        # ── 동적 TP/SL (ATR + 캔들 저점 기반) ──────────────────────────────
        atr_val    = float(latest.get('atr_14m', 0) or 0)
        buy_low    = float(df['Low'].iloc[-1])

        sl_candle  = max((current - buy_low) / (current + 1e-9) * 100, 0.3)
        sl_atr     = max(atr_val / (current + 1e-9) * 100, 0.3) if atr_val > 0 else 1.0

        # 캔들 저점 기준 60%, ATR 기준 40% 혼합
        sl_pct = sl_candle * 0.6 + sl_atr * 0.4

        # TP 배율: 신호 수에 따라 상향
        if score == 3:
            tp_ratio = 2.5   # 3전략 모두 일치 → 더 길게
        elif s2 or s3:
            tp_ratio = 2.0   # 전략 2·3 우선
        else:
            tp_ratio = 1.5   # 전략 1 전용

        tp_pct = sl_pct * tp_ratio

        # 합리적 범위 제한 (스캘핑 현실 범위)
        sl_pct = max(0.8, min(sl_pct, 2.5))
        tp_pct = max(1.0, min(tp_pct, 5.0))

        return {
            's1': s1,
            's2': s2,
            's3': s3,
            's3_src': s3_src,          # 'LIQ' | 'CH' | None
            'signal_score': score,
            'dynamic_tp': round(tp_pct, 2),
            'dynamic_sl': round(sl_pct, 2),
            'breakdown_risk': breakdown_risk,
            # Liquidity Sweep 세부 정보
            'cvd_positive': float(latest.get('cvd_10m', 0)) > 0,
            'rsi_div':      bool(latest.get('rsi_bullish_div', 0)),
            'absorption':   bool(latest.get('absorption_candle', 0)),
        }

    except Exception:
        return default
