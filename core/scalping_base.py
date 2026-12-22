"""
스캘핑 봇 공통부 — 포지션, 주문, 체크포인트, 반복 실행

원칙:
- 포지션에는 실제 체결된 수량과 가격만 기록한다.
- 매도가 확인되기 전에는 포지션을 지우지 않는다.
- 결과를 모르는 주문이 있는 종목에는 새 주문을 내지 않는다 (self.unconfirmed).
- 내가 산 수량까지만 판다. 같은 계좌의 다른 보유분은 건드리지 않는다.
"""

import json
import os
import time
import traceback
from contextlib import contextmanager
from datetime import datetime, timedelta

import numpy as np

import yfinance as yf

from core.bars import age_minutes, completed_minutes
from core.broker import create_broker
from core.market_hours import is_holiday, is_open, market_today, past_force_close
from core.order_execution import execute_order, pending_order, settle_pending
from core.scalping_signals import compute_rule_signals, create_scalping_features
from core.sizing import account_balance, affordable_quantity
from core.slack_notifier import (
    notify_daily_summary, notify_trade_close, notify_trade_open, send_slack_message,
)
from core.state import PROJECT_ROOT, file_lock, read_json, state_path, write_json
from core.strategy import entries_allowed, load_strategy_config, model_age_days

RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
MAX_HOLD_MINUTES = 30
FORCE_CLOSE_ATTEMPTS = 3
MAX_DATA_AGE_MINUTES = 3      # 이보다 늦은 시세로는 새로 사지 않는다
MAX_MODEL_AGE_DAYS = 7        # 최근 5일로 학습하는 모델이라 금방 낡는다


def _to_json(record: dict) -> dict:
    def convert(value):
        if isinstance(value, datetime):
            return value.isoformat()
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        return value
    return {k: convert(v) for k, v in record.items()}


def _from_json(record: dict) -> dict:
    out = dict(record)
    for key in ('entry_time', 'exit_time'):
        if out.get(key):
            out[key] = datetime.fromisoformat(out[key])
    if out.get('entry_features_raw') is not None:
        out['entry_features_raw'] = np.array(out['entry_features_raw'])
    return out


class ScalpingBotBase:
    MARKET = 'US'
    DOMESTIC = False
    CURRENCY = 'usd'
    CONFIG_KEY = 'scalping'

    def __init__(self, api=None):
        self.api = api or create_broker()
        self.paper_trading = self.api.paper_trading
        self.models_dir = MODELS_DIR
        self.positions = {}
        self.unconfirmed = {}   # {ticker: 결과를 모르는 주문}
        self.trade_log = []
        self._balance = None
        self._interrupted = False
        self._load_checkpoint()

    # 하위 클래스가 구현
    def latest_price(self, ticker: str):
        raise NotImplementedError

    def select_targets(self, models: dict, max_n: int) -> dict:
        raise NotImplementedError

    def _money(self, amount: float) -> str:
        return f"{amount:,.0f}원" if self.DOMESTIC else f"${amount:,.2f}"

    def _alert(self, text: str):
        print(f"  ⚠️  {text}")
        mode = '모의' if self.paper_trading else '실전'
        send_slack_message(f"⚠️ *[{self.MARKET}·{mode}]* {text}")

    # ── 체크포인트 ──────────────────────────────────────────────────────

    def _checkpoint_path(self) -> str:
        mode = 'paper' if self.paper_trading else 'live'
        return state_path(f'{self.CONFIG_KEY}_{mode}.json')

    @contextmanager
    def exclusive(self):
        """같은 봇을 두 개 켜면 같은 포지션을 두 번 판다. 하나만 거래하게 한다."""
        try:
            lock = file_lock(self._checkpoint_path() + '.run', timeout=0)
            lock.__enter__()
        except TimeoutError:
            raise RuntimeError(f"[{self.MARKET}] 스캘핑 봇이 이미 실행 중입니다") from None
        try:
            # 잠금을 얻기 전에 다른 프로세스가 바꿨을 수 있다
            self.positions, self.unconfirmed, self.trade_log = {}, {}, []
            self._load_checkpoint()
            yield
        finally:
            lock.__exit__(None, None, None)

    def _save_checkpoint(self):
        """시뮬레이션 포지션은 저장하지 않는다. 복원되면 실제 보유로 착각하기 때문이다."""
        write_json(self._checkpoint_path(), {
            'positions': {t: _to_json(p) for t, p in self.positions.items()
                          if not p.get('simulated')},
            'unconfirmed': {t: {**u, 'template': _to_json(u['template'])}
                            for t, u in self.unconfirmed.items()},
            'trade_log': [_to_json(t) for t in self.trade_log if not t.get('simulated')],
        })

    def _load_checkpoint(self):
        """오래된 포지션도 복원한다. 버리면 아무도 팔지 않는 주식이 남는다."""
        saved = read_json(self._checkpoint_path())
        if not saved:
            return
        self.positions = {t: _from_json(p) for t, p in saved['positions'].items()}
        self.unconfirmed = {t: {**u, 'template': _from_json(u['template'])}
                            for t, u in saved['unconfirmed'].items()}
        # 일일 손실 한도는 오늘 거래만 센다
        today = market_today(self.MARKET)
        logs = [_from_json(t) for t in saved['trade_log']]
        self.trade_log = [t for t in logs if t.get('exit_time')
                          and market_today(self.MARKET, t['exit_time']) == today]
        if self.positions:
            print(f"  체크포인트 복원: 포지션 {len(self.positions)}개 ({', '.join(self.positions)})")
        if self.unconfirmed:
            self._alert(f"결과 미확인 주문이 남아 있습니다: {', '.join(self.unconfirmed)}")

    # ── 수량 ────────────────────────────────────────────────────────────

    def step_quantity(self, price: float, config: dict) -> int:
        """1회 진입 수량: 총자산 × 스캘핑 비중 × 단계 비중 (기본 6%)"""
        alloc = config.get('allocation', {})
        if self._balance is None:
            read = (self.api.get_account_summary_domestic if self.DOMESTIC
                    else self.api.get_account_summary)
            self._balance = account_balance(read(), self.CURRENCY)
        if self._balance is None:
            print("  ❌ 잔고 조회 실패 — 매수하지 않음")
            return 0
        share = alloc.get('scalping_pct', 0.60) * alloc.get('scalping_step_pct', 0.10)
        qty = affordable_quantity(self._balance, share, price, alloc.get('cash_buffer_pct', 0.15))
        if qty == 0:
            print(f"    예산으로 1주도 살 수 없음 ({self._money(price)}) — 건너뜀")
        return qty

    # ── 주문과 체결 반영 ────────────────────────────────────────────────

    def _execute(self, side: str, ticker: str, qty: int, price: float,
                 template: dict, reason: str = ''):
        """주문을 내고 실제 체결분을 반영한 뒤 바로 저장한다."""
        self._balance = None
        pending = {**pending_order(side, qty, price), 'filled': 0, 'filled_value': 0.0,
                   'template': template, 'reason': reason}
        self.unconfirmed[ticker] = pending
        self._save_checkpoint()

        result = execute_order(self.api, side, ticker, qty, price, domestic=self.DOMESTIC)
        self._apply_fill(side, ticker, result.filled_qty, result.avg_price, template, reason)
        if result.status != 'unknown':
            del self.unconfirmed[ticker]
        else:
            pending.update(order=result.order, filled=result.filled_qty,
                           filled_value=result.filled_qty * result.avg_price)
            self._alert(f"{ticker} {side} {qty}주 주문 결과 미확인. 증권사 앱에서 확인하세요. "
                        f"확인될 때까지 이 종목은 주문하지 않습니다.")
        self._save_checkpoint()
        print(f"    {side} {ticker}: {result.status} "
              f"{result.filled_qty}/{qty}주 @ {self._money(result.avg_price or price)}")
        self._interrupted = self._interrupted or result.interrupted
        return result

    def _stop_if_interrupted(self):
        if self._interrupted:
            self._interrupted = False
            raise KeyboardInterrupt

    def _apply_fill(self, side: str, ticker: str, qty: int, price: float,
                    template: dict, reason: str):
        if qty <= 0:
            return
        pos = self.positions.get(ticker)
        if side == 'BUY':
            if pos is None:
                self.positions[ticker] = {**template, 'quantity': qty, 'entry_price': price}
            else:
                total = pos['quantity'] + qty
                pos['entry_price'] = (pos['entry_price'] * pos['quantity'] + price * qty) / total
                pos['quantity'] = total
            return
        if pos is None:
            return
        pos['sold_qty'] = pos.get('sold_qty', 0) + qty
        pos['sold_value'] = pos.get('sold_value', 0.0) + qty * price
        pos['quantity'] -= qty
        if pos['quantity'] <= 0:
            self._finish(ticker, reason)

    def _finish(self, ticker: str, reason: str):
        """다 팔린 포지션을 거래 기록으로 옮긴다."""
        pos = self.positions.pop(ticker)
        exit_price = pos['sold_value'] / pos['sold_qty']
        pnl_pct = (exit_price / pos['entry_price'] - 1) * 100
        now = datetime.now()
        hold_min = (now - pos['entry_time']).total_seconds() / 60
        print(f"  [CLOSE] {ticker}: {pnl_pct:+.2f}% ({reason}) | "
              f"{self._money(pos['entry_price'])} → {self._money(exit_price)}")

        self.trade_log.append({
            'ticker': ticker, 'name': pos.get('name', ticker),
            'entry_price': pos['entry_price'], 'exit_price': exit_price, 'pnl_pct': pnl_pct,
            'reason': reason, 'entry_time': pos['entry_time'], 'exit_time': now,
            'simulated': bool(pos.get('simulated')),
        })
        if pos.get('simulated'):
            return

        features = pos.get('entry_features_raw')
        try:
            if features is not None and self.online_learner.is_ready():
                self.online_learner.update(features, pnl_pct, reason,
                                           ol_prob=pos.get('ol_prob'), gbm_prob=pos.get('gbm_prob'))
        except Exception as e:
            print(f"  온라인 학습 오류 (거래에는 영향 없음): {e}")
        notify_trade_close(ticker, pos['entry_price'], exit_price, pnl_pct, reason, hold_min,
                           market=self.MARKET, paper_trading=self.paper_trading)

    def _holding(self, ticker: str) -> int:
        if self.DOMESTIC:
            return self.api.get_holding_qty_domestic(ticker)
        return self.api.get_holding_qty(ticker)

    def resolve_unconfirmed(self):
        """결과를 모르던 주문을 다시 확인해 확정되면 반영한다."""
        for ticker, u in list(self.unconfirmed.items()):
            result = settle_pending(self.api, ticker, u, domestic=self.DOMESTIC)
            if (result.status == 'unknown' and u['order'] is None and u['side'] == 'SELL'
                    and self._holding(ticker) == 0):
                # 목록에서 찾지 못했지만 보유가 0이면 팔린 것이다
                del self.unconfirmed[ticker]
                pos = self.positions.get(ticker)
                if pos:
                    self._apply_fill('SELL', ticker, pos['quantity'], u['price'],
                                     u['template'], u['reason'])
                self._save_checkpoint()
                continue
            if result.status == 'unknown':
                self._save_checkpoint()
                self._alert(f"{ticker} {u['side']} {u['qty']}주 주문이 아직 미확인입니다. 이 종목은 "
                            f"손절도 멈춰 있으니 증권사 앱에서 직접 확인하세요.")
                if result.interrupted:
                    raise KeyboardInterrupt
                continue
            del self.unconfirmed[ticker]
            new_qty = result.filled_qty - u['filled']
            if new_qty > 0:
                value = result.filled_qty * result.avg_price - u['filled_value']
                self._apply_fill(u['side'], ticker, new_qty, value / new_qty,
                                 u['template'], u['reason'])
            print(f"  미확인 주문 확정: {ticker} {u['side']} {result.filled_qty}/{u['qty']}주")
            self._save_checkpoint()

    def enter_position(self, ticker: str, signal: dict, qty: int, execute: bool,
                       tags=(), step: int = 1):
        """매수하고 체결된 만큼 포지션을 만든다."""
        if qty <= 0 or ticker in self.positions or ticker in self.unconfirmed:
            return
        template = {
            'entry_time': datetime.now(), 'tp': signal['tp'], 'sl': signal['sl'], 'step': step,
            'name': signal.get('name', ticker), 'yf_ticker': signal.get('yf_ticker', ticker),
            'entry_features_raw': signal.get('entry_features_raw'),
            'ol_prob': signal.get('ol_prob'), 'gbm_prob': signal.get('gbm_prob'),
        }
        if not execute:
            self.positions[ticker] = {**template, 'quantity': qty, 'entry_price': signal['price'],
                                      'simulated': True}
            print(f"    [SIMULATED] {ticker} {qty}주 @ {self._money(signal['price'])}")
            return

        result = self._execute('BUY', ticker, qty, signal['price'], template)
        if result.filled_qty > 0:
            notify_trade_open(ticker, result.avg_price, result.filled_qty, signal['tp'],
                              signal['sl'], list(tags), market=self.MARKET,
                              paper_trading=self.paper_trading)
        self._stop_if_interrupted()

    def add_to_position(self, ticker: str, price: float, qty: int, execute: bool):
        """Step-2 추가 매수"""
        pos = self.positions[ticker]
        if qty <= 0:
            return
        if pos.get('simulated'):
            self._apply_fill('BUY', ticker, qty, price, {}, '')
            pos['step'] = 2
            return
        if not execute:
            return
        result = self._execute('BUY', ticker, qty, price, {})
        if result.filled_qty > 0 or result.status == 'unknown':
            pos['step'] = 2
            self._save_checkpoint()
        self._stop_if_interrupted()

    def close_position(self, ticker: str, price: float, reason: str, execute: bool):
        """매도한다. 다 팔리지 않으면 포지션이 남아 다음 사이클에 다시 시도한다."""
        pos = self.positions[ticker]
        if pos.get('simulated'):
            self._apply_fill('SELL', ticker, pos['quantity'], price, {}, reason)
            return
        if not execute:
            print(f"    실주문을 끈 실행이라 {ticker} 실제 포지션은 그대로 둡니다")
            return
        if ticker in self.unconfirmed:
            print(f"    {ticker}: 결과 미확인 주문이 있어 매도 보류")
            return

        held = self._holding(ticker)
        if held == 0 and not pos.get('seen_zero'):
            pos['seen_zero'] = True     # 체결 직후에는 보유 조회가 늦을 수 있다
            print(f"    {ticker}: 보유수량 0 — 한 번 더 확인한 뒤 처리")
            return
        if held > 0:
            pos.pop('seen_zero', None)
        if held == 0:
            self._alert(f"{ticker} 보유수량이 0입니다. 봇 밖에서 매도된 것으로 보고 기록에서 뺍니다.")
            if pos.get('sold_qty'):
                self._finish(ticker, reason)
            else:
                del self.positions[ticker]
            self._save_checkpoint()
            return
        if 0 < held < pos['quantity']:
            self._alert(f"{ticker} 실제 보유 {held}주 < 기록 {pos['quantity']}주. 실제 수량만 매도합니다.")
            pos['quantity'] = held
        # held < 0 (조회 실패)이면 기록한 수량으로 판다. 손절을 미루는 쪽이 더 위험하다.

        result = self._execute('SELL', ticker, pos['quantity'], price, {}, reason)
        if ticker in self.positions and result.status != 'unknown':
            print(f"    ❌ {ticker} {self.positions[ticker]['quantity']}주 미매도 — 다음 사이클에 재시도")
        self._stop_if_interrupted()

    # ── 진입 신호 ───────────────────────────────────────────────────────

    def intraday(self, yf_ticker: str):
        """최근 5일 1분봉. 학습과 같은 길이라야 이동평균 피처가 같은 값이 된다."""
        for attempt in range(3):
            try:
                return yf.Ticker(yf_ticker).history(period='5d', interval='1m')
            except Exception as e:
                print(f"  {yf_ticker} 데이터 오류: {e}")
                if attempt < 2:
                    time.sleep(2)
        return None

    def predict_entry(self, ticker: str, model_data: dict):
        """매수 확률과 룰 신호. 자료나 모델을 믿을 수 없으면 None."""
        age = model_age_days(model_data)
        if age > MAX_MODEL_AGE_DAYS:
            print(f"  {ticker}: 모델이 {age:.0f}일 전 것이라 쓰지 않음 (재학습 필요)")
            return None
        yf_ticker = model_data.get('yf_ticker') or (f'{ticker}.KS' if self.DOMESTIC else ticker)
        df = self.intraday(yf_ticker)
        if df is None or df.empty:
            return None
        df = completed_minutes(df)
        late = age_minutes(df) if len(df) else float('inf')
        if late > MAX_DATA_AGE_MINUTES:
            print(f"  {ticker}: 시세가 {late:.0f}분 늦어 진입하지 않음")
            return None

        price = float(df['Close'].iloc[-1])
        if not price > 0:
            return None

        latest = create_scalping_features(df).iloc[[-1]]
        gbm_prob = self._gbm_probability(latest, model_data)
        if gbm_prob is None:
            return None

        prob, ol_prob, raw, w_ol = gbm_prob, None, None, 0.0
        learner = self.online_learner
        if learner.is_ready():
            row = latest.reindex(columns=learner.feature_names)
            if row.notna().all(axis=None):
                raw = row.values
                _, ol_prob = learner.predict(raw)
                w_ol, w_gbm = learner.get_dynamic_weights()
                prob = ol_prob * w_ol + gbm_prob * w_gbm

        rule = compute_rule_signals(df)
        score = rule['signal_score']
        use_rule = score >= 2
        return {
            'ticker': ticker, 'yf_ticker': yf_ticker, 'name': model_data.get('name', ticker),
            'signal': int(prob >= 0.5), 'buy_prob': prob,
            'ol_prob': ol_prob, 'gbm_prob': gbm_prob, 'w_ol': w_ol, 'entry_features_raw': raw,
            'price': price,
            'tp': rule['dynamic_tp'] if use_rule else model_data['params']['take_profit'],
            'sl': rule['dynamic_sl'] if use_rule else model_data['params']['stop_loss'],
            's1': rule['s1'], 's2': rule['s2'], 's3': rule['s3'],
            'signal_score': score, 'breakdown_risk': rule['breakdown_risk'],
        }

    @staticmethod
    def _gbm_probability(latest, model_data: dict):
        row = latest.reindex(columns=model_data['feature_names'])
        if not row.notna().all(axis=None):
            return None    # 앞 봉의 값으로 대신하지 않는다
        return float(model_data['model'].predict_proba(model_data['scaler'].transform(row))[0][1])

    # ── 포지션 점검 ─────────────────────────────────────────────────────

    def check_positions(self, execute: bool):
        """TP/SL/TIMEOUT 청산과 Step-2 추가 매수"""
        config = load_strategy_config()
        step2_min_profit = config.get('allocation', {}).get('scalping_step2_min_profit_pct', 1.0)

        for ticker, pos in list(self.positions.items()):
            if ticker in self.unconfirmed:
                print(f"  {ticker}: 결과 미확인 주문이 있어 보류")
                continue
            try:
                price = self.latest_price(ticker)
                if not price or not price > 0:    # None 또는 NaN
                    print(f"  {ticker}: 시세 없음")
                    continue
                pos['last_price'] = price
                pnl_pct = (price / pos['entry_price'] - 1) * 100
                hold_min = (datetime.now() - pos['entry_time']).total_seconds() / 60

                if pnl_pct >= pos['tp']:
                    reason = 'TP'
                elif pnl_pct <= -pos['sl']:
                    reason = 'SL'
                elif hold_min >= MAX_HOLD_MINUTES:
                    reason = 'TIMEOUT'
                else:
                    reason = None

                if reason:
                    print(f"  {reason} {ticker}: {pnl_pct:+.2f}% ({hold_min:.0f}분)")
                    self.close_position(ticker, price, reason, execute)
                elif (pos.get('step') == 1 and pnl_pct >= step2_min_profit
                      and entries_allowed(self.paper_trading, config.get(self.CONFIG_KEY, {}))):
                    print(f"  STEP-2 {ticker}: {pnl_pct:+.2f}%")
                    self.add_to_position(ticker, price, self.step_quantity(price, config), execute)
                else:
                    print(f"  HOLD {ticker}: {pnl_pct:+.2f}% ({hold_min:.0f}분)")
            except Exception as e:
                print(f"  포지션 점검 오류 {ticker}: {e}")

    def force_close_all(self, reason: str, execute: bool):
        """전체 청산. 팔리지 않은 포지션은 지우지 않고 알린다."""
        for attempt in range(FORCE_CLOSE_ATTEMPTS):
            if execute:
                self.resolve_unconfirmed()
            if not self.positions:
                break
            print(f"\n  [{reason}] {len(self.positions)}개 청산 시도 {attempt + 1}")
            for ticker, pos in list(self.positions.items()):
                try:
                    price = self.latest_price(ticker)
                except Exception as e:
                    print(f"  {ticker} 시세 오류: {e}")
                    price = None
                if not price or not price > 0:
                    price = pos.get('last_price') or pos['entry_price']
                try:
                    self.close_position(ticker, price, reason, execute)
                except Exception as e:
                    print(f"  {ticker} 청산 오류: {e}")
        self._warn_open_positions()

    def _warn_open_positions(self):
        left = [f"{t} {p['quantity']}주" for t, p in self.positions.items() if not p.get('simulated')]
        if left:
            self._alert(f"청산되지 않은 포지션이 있습니다. 봇이 멈춘 동안 관리되지 않습니다: {', '.join(left)}")

    # ── 사이클 ──────────────────────────────────────────────────────────

    def run_scalping_cycle(self, models: dict, execute: bool = False):
        """1사이클: 미확인 주문 확인 → 포지션 점검 → 신규 진입"""
        self._balance = None
        config = load_strategy_config()
        cfg = config.get(self.CONFIG_KEY, {})
        risk = config.get('risk', {})

        if risk.get('stop_all_trading', False):
            print("\n  !! EMERGENCY STOP (stop_all_trading=true)")
            return

        max_positions = cfg.get('max_positions', 5)
        print(f"\n{'=' * 70}")
        print(f"  [{self.MARKET}] 스캘핑 사이클 {datetime.now():%H:%M:%S} | "
              f"포지션 {len(self.positions)}/{max_positions}")
        print('=' * 70)

        if execute:
            if not is_open(self.MARKET):
                print("  장이 열려 있지 않아 주문하지 않습니다.")
                return
            self.resolve_unconfirmed()
        self.check_positions(execute)

        if execute and past_force_close(self.MARKET):
            print("  마감 직전이라 신규 진입하지 않습니다.")
            return
        if not cfg.get('enabled', True):
            print("  !! strategy.json에서 비활성화됨 — 신규 진입 없음")
            return
        total_pnl = sum(t['pnl_pct'] for t in self.trade_log)
        if total_pnl <= risk.get('max_daily_loss_pct', -10.0):
            print(f"  !! 일일 손실 한도 도달 ({total_pnl:.2f}%) — 신규 진입 없음")
            return
        if self._open_slots(max_positions) <= 0:
            return

        only = cfg.get('only_tickers', [])
        if only:
            targets = {k: v for k, v in models.items() if k in only}
        else:
            max_targets = config.get('allocation', {}).get('scalping_max_volume_targets', max_positions)
            targets = self.select_targets(models, max_targets)

        for ticker, model_data in targets.items():
            if self._open_slots(max_positions) <= 0:
                break
            if (ticker in self.positions or ticker in self.unconfirmed
                    or ticker in cfg.get('disabled_tickers', [])):
                continue
            try:
                self._consider_entry(ticker, model_data, config, cfg, execute)
            except Exception as e:
                print(f"  {ticker} 신호 오류: {e}")

    def _open_slots(self, max_positions: int) -> int:
        return max_positions - len(set(self.positions) | set(self.unconfirmed))

    def _consider_entry(self, ticker: str, model_data: dict, config: dict, cfg: dict, execute: bool):
        signal = self.predict_entry(ticker, model_data)
        if signal is None or not signal['price'] > 0:
            return
        signal['tp'] = cfg.get('tp_override') or signal['tp']
        signal['sl'] = cfg.get('sl_override') or signal['sl']

        if ticker in cfg.get('forced_buy_tickers', []):
            print(f"\n  FORCED BUY: {ticker}")
            # step=2: 강제 매수 종목은 추가 매수하지 않는다
            self.enter_position(ticker, signal, self.step_quantity(signal['price'], config),
                                execute, ['FORCED'], step=2)
            return
        if not entries_allowed(self.paper_trading, cfg):
            print(f"  {ticker}: 검증되지 않은 신호라 실전 매수를 막음 (live_entry_approved)")
            return

        # 진입 조건 (ML + 룰 앙상블)
        min_prob = cfg.get('min_probability', 0.55)
        score, prob = signal['signal_score'], signal['buy_prob']
        ml_ok = signal['signal'] == 1 and prob >= min_prob
        rule_ok = score >= 2 and prob >= max(min_prob - 0.05, 0.50) and not signal['breakdown_risk']
        rule_strong = score == 3 and prob >= 0.50 and not signal['breakdown_risk']
        strategies = [name for key, name in (('s1', 'S1-Box'), ('s2', 'S2-EMA'), ('s3', 'S3-Liq'))
                      if signal[key]]
        if not (ml_ok or rule_ok or rule_strong):
            print(f"  {ticker}: prob={prob * 100:.1f}% rule={score} {' '.join(strategies)}")
            return

        tags = (['ML'] if ml_ok else []) + ([f'RULE({score})'] if rule_ok or rule_strong else [])
        tags += strategies
        print(f"\n  BUY SIGNAL: {ticker} [{' '.join(tags)}] {self._money(signal['price'])} "
              f"prob={prob * 100:.1f}% TP=+{signal['tp']}% SL=-{signal['sl']}%")
        self.enter_position(ticker, signal, self.step_quantity(signal['price'], config),
                            execute, tags)

    def run_single_cycle(self, models: dict):
        with self.exclusive():
            self.run_scalping_cycle(models, execute=True)
            self._save_checkpoint()
            self._warn_open_positions()

    def run_continuous(self, models: dict, duration_minutes: int = 120,
                       interval_seconds: int = 60, execute: bool = False):
        if not execute:
            return self._run_loop(models, duration_minutes, interval_seconds, execute)
        with self.exclusive():
            return self._run_loop(models, duration_minutes, interval_seconds, execute)

    def _run_loop(self, models: dict, duration_minutes: int, interval_seconds: int, execute: bool):
        """연속 실행. strategy.json은 매 사이클 다시 읽는다."""
        end_time = datetime.now() + timedelta(minutes=duration_minutes)
        print(f"\n  [{self.MARKET}] 연속 스캘핑 {duration_minutes}분 | "
              f"주문: {'실행' if execute else '시뮬레이션'} | 모델 {len(models)}개")
        interval = interval_seconds
        try:
            while datetime.now() < end_time:
                try:
                    config = load_strategy_config()
                    interval = config.get(self.CONFIG_KEY, {}).get('scan_interval_seconds',
                                                                   interval_seconds)
                    if is_holiday(self.MARKET, market_today(self.MARKET)):
                        print("  휴장일입니다. 종료합니다.")
                        break
                    if not is_open(self.MARKET):
                        if past_force_close(self.MARKET):
                            print("  장이 끝났습니다. 종료합니다.")
                            break
                        print("  개장 전입니다. 대기합니다.")
                    elif past_force_close(self.MARKET):
                        self.force_close_all('MARKET_CLOSE', execute)
                        break
                    elif config.get('risk', {}).get('stop_all_trading', False):
                        self.force_close_all('EMERGENCY', execute)
                        break
                    else:
                        self.run_scalping_cycle(models, execute=execute)
                except Exception:
                    # 여기서 죽으면 보유 포지션을 아무도 지켜보지 않는다
                    print("  사이클 오류, 다음 사이클에 계속합니다")
                    traceback.print_exc()
                time.sleep(interval)
        except KeyboardInterrupt:
            print("\n  사용자 중단 (Ctrl+C)")

        self._save_checkpoint()
        self._warn_open_positions()
        self.print_summary()
        self._save_daily_summary()
        notify_daily_summary(self.trade_log, self.positions, market=self.MARKET,
                             paper_trading=self.paper_trading)

    # ── 요약 ────────────────────────────────────────────────────────────

    def print_summary(self):
        print(f"\n{'=' * 70}\n  [{self.MARKET}] 거래 요약\n{'=' * 70}")
        if not self.trade_log:
            print("  청산된 거래 없음")
        else:
            wins = sum(t['pnl_pct'] > 0 for t in self.trade_log)
            total = sum(t['pnl_pct'] for t in self.trade_log)
            print(f"  거래 {len(self.trade_log)}건 | 승률 {wins / len(self.trade_log) * 100:.1f}% | "
                  f"손익률 합 {total:+.2f}% (수수료 제외)")
            for t in self.trade_log:
                print(f"    {t['ticker']:<8} {self._money(t['entry_price'])} → "
                      f"{self._money(t['exit_price'])} {t['pnl_pct']:+.2f}% {t['reason']}")
        for ticker, pos in self.positions.items():
            print(f"  미청산: {ticker} {pos['quantity']}주 @ {self._money(pos['entry_price'])}")

    def _save_daily_summary(self):
        os.makedirs(RESULTS_DIR, exist_ok=True)
        wins = sum(t['pnl_pct'] > 0 for t in self.trade_log)
        summary = {
            'date': f'{market_today(self.MARKET)}',
            'mode': 'paper' if self.paper_trading else 'live',
            'total_trades': len(self.trade_log),
            'open_positions': len(self.positions),
            'total_pnl_pct': round(sum(t['pnl_pct'] for t in self.trade_log), 2),
            'win_count': wins,
            'loss_count': len(self.trade_log) - wins,
            'trades': [{'ticker': t['ticker'], 'name': t.get('name', ''),
                        'pnl_pct': round(t['pnl_pct'], 2), 'reason': t['reason']}
                       for t in self.trade_log],
        }
        prefix = 'domestic_scalping' if self.DOMESTIC else 'scalping'
        path = os.path.join(RESULTS_DIR, f'{prefix}_summary_{market_today(self.MARKET):%Y%m%d}.json')
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
