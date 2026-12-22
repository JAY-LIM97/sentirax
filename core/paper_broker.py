"""
로컬 모의 계좌

토스증권 Open API에는 모의투자 서버가 없어서 현금과 보유수량을 파일로 흉내 낸다.

⚠️ 실제보다 낙관적이다. 모든 지정가 주문이 요청 가격에 즉시 전량 체결된다고 가정한다.
   호가 공백, 미체결, 부분 체결, 슬리피지, 시세 지연, 환전 비용, 증권사 거부가 없다.
   따라서 모의 수익은 실전 수익의 상한에 가깝게 봐야 한다.
"""

import os
import time
from decimal import ROUND_DOWN, Decimal
from typing import Dict, Optional

from core.price_rules import krw_price, usd_price
from core.state import file_lock, read_json, state_path, write_json

# 편도 비용 (비율)
US_FEE = Decimal('0.001')
KR_FEE = Decimal('0.00015')
KR_SELL_TAX = Decimal('0.002')

DEFAULT_CASH = {'US': '200000', 'KR': '30000000'}
_KEEP_ORDERS = 500


class PaperBroker:
    paper_trading = True

    def __init__(self):
        self._path = state_path('paper_account.json')
        with file_lock(self._path):
            if read_json(self._path) is None:
                write_json(self._path, {
                    'cash': {'US': os.environ.get('PAPER_CASH_USD') or DEFAULT_CASH['US'],
                             'KR': os.environ.get('PAPER_CASH_KRW') or DEFAULT_CASH['KR']},
                    'holdings': {'US': {}, 'KR': {}},
                    'last_price': {'US': {}, 'KR': {}},
                    'orders': {},
                    'next_order': 1,
                })
        print(f"✅ 모의 계좌 사용 (실제 주문 없음): {self._path}")

    def authenticate(self) -> bool:
        return True

    def _read(self) -> Optional[dict]:
        try:
            with file_lock(self._path):
                state = read_json(self._path)
        except (OSError, ValueError) as e:
            print(f"  ⚠️  모의 계좌 파일을 읽을 수 없습니다: {e}")
            return None
        return state

    # ── 조회 ────────────────────────────────────────────────────────────

    def _holdings(self, market: str) -> Optional[Dict[str, int]]:
        state = self._read()
        return None if state is None else dict(state['holdings'][market])

    def get_holdings(self) -> Optional[Dict[str, int]]:
        return self._holdings('US')

    def get_holdings_domestic(self) -> Optional[Dict[str, int]]:
        return self._holdings('KR')

    def get_holding_qty(self, ticker: str) -> int:
        holdings = self.get_holdings()
        return -1 if holdings is None else holdings.get(ticker, 0)

    def get_holding_qty_domestic(self, ticker: str) -> int:
        holdings = self.get_holdings_domestic()
        return -1 if holdings is None else holdings.get(ticker, 0)

    def _summary(self, market: str, currency: str) -> Optional[Dict[str, float]]:
        """보유 주식은 마지막 모의 체결가로 평가한다 (실시간 시세가 아님)."""
        state = self._read()
        if state is None:
            return None
        cash = Decimal(state['cash'][market])
        stocks = sum(qty * Decimal(state['last_price'][market][ticker])
                     for ticker, qty in state['holdings'][market].items())
        return {f'total_{currency}': float(cash + stocks), f'available_{currency}': float(cash)}

    def get_account_summary(self) -> Optional[Dict[str, float]]:
        return self._summary('US', 'usd')

    def get_account_summary_domestic(self) -> Optional[Dict[str, float]]:
        return self._summary('KR', 'krw')

    # ── 주문 ────────────────────────────────────────────────────────────

    def order_buy(self, ticker: str, quantity: int, price: float = 0) -> Optional[dict]:
        return self._order('US', 'BUY', ticker, quantity, usd_price(price))

    def order_sell(self, ticker: str, quantity: int, price: float = 0) -> Optional[dict]:
        return self._order('US', 'SELL', ticker, quantity, usd_price(price))

    def order_buy_domestic(self, ticker: str, quantity: int, price: float = 0) -> Optional[dict]:
        return self._order('KR', 'BUY', ticker, quantity, Decimal(krw_price(price)))

    def order_sell_domestic(self, ticker: str, quantity: int, price: float = 0) -> Optional[dict]:
        return self._order('KR', 'SELL', ticker, quantity, Decimal(krw_price(price)))

    def _order(self, market: str, side: str, ticker: str, quantity: int, price: Decimal):
        if quantity <= 0 or quantity != int(quantity) or price <= 0:
            print(f"❌ [모의] 잘못된 주문: {side} {ticker} 수량={quantity} 가격={price}")
            return None
        quantity = int(quantity)
        amount = price * quantity
        unit = Decimal('1') if market == 'KR' else Decimal('0.0001')
        fee = (amount * (KR_FEE if market == 'KR' else US_FEE)).quantize(unit, ROUND_DOWN)
        if market == 'KR' and side == 'SELL':
            fee += (amount * KR_SELL_TAX).quantize(unit, ROUND_DOWN)

        try:
            with file_lock(self._path):
                state = read_json(self._path)
                if state is None:
                    raise ValueError("파일이 없습니다")
                cash = Decimal(state['cash'][market])
                held = state['holdings'][market].get(ticker, 0)
                if side == 'BUY' and amount + fee > cash:
                    print(f"❌ [모의] {ticker} 매수 거부: 현금 부족")
                    return None
                if side == 'SELL' and quantity > held:
                    print(f"❌ [모의] {ticker} 매도 거부: 보유 {held}주")
                    return None

                sign = 1 if side == 'BUY' else -1
                state['cash'][market] = str(cash - sign * amount - fee)
                state['holdings'][market][ticker] = held + sign * quantity
                if state['holdings'][market][ticker] == 0:
                    del state['holdings'][market][ticker]
                state['last_price'][market][ticker] = str(price)

                number = f"paper-{state['next_order']}"
                state['next_order'] += 1
                state['orders'][number] = {'side': side, 'ticker': ticker, 'market': market,
                                           'qty': quantity, 'price': str(price), 'fee': str(fee),
                                           'time': time.time()}
                for old in list(state['orders'])[:-_KEEP_ORDERS]:
                    del state['orders'][old]
                write_json(self._path, state)
        except (OSError, ValueError) as e:
            print(f"❌ [모의] {ticker} 주문 실패, 계좌 파일 오류: {e}")
            return None

        print(f"📝 [모의] {side} {ticker} {quantity}주 @ {price} (비용 {fee})")
        return {'output': {'ODNO': number}}

    def get_order_fill(self, order_no: str, domestic: bool = False) -> Optional[dict]:
        order = ((self._read() or {}).get('orders') or {}).get(order_no)
        if order is None:
            return None
        return {'filled_qty': order['qty'], 'avg_price': float(order['price']), 'final': True}

    def find_order(self, side: str, ticker: str, qty: int, price: float, sent_at: float,
                   domestic: bool = False):
        """주문 dict / False(없음) / None(파일을 읽을 수 없음)"""
        state = self._read()
        if state is None:
            return None
        for number, o in reversed(list(state['orders'].items())):
            if (o['side'], o['ticker'], o['qty']) == (side, ticker, qty) and o['time'] >= sent_at:
                return {'output': {'ODNO': number}}
        return False

    def cancel_order(self, order: dict, ticker: str, qty: int, price: float,
                     domestic: bool = False) -> bool:
        """모의 주문은 즉시 전량 체결되므로 취소할 것이 없다."""
        return False
