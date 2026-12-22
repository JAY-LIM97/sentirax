"""
주문 → 체결 확인 → 미체결 취소까지 한 번에 처리

접수됐다고 체결된 것은 아니다. 봇은 여기서 돌려주는 filled_qty만 보유로 기록해야 한다.
"""

import time
from dataclasses import dataclass
from typing import Optional

FILL_TIMEOUT_SECONDS = 30
POLL_SECONDS = 2
NOT_FOUND_GRACE_SECONDS = 300   # 재시도(2분)와 목록 반영 지연을 넘긴 뒤에야 '없음'을 믿는다


class OrderStatusUnknown(Exception):
    """주문을 보냈지만 접수 여부를 끝내 알 수 없음 (거부와 다르다)"""

    def __init__(self, ticker: str, side: str, detail: str = ''):
        super().__init__(f"{side} {ticker} 주문 결과 미확인 {detail}".strip())
        self.ticker = ticker
        self.side = side
        self.interrupted = False   # 전송 중 Ctrl+C


@dataclass
class ExecutionResult:
    # filled   : 전량 체결
    # partial  : 일부만 체결, 나머지는 취소됨
    # unfilled : 체결 없이 취소됨
    # rejected : 증권사가 거부 (또는 보내지 않음)
    # unknown  : 주문이 살아 있을 수 있음. 같은 종목에 새 주문을 내면 안 된다.
    status: str
    filled_qty: int = 0
    avg_price: float = 0.0
    order: Optional[dict] = None
    interrupted: bool = False   # 대기 중 Ctrl+C. 결과를 기록한 뒤 중단할 것.


def _query_fill(api, order: dict, price: float, domestic: bool) -> Optional[dict]:
    """체결 조회. 실패하면 None."""
    try:
        fill = api.get_order_fill(order['output']['ODNO'], domestic=domestic)
    except Exception as e:
        print(f"    ⚠️  체결 조회 오류: {e}")
        return None
    if fill is None:
        return None
    qty = int(fill['filled_qty'])
    return {
        'qty': qty,
        'price': float(fill.get('avg_price') or price) if qty else 0.0,
        'final': bool(fill.get('final')),
    }


def _settled(order: dict, fill: dict, qty: int, interrupted: bool = False) -> ExecutionResult:
    if fill['qty'] >= qty:
        status = 'filled'
    else:
        status = 'partial' if fill['qty'] > 0 else 'unfilled'
    return ExecutionResult(status, fill['qty'], fill['price'], order, interrupted)


def cancel_and_settle(api, order: dict, side: str, ticker: str, qty: int, price: float,
                      domestic: bool = False, known: Optional[dict] = None,
                      interrupted: bool = False) -> ExecutionResult:
    """남은 수량을 취소하고 최종 체결량을 확정한다. 확정하지 못하면 unknown."""
    try:
        try:
            cancelled = bool(api.cancel_order(order, ticker, qty, price, domestic=domestic))
        except Exception as e:
            print(f"    ⚠️  {side} {ticker} 취소 오류: {e}")
            cancelled = False
        # 취소 요청과 체결이 엇갈릴 수 있으므로 반드시 다시 조회한다
        fill = _query_fill(api, order, price, domestic)
    except KeyboardInterrupt:
        cancelled, fill, interrupted = False, None, True
    if fill and (cancelled or fill['final'] or fill['qty'] >= qty):
        return _settled(order, fill, qty, interrupted)

    fill = fill or known or {'qty': 0, 'price': 0.0}
    print(f"    ⚠️  {side} {ticker} 주문 상태 미확인 — 증권사 앱에서 확인 필요")
    return ExecutionResult('unknown', fill['qty'], fill['price'], order, interrupted)


def execute_order(api, side: str, ticker: str, qty: int, price: float,
                  domestic: bool = False) -> ExecutionResult:
    """지정가 주문을 내고 실제 체결 결과를 돌려준다."""
    if qty <= 0 or price <= 0:
        return ExecutionResult('rejected')

    method = f"order_{side.lower()}" + ('_domestic' if domestic else '')
    try:
        order = getattr(api, method)(ticker, qty, price=price)
    except OrderStatusUnknown as e:
        print(f"    ⚠️  {e} — 증권사 앱에서 확인 필요")
        return ExecutionResult('unknown', interrupted=e.interrupted)
    if not order:
        return ExecutionResult('rejected')

    deadline = time.monotonic() + FILL_TIMEOUT_SECONDS
    last = None
    interrupted = False
    try:
        while True:
            fill = _query_fill(api, order, price, domestic)
            if fill:
                last = fill
                if fill['qty'] >= qty or fill['final']:
                    return _settled(order, fill, qty)
            if time.monotonic() >= deadline:
                break
            time.sleep(POLL_SECONDS)
    except KeyboardInterrupt:
        # 살아 있는 주문을 남기고 종료하지 않는다
        interrupted = True

    return cancel_and_settle(api, order, side, ticker, qty, price, domestic, last, interrupted)


def pending_order(side: str, qty: int, price: float) -> dict:
    """보내기 전에 저장해 둘 기록. 전송 중에 죽어도 이것으로 주문을 찾는다."""
    return {'side': side, 'order': None, 'qty': qty, 'price': float(price), 'sent_at': time.time()}


def settle_pending(api, ticker: str, pending: dict, domestic: bool = False) -> ExecutionResult:
    """
    결과를 모르는 주문을 확정한다. 주문번호가 없으면 증권사 주문 목록에서 찾는다.
    접수되지 않은 것이 확실하면 unfilled, 아직 모르면 unknown.
    """
    if pending['order'] is None:
        found = api.find_order(pending['side'], ticker, pending['qty'], pending['price'],
                               pending['sent_at'], domestic=domestic)
        if found is False and time.time() - pending['sent_at'] > NOT_FOUND_GRACE_SECONDS:
            return ExecutionResult('unfilled')
        if not found:
            return ExecutionResult('unknown')
        pending['order'] = found
    return cancel_and_settle(api, pending['order'], pending['side'], ticker, pending['qty'],
                             pending['price'], domestic=domestic)
