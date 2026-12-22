"""스윙 봇 공통 주문 처리: 보유분 전량 매도 후 신규 매수"""

from typing import List, Sequence, Tuple

from core.market_hours import is_open
from core.order_execution import execute_order, pending_order, settle_pending
from core.sizing import account_balance, affordable_quantity
from core.slack_notifier import send_slack_message
from core.state import file_lock, read_json, state_path, write_json


def run_swing_orders(api, market: str, sells: List[Tuple[str, float]],
                     buys: List[Tuple[str, float, float]], universe: Sequence[str],
                     max_positions: int, cash_buffer: float) -> list:
    """
    sells: [(종목, 가격)] — 보유 수량 전부를 판다. 개인 보유분도 구분하지 않는다.
    buys : [(종목, 가격, 총자산 대비 비중)] — 앞에서부터, 이미 보유한 종목은 건너뛴다.
    max_positions는 universe 안에서 보유한 종목 수로 센다.

    Returns: [(side, 종목, ExecutionResult)]
    """
    if not is_open(market):
        print("\n  장이 열려 있지 않아 주문하지 않습니다.")
        return []
    path = state_path(f"swing_{market}_{'paper' if api.paper_trading else 'live'}.json")
    try:
        with file_lock(path + '.run', timeout=0):
            return _run(api, market, sells, buys, universe, max_positions, cash_buffer, path)
    except TimeoutError:
        print(f"\n  ❌ [{market}] 스윙 봇이 이미 실행 중입니다. 주문하지 않습니다.")
        return []


def _run(api, market, sells, buys, universe, max_positions, cash_buffer, path) -> list:
    domestic = market == 'KR'

    def alert(text):
        print(f"  ⚠️  {text}")
        send_slack_message(f"⚠️ *[{market}]* {text}")

    # 지난 실행에서 결과를 모르던 주문부터 확정한다
    pending = read_json(path) or {}
    for ticker, p in list(pending.items()):
        result = settle_pending(api, ticker, p, domestic=domestic)
        if result.status == 'unknown':
            alert(f"스윙 {p['side']} {ticker} {p['qty']}주 주문이 아직 미확인입니다. 증권사 앱에서 "
                  f"확인하세요. 이 종목은 주문하지 않습니다.")
        else:
            del pending[ticker]
        write_json(path, pending)
        if result.interrupted:
            raise KeyboardInterrupt

    holdings = api.get_holdings_domestic() if domestic else api.get_holdings()
    if holdings is None:
        print("\n  ❌ 보유주식 조회 실패 — 이번 실행에서는 주문하지 않습니다.")
        return []

    results = []
    # 시세가 NaN이면 비교가 거짓이라 걸러진다
    sells = [s for s in sells if s[1] > 0 and s[0] not in pending]
    buys = [b for b in buys if b[1] > 0 and b[0] not in pending]

    def send(side, ticker, qty, price):
        print(f"\n  ORDER {side}: {ticker} {qty}주 @ {price:,.2f}")
        pending[ticker] = pending_order(side, qty, price)
        write_json(path, pending)       # 전송 중에 죽어도 다음 실행이 알 수 있게
        result = execute_order(api, side, ticker, qty, price, domestic=domestic)
        if result.status == 'unknown':
            pending[ticker]['order'] = result.order
        else:
            del pending[ticker]
        write_json(path, pending)
        results.append((side, ticker, result))
        print(f"  -> {result.status} ({result.filled_qty}/{qty}주)")
        if result.status == 'unknown':
            alert(f"스윙 {side} {ticker} {qty}주 주문 결과 미확인. 증권사 앱에서 확인하세요.")
        if result.interrupted:
            raise KeyboardInterrupt
        return result

    # 매도가 확인된 종목만 자리에서 뺀다
    occupied = {t for t in universe if holdings.get(t, 0) > 0} | set(pending)
    for ticker, price in sells:
        qty = holdings.get(ticker, 0)
        if qty <= 0:
            continue
        if send('SELL', ticker, qty, price).status == 'filled':
            occupied.discard(ticker)

    for ticker, price, share in buys:
        if len(occupied) >= max_positions:
            print(f"\n  최대 보유 종목 수({max_positions}) 도달 — 매수 종료")
            break
        if holdings.get(ticker, 0) > 0:
            print(f"  {ticker}: 이미 보유 중 — 추가 매수 없음")
            continue
        summary = api.get_account_summary_domestic() if domestic else api.get_account_summary()
        balance = account_balance(summary, 'krw' if domestic else 'usd')
        if balance is None:
            print("  ❌ 잔고 조회 실패 — 매수 중단")
            break
        qty = affordable_quantity(balance, share, price, cash_buffer)
        if qty == 0:
            print(f"  {ticker}: 예산으로 1주도 살 수 없음 — 건너뜀")
            continue
        result = send('BUY', ticker, qty, price)
        if result.filled_qty > 0 or result.status == 'unknown':
            occupied.add(ticker)
    return results
