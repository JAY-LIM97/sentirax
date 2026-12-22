"""
주문 가격 규칙 (국내 호가 단위 / 미국 소수 자릿수)

매수·매도 모두 내림한다. 매수는 요청 가격을 넘지 않고, 매도는 체결되기 쉬운 쪽이다.
"""

from decimal import ROUND_DOWN, Decimal

_KRW_TICKS = ((2_000, 1), (5_000, 5), (20_000, 10), (50_000, 50), (200_000, 100), (500_000, 500))


def krw_price(price: float) -> int:
    value = int(price)
    tick = next((t for limit, t in _KRW_TICKS if value < limit), 1_000)
    return value - value % tick


def usd_price(price: float) -> Decimal:
    value = Decimal(str(float(price)))
    unit = Decimal('0.01') if value >= 1 else Decimal('0.0001')
    return value.quantize(unit, rounding=ROUND_DOWN)
