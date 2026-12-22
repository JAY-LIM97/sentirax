"""매수 수량 계산"""

from typing import Optional


def account_balance(summary: Optional[dict], currency: str) -> Optional[dict]:
    """api 계좌 요약 → {'total', 'available'}. 조회 실패면 None."""
    if not summary:
        return None
    return {'total': float(summary[f'total_{currency}']),
            'available': float(summary[f'available_{currency}'])}


def affordable_quantity(balance: Optional[dict], share: float, price: float,
                        cash_buffer: float) -> int:
    """
    총자산 × share 예산으로 살 수 있는 정수 수량.

    잔고를 모르거나 1주도 못 사면 0이다. 설정 파일의 잔고로 대신 계산하지 않는다.
    """
    if not balance or price <= 0:
        return 0
    spendable = balance['available'] - balance['total'] * cash_buffer
    budget = min(balance['total'] * share, spendable)
    return max(0, int(budget / price))
