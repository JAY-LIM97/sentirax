"""
토스증권 연결 확인 (조회만 하며 주문은 보내지 않는다)

토큰 → 계좌 목록 → 보유 주식 순서로 확인한다. PAPER_TRADING 설정과 관계없이 동작한다.

    python scripts/check_toss_connection.py
"""

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.toss_trading_api import TossAPIError, TossTradingAPI, load_credentials


def main() -> int:
    try:
        client_id, client_secret = load_credentials()
    except TossAPIError as e:
        print(f"❌ {e}")
        return 1
    print("✅ 키 파일 확인")

    # 토큰 발급과 계좌 선택. 실패 이유와 가린 계좌번호는 authenticate가 출력한다.
    api = TossTradingAPI(client_id, client_secret, account_seq=os.environ.get('TOSS_ACCOUNT_SEQ'))
    if not api.authenticate():
        return 1

    for label, holdings in (('미국', api.get_holdings()), ('국내', api.get_holdings_domestic())):
        if holdings is None:
            return 1
        print(f"✅ {label} 보유 주식 {len(holdings)}종목 (1주 미만 제외)")
        for symbol, qty in holdings.items():
            print(f"   {symbol}: {qty}주")
    print("\n연결 확인 완료. 주문은 보내지 않았습니다.")
    return 0


if __name__ == '__main__':
    sys.exit(main())
