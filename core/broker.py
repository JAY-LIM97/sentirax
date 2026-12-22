"""
증권사 선택

기본은 항상 모의 계좌. PAPER_TRADING=false일 때만 토스증권 실계좌로 주문한다.
"""

import os

from core.paper_broker import PaperBroker
from core.toss_trading_api import TossTradingAPI, load_credentials


def is_paper_trading() -> bool:
    return os.environ.get('PAPER_TRADING', '').strip().lower() != 'false'


def create_broker():
    """실계좌 연결에 실패하면 모의로 바꾸지 않고 멈춘다."""
    if is_paper_trading():
        return PaperBroker()

    print("🚨 실전 모드: 토스증권 실계좌로 실제 주문이 나갑니다 (PAPER_TRADING=false)")
    api = TossTradingAPI(*load_credentials(), account_seq=os.environ.get('TOSS_ACCOUNT_SEQ'))
    if not api.authenticate():
        raise RuntimeError("토스증권 연결 실패로 중단합니다.")
    return api


def confirm_orders() -> bool:
    """대화형 실행 전 확인. 실전은 '실전'을 정확히 입력해야 한다."""
    if is_paper_trading():
        return input("모의 주문을 실행할까요? (yes/no): ").strip().lower() == 'yes'
    print("🚨 PAPER_TRADING=false — 실제 돈으로 주문합니다.")
    print("   스윙 봇은 매도 신호가 나오면 같은 계좌의 개인 보유분까지 전량 매도합니다.")
    return input("계속하려면 '실전'을 입력하세요: ").strip() == '실전'
