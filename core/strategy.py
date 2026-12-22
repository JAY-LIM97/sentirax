"""config/strategy.json 로드 (봇이 매 사이클 다시 읽는다)"""

import json
import os
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(PROJECT_ROOT, 'config', 'strategy.json')

_last_good = None


def load_strategy_config() -> dict:
    """설정을 읽는다. 편집 중이라 깨져 있으면 마지막으로 읽은 정상 설정을 쓴다."""
    global _last_good
    try:
        with open(CONFIG_PATH, encoding='utf-8') as f:
            _last_good = json.load(f)
    except (OSError, ValueError) as e:
        if _last_good is None:
            raise
        print(f"  ⚠️  strategy.json 읽기 실패, 이전 설정 사용: {e}")
    return _last_good


def model_age_days(model_data: dict) -> float:
    trained = datetime.strptime(model_data['train_date'], '%Y-%m-%d %H:%M:%S')
    return (datetime.now() - trained).total_seconds() / 86400


def entries_allowed(paper_trading: bool, section: dict) -> bool:
    """실전에서는 신호를 검증하고 live_entry_approved를 켠 전략만 새로 산다. 청산은 막지 않는다."""
    return paper_trading or section.get('live_entry_approved') is True
