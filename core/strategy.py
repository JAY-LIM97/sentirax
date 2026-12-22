"""config/strategy.json 로드 (봇이 매 사이클 다시 읽는다)"""

import json
import os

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
