"""
여러 봇 프로세스가 함께 쓰는 로컬 상태 파일 (토큰, 모의 계좌, 체크포인트)

기본 위치는 저장소의 state/ (git 제외). SENTIRAX_STATE_DIR로 바꿀 수 있다.
"""

import json
import os
import time
from contextlib import contextmanager
from typing import Any, Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if os.name == 'nt':
    import msvcrt

    def _try_lock(f):
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)

    def _unlock(f):
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _try_lock(f):
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(f):
        fcntl.flock(f, fcntl.LOCK_UN)


def state_path(name: str) -> str:
    folder = os.environ.get('SENTIRAX_STATE_DIR') or os.path.join(PROJECT_ROOT, 'state')
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, name)


@contextmanager
def file_lock(path: str, timeout: float = 60):
    """프로세스 간 잠금. 프로세스가 죽으면 OS가 풀어 준다."""
    with open(path + '.lock', 'a+b') as f:
        deadline = time.monotonic() + timeout
        while True:
            try:
                _try_lock(f)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"잠금 대기 시간 초과: {path}")
                time.sleep(0.05)
        try:
            yield
        finally:
            _unlock(f)


def read_json(path: str) -> Optional[Any]:
    """파일이 없으면 None. 내용이 깨졌으면 ValueError."""
    try:
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def write_json(path: str, data: Any):
    """중간에 꺼져도 반쯤 쓴 파일이 남지 않게 교체한다."""
    temp = f'{path}.{os.getpid()}.tmp'
    with open(temp, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)
