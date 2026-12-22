"""콘솔 출력 인코딩"""

import sys


def use_utf8_console():
    """
    한글 Windows 콘솔(cp949)에서 이모지를 출력하다 죽지 않게 한다.

    sys.stdout을 새 TextIOWrapper로 바꾸면 여러 모듈이 겹쳐 감쌀 때 앞선 wrapper가
    정리되면서 출력이 닫힌다. 그래서 기존 스트림의 설정만 바꾼다.
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='replace')
