"""
미국 스윙 모델 전체 재학습

학습과 평가는 core/model_manager.py의 SwingModelRetrainer가 한다.
"""

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.model_manager import SwingModelRetrainer

if __name__ == '__main__':
    SwingModelRetrainer().retrain_all()
