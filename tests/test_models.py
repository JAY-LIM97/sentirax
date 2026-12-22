import pickle
import warnings
from pathlib import Path

import pytest

MODELS = sorted((Path(__file__).resolve().parent.parent / 'models').glob('*.pkl'))


@pytest.mark.parametrize('path', MODELS, ids=lambda p: p.name)
def test_saved_model_loads_with_installed_library(path):
    """모델을 만든 scikit-learn 버전과 다르면 경고나 오류가 난다."""
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        with path.open('rb') as f:
            pickle.load(f)
