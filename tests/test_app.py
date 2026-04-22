import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import main


def test_predict_tumor_with_sample_image():
    sample = ROOT / 'Te-gl_0015.jpg'
    assert sample.exists(), 'sample image should exist'
    result, confidence = main.predict_tumor(str(sample))
    assert isinstance(result, str)
    assert 0.0 <= confidence <= 1.0


def test_upload_folder_exists():
    assert os.path.isdir(main.app.config['UPLOAD_FOLDER'])
