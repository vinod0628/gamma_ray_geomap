import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
if SRC not in sys.path:
    sys.path.insert(0, SRC)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("GRS_SETTINGS_FILE", os.path.join(HERE, "_test_settings.ini"))

from utils import geo_env  # noqa: E402

geo_env.isolate()

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def demo_df():
    from gamma import survey
    return survey.make_demo_survey(n_lines=16, n_per_line=150, spacing=100, step=25, seed=1)
