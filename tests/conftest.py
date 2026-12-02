import json
import shutil
from pathlib import Path

import pytest

from pta.core import config, db

FIX = Path(__file__).parent / "fixtures"
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def env(tmp_path, monkeypatch):
    """Isolated data/artifact dirs with the CPI fixture pre-cached."""
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "ARTIFACT_DIR", tmp_path / "artifacts")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "data" / "app.sqlite")
    (tmp_path / "data" / "datasets").mkdir(parents=True)
    shutil.copy(FIX / "cpi_u.json", tmp_path / "data" / "datasets" / "cpi_u.json")
    return tmp_path


@pytest.fixture()
def con(env):
    from pta import rights
    c = db.connect()
    rights.sync(c)
    return c


@pytest.fixture()
def cpi():
    return json.loads((FIX / "cpi_u.json").read_text())["series"]


@pytest.fixture()
def sample_plan():
    return json.loads((ROOT / "ops.sample" / "plans" / "s001-cpi-100-dollars.json").read_text())


@pytest.fixture(scope="session")
def rendered(tmp_path_factory):
    """Render and review the sample short once for the whole run; each test gets its own copy."""
    import shutil
    from pathlib import Path
    from pta import rights
    from pta.core import config
    base = tmp_path_factory.mktemp("rendered")
    mp = pytest.MonkeyPatch()
    mp.setattr(config, "DATA_DIR", base / "data")
    mp.setattr(config, "ARTIFACT_DIR", base / "artifacts")
    mp.setattr(config, "DB_PATH", base / "data" / "app.sqlite")
    (base / "data" / "datasets").mkdir(parents=True)
    root = Path(__file__).parent
    from pta.adapters.tts_kokoro import FakeTTS
    from pta.agents import producer, reviewer
    shutil.copy(root / "fixtures" / "cpi_u.json", base / "data" / "datasets" / "cpi_u.json")
    c = db.connect()
    rights.sync(c)
    producer.produce(root.parent / "ops.sample" / "plans" / "s001-cpi-100-dollars.json", c, tts=FakeTTS(), workers=4)
    assert reviewer.review("s001-cpi-100-dollars", c)["verdict"] == "PASS"
    c.close()
    mp.undo()
    return base / "artifacts"


# One render of the sample video costs over a minute, and whichever test asks first pays for it.
# Every test that needs a render is therefore "slow": the commit hook skips it, CI runs it.
_RENDER_FIXTURES = {"rendered", "rendered_with_thumb"}


def pytest_collection_modifyitems(items):
    for item in items:
        if _RENDER_FIXTURES & set(getattr(item, "fixturenames", ())):
            item.add_marker(pytest.mark.slow)


@pytest.fixture(autouse=True)
def no_reconcile_wait(monkeypatch):
    """The publisher re-reads YouTube with waits after an upload; tests must not really sleep."""
    from pta.agents import publisher
    monkeypatch.setattr(publisher, "_sleep", lambda s: None)
