from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_streamlit_app_renders_verified_demo() -> None:
    app_path = Path(__file__).resolve().parents[1] / "app.py"

    app = AppTest.from_file(app_path, default_timeout=30).run()

    assert not app.exception
    rendered = "\n".join(item.value for item in app.markdown)
    assert "PulseML" in rendered
    assert "Synthetic demonstration" in "\n".join(item.value for item in app.info)
    assert "Known limitations" in rendered
    assert len(app.metric) == 5
