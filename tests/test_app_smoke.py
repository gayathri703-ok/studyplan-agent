from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402


APP = Path(__file__).resolve().parent.parent / "app.py"


def fresh_app():
    return AppTest.from_file(str(APP), default_timeout=30).run()


def button(at, label):
    return next(b for b in at.button if b.label == label)


def test_app_starts_without_errors():
    at = fresh_app()
    assert not at.exception
    assert at.title[0].value == "StudyPlan Agent"


def test_generate_plan_for_normal_example():
    at = fresh_app()
    button(at, "Generate plan").click().run()
    assert not at.exception
    assert any("fits" in s.value for s in at.success)
    assert at.session_state["plan"]["status"] == "ok"


def test_impossible_example_shows_time_shortage():
    at = fresh_app()
    at.sidebar.selectbox[0].select("Impossible example (30h needed, 10h available)").run()
    button(at, "Generate plan").click().run()
    assert not at.exception
    plan = at.session_state["plan"]
    assert plan["status"] == "insufficient_time" and plan["extra_hours_needed"] == 20
    assert any("Time shortage" in w.value for w in at.warning)


def test_invalid_hours_show_error_not_crash():
    at = fresh_app()
    at.session_state["unavailable_text"] = "garbage"
    button(at, "Generate plan").click().run()
    assert not at.exception
    assert any("garbage" in e.value for e in at.error)


def test_agent_tab_without_api_key_shows_message(monkeypatch):
    for var in ("LLM_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    at = fresh_app()
    button(at, "Run agent").click().run()
    assert not at.exception
    assert any("not configured" in e.value for e in at.error)