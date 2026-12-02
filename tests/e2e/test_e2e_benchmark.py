import pytest


@pytest.mark.e2e
def test_migrated_app_imports():
    from web.app import app

    assert app.title == "LLMTrust"
