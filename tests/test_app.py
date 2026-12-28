"""Opens the app on the demo data and runs searches in both modes. Needs app/demo_data/."""
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app"
DEMO = pd.read_parquet(APP / "demo_data" / "payload.parquet").set_index("company_name")
SEED = DEMO[DEMO["f_activity"].str.contains("software for hospitals")].iloc[0]


@pytest.fixture
def app(monkeypatch):
    for key in ("OPENROUTER_API_KEY", "FIRECRAWL_API_KEY", "FINDYMAIL_API_KEY"):
        monkeypatch.setenv(key, "")          # no paid service is called
    at = AppTest.from_file(str(APP / "app.py"), default_timeout=300).run()
    assert not at.exception and not at.error
    return at


def lookalike(app):
    app.text_area(key="raw_list").set_value(SEED["domain"])
    app.button(key="go_lookalike").click().run()
    assert not app.exception
    return app.dataframe[0].value


def discover(app, prompt):
    radio = app.radio(key="mode_radio")
    radio.set_value(radio.options[1]).run()
    app.text_area(key="discover_prompt").set_value(prompt)
    app.button(key="go_discover").click().run()
    assert not app.exception
    return app.dataframe[0].value


def test_demo_size():
    assert len(DEMO) == 600 and DEMO.index.is_unique and DEMO["domain"].is_unique


def test_lookalike_finds_the_same_business(app):
    top = lookalike(app)["Company"].head(2)
    assert all("software for hospitals" in DEMO.loc[c, "f_activity"] for c in top)


def test_country_filter_is_strict(app):
    lookalike(app)
    app.multiselect(key="f_country").set_value(["DE"]).run()
    assert set(app.dataframe[0].value["Country"]) == {"DE"}


def test_discover_from_a_prompt(app):
    top = discover(app, "Refrigerated transport and logistics for food in Germany")
    print(top.to_string())
    assert set(top["Country"]) == {"DE"}
    assert set(DEMO.loc[top["Company"].head(3), "nace_section"]) & {"H"}
