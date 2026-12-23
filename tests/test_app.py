"""Automated Streamlit checks using the built-in AppTest (no extra libraries).

Run from the project root:
    python tests/test_app.py
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

APP = ROOT / "app" / "streamlit_app.py"


def fresh() -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=90)
    at.run()
    return at


def widget(at: AppTest, kind: str, key: str):
    return next(w for w in getattr(at, kind) if w.key == key)


def rerun(at: AppTest, kind: str, key: str, value) -> None:
    widget(at, kind, key).set_value(value)
    at.run()


def texts(at: AppTest, kind: str) -> list[str]:
    return [str(element.value) for element in getattr(at, kind)]


def all_text(at: AppTest) -> str:
    return "\n".join(texts(at, "markdown") + texts(at, "caption") + texts(at, "error") + texts(at, "warning"))


def test_valid_input() -> None:
    at = fresh()
    assert not at.exception, "valid input raised an exception"
    assert len(at.metric) >= 1, "no risk score metric rendered"
    assert "risk" in all_text(at).lower(), "risk-score wording missing"


def test_missing_field() -> None:
    at = fresh()
    rerun(at, "selectbox", "sel_AIRLINE", "Other...")
    rerun(at, "text_input", "custom_AIRLINE", "")
    assert any("required" in m.lower() for m in texts(at, "error")), (
        "empty custom category did not show a friendly required-field error"
    )
    assert not at.exception


def test_unknown_category() -> None:
    at = fresh()
    rerun(at, "selectbox", "sel_AIRLINE", "Other...")
    rerun(at, "text_input", "custom_AIRLINE", "ZZ")
    assert any("Unknown category" in m for m in texts(at, "warning")), (
        "unknown category did not show a friendly warning"
    )
    assert not at.exception


def test_same_airport() -> None:
    at = fresh()
    origin = widget(at, "selectbox", "sel_ORIGIN_AIRPORT").value
    rerun(at, "selectbox", "sel_DESTINATION_AIRPORT", origin)
    assert any("different airports" in m for m in texts(at, "error")), (
        "same origin and destination did not show a friendly error"
    )
    assert not at.exception


def test_late_evening_warning() -> None:
    at = fresh()
    rerun(at, "time_input", "departure", dt.time(22, 30))
    rerun(at, "time_input", "arrival", dt.time(23, 45))
    assert any("accumulates" in m for m in texts(at, "warning")), (
        "late-evening delay-accumulation warning did not appear"
    )
    assert not at.exception


def test_shap_section_renders() -> None:
    at = fresh()
    body = all_text(at)
    assert "Raises the risk score" in body, "SHAP 'raises' section missing"
    assert "Lowers the risk score" in body, "SHAP 'lowers' section missing"
    assert not at.exception


def test_grouped_factor_wording() -> None:
    at = fresh()
    body = all_text(at)
    assert "departure at " in body or "departure time of day" in body, (
        "departure time was not shown as one staff-facing factor"
    )
    assert any(label in body for label in ("airline:", "origin airport:", "destination airport:")), (
        "categorical factors must show their value, not just the feature name"
    )
    assert len(at.expander) >= 1, "Technical details expander is missing"
    assert not at.exception


def test_year_warning() -> None:
    at = fresh()
    at.query_params["year"] = "2026"
    at.run()
    body = " ".join(texts(at, "warning"))
    assert "outside the training window" in body, "out-of-range year warning missing"
    assert "extrapolation" in body, "extrapolation wording missing"
    assert not at.exception


def main() -> None:
    checks = [
        ("valid input", test_valid_input),
        ("missing field", test_missing_field),
        ("unknown category", test_unknown_category),
        ("same origin and destination", test_same_airport),
        ("late-evening warning", test_late_evening_warning),
        ("SHAP section renders", test_shap_section_renders),
        ("grouped factor wording", test_grouped_factor_wording),
        ("out-of-range year warning", test_year_warning),
    ]
    for name, check in checks:
        check()
        print(f"[PASS] {name}")
    print(f"\n{len(checks)}/{len(checks)} app checks passed")


if __name__ == "__main__":
    main()
