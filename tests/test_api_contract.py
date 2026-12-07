import pytest
from fastapi import HTTPException
from pydantic import ValidationError
from api import main


def record(**changes):
    data = dict(cc_num="synthetic-id", amt=1, merchant="example", category="sample",
                merch_lat=1, merch_long=1, lat=1, long=1)
    return main.Transaction(**{**data, **changes})


def test_same_instant_has_same_features():
    local = record(ts="2026-01-02T02:00:00+05:30").to_txn()
    utc = record(ts="2026-01-01T20:30:00Z").to_txn()
    assert local == utc
    assert local["hour"] == 20


@pytest.mark.parametrize("fields", [
    {"ts": "2026-01-02T10:00:00"}, {"lat": 91}, {"merch_long": -181},
    {"amt": float("inf")}, {"merchant": " "}, {"city_pop": -1},
])
def test_invalid_input(fields):
    with pytest.raises(ValidationError):
        record(**fields)


def test_missing_model_returns_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "_agent", None)
    monkeypatch.setattr(main, "MODEL_PATH", str(tmp_path / "unavailable.pkl"))
    with pytest.raises(HTTPException) as error:
        main.decide(record())
    assert error.value.status_code == 503
    assert str(tmp_path) not in error.value.detail
