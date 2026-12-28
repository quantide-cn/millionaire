"""The witness recording must survive a broken decoder, restarts and missing responses."""

import datetime as dt
import json
import sqlite3
from contextlib import closing
from unittest.mock import Mock

import polars as pl
import pytest

from quantide.providers.workshop import QuoteError
from scripts import quote_tape as tape
from tests.unit.quantide.service.test_quote_auction import OPEN, _packet
from tests.unit.quantide.service.test_quote_workshop import DATE, SYMBOLS, _time
from tests.unit.quantide.service.test_source_harness import PLAN


def test_tape_replays_unparsed_bytes_with_a_repaired_decoder(tmp_path, monkeypatch):
    source = json.dumps(dict(PLAN, fields={}))
    raw = _packet(SYMBOLS)
    get = Mock(return_value=raw)
    monkeypatch.setattr(tape.quote_transport, "_get", get)
    now = OPEN
    monkeypatch.setattr(tape, "market_now", lambda: now)
    for now in (OPEN, OPEN, _time(12, 59), _time(13, 0), _time(15, 0)):
        get.return_value = raw.replace(b"092500", now.strftime("%H%M%S").encode())
        tape.capture(tmp_path, source, SYMBOLS, now)
    assert get.call_count == 3
    db = tmp_path / f"{DATE}.sqlite3"
    with pytest.raises(QuoteError):
        tape.replay(db)
    plan = tmp_path / "fixed.json"
    plan.write_text(json.dumps(PLAN), encoding="utf-8")
    result = tape.replay(db, plan)
    assert result["frames"] == 3 and set(result["assets"]) == set(SYMBOLS)
    assert set(result["coverage_issues"]) == set(SYMBOLS)
    assert len(result["missing_minutes"]) == 246
    assert get.call_count == 3
    with closing(sqlite3.connect(db)) as con:
        con.execute("UPDATE tape SET raw=x'00'")
        con.commit()
    with pytest.raises(ValueError, match="Damaged"):
        tape.replay(db, plan)


def test_tape_calendar_transient_gap_and_explicit_refusal(tmp_path, monkeypatch):
    calendar = tmp_path / "calendar.parquet"
    pl.DataFrame({"date": [DATE], "is_open": [1]}).write_parquet(calendar)
    assert tape.is_session(calendar, DATE)
    assert not tape.is_session(calendar, DATE + dt.timedelta(days=1))
    with pytest.raises(ValueError):
        tape.destination(json.dumps({"source": "tushare"}), SYMBOLS)
    source = json.dumps(PLAN)
    get = Mock(side_effect=[TimeoutError(), _packet(SYMBOLS), QuoteError("refused")])
    monkeypatch.setattr(tape.quote_transport, "_get", get)
    monkeypatch.setattr(tape, "market_now", lambda: OPEN)
    for delay in (0, 15, 40, 60):
        tape.capture(tmp_path, source, SYMBOLS, OPEN + dt.timedelta(seconds=delay))
    assert get.call_count == 3
    result = tape.replay(tmp_path / f"{DATE}.sqlite3")
    assert result["frames"] == 1
    assert set(result["errors"].values()) == {"TimeoutError", "QuoteError"}


def test_full_day_replays_mixed_reopening_and_all_eight_slots(tmp_path, monkeypatch):
    symbols = [*SYMBOLS[:5], "000651.SZ", *SYMBOLS[5:], "600036.SH"]
    # Timestamp distribution of the 13:00 response on 2026-12-28. No vendor payload.
    stamps = "125933 125936 125948 125909 125912 125915 125947 125947 130000 125953 125956 125956"
    mixed = b"".join(
        _packet([s]).replace(b"092500", t.encode())
        for s, t in zip(symbols, stamps.split(), strict=True)
    )
    now = OPEN

    def fetch(*_):
        if now == _time(13, 0):
            return mixed
        stamp = min(now, _time(15, 0))
        if now == _time(11, 31):
            stamp = _time(11, 30)
        return _packet(symbols).replace(b"092500", stamp.strftime("%H%M%S").encode())

    monkeypatch.setattr(tape.quote_transport, "_get", fetch)
    monkeypatch.setattr(tape, "market_now", lambda: now)
    while now <= _time(15, 1):
        tape.capture(tmp_path, json.dumps(PLAN), symbols, now)
        now += dt.timedelta(minutes=1)
    result = tape.replay(tmp_path / f"{DATE}.sqlite3")
    assert result["frames"] == 249
    assert not result["errors"] and not result["coverage_issues"] and not result["missing_minutes"]
    assert set(result["assets"]) == set(symbols)
    assets = result["assets"]
    assert assets["600016.SH"]["count"] == assets["000333.SZ"]["count"] + 1
