"""Closed exchange sessions and restart recovery of persisted quote alarms."""

import datetime as dt
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pyarrow as pa
import pytest

from quantide.data.models.calendar import calendar
from quantide.service.strategy_runtime import StrategyRuntimeManager
from quantide.service.strategy_session import StrategySession

RID = "paper:p1:Demo"
FRIDAY = dt.date(2026, 12, 25)
SUNDAY = dt.date(2026, 12, 27)
HOLIDAY = dt.date(2027, 1, 1)


@pytest.fixture
def session(monkeypatch, tmp_path):
    days = pa.array([FRIDAY, dt.date(2026, 12, 28), dt.date(2027, 1, 4)])
    monkeypatch.setattr(calendar, "day_frames", days)
    monkeypatch.setattr(
        StrategyRuntimeManager, "_state_file", lambda self: tmp_path / "runtime.json"
    )
    obj = StrategySession.__new__(StrategySession)
    obj.manager = StrategyRuntimeManager()
    obj.runtime = SimpleNamespace(runtime_id=RID, strategy_name="Demo", mode="paper")
    obj.strategy = SimpleNamespace(_data_missing=True)
    obj.quotes = Mock()
    obj.quotes.factors_ready.return_value = False
    obj.quotes.live_quotes_fresh.return_value = False
    obj.interval = "1d"
    obj.timing = "cheat_on_close"
    return obj


@pytest.mark.asyncio
@pytest.mark.parametrize("day", [SUNDAY, HOLIDAY])
async def test_closed_day_suppresses_all_data_alarm_paths_but_preserves_catchup(
    session, day, monkeypatch
):
    now = dt.datetime.combine(day, dt.time(9, 25))
    recover = AsyncMock()
    monkeypatch.setattr("quantide.service.strategy_session.recover_paper_selection", recover)
    session.runtime.broker = SimpleNamespace()
    await session.tick(now)
    recover.assert_awaited_once_with(session, now)
    assert session.manager.list_risk_events() == []
    assert not await session._dispatch_tick(now.replace(hour=14, minute=58))
    assert session.manager.list_risk_events() == []
    session._record_data_alarm(now)
    assert session.manager.list_risk_events() == []


@pytest.mark.parametrize("loaded", [True, False])
def test_real_weekday_missing_factors_still_alerts(session, monkeypatch, loaded):
    if not loaded:
        monkeypatch.setattr(calendar, "day_frames", None)
    assert not session._factors_ready(dt.datetime.combine(FRIDAY, dt.time(9, 25)))
    events = session.manager.list_risk_events()
    assert len(events) == 1 and events[0]["blocked"]
    assert "跳过选股" not in events[0]["message"]


def _event(day, key, *, blocked=True, target=RID):
    return {
        "event_id": key,
        "scope": "system",
        "target_id": f"strategy_data:{target}",
        "title": "策略行情缺失",
        "message": "Demo 今日行情/覆盖不足，已跳过选股。",
        "created_at": f"{day}T09:25:01",
        "blocked": blocked,
    }


def _reload(session, events):
    state = session.manager._state_file()
    state.write_text(json.dumps({"risk_events": events}), encoding="utf-8")
    manager = StrategyRuntimeManager()
    manager._load_specs()
    return manager


def test_restart_preserves_one_alarm_and_resolves_real_loss_once(session):
    manager = _reload(session, [_event(FRIDAY, "latest"), _event(FRIDAY, "older")])
    manager._sync_strategy_data_alarm(session.runtime, True)
    events = manager.list_risk_events()
    assert [e["event_id"] for e in events if e["blocked"]] == ["latest"]
    assert len(events) == 2 and events[1]["resolved_at"]
    assert "重复告警" in events[1]["resolution"]
    manager._save_specs()
    restarted = StrategyRuntimeManager()
    restarted._load_specs()
    restarted._sync_strategy_data_alarm(session.runtime, False)
    restarted._sync_strategy_data_alarm(session.runtime, False)
    events = restarted.list_risk_events()
    assert len(events) == 3 and not any(e["blocked"] for e in events)
    assert events[0]["title"] == "策略行情恢复"


def test_existing_closed_day_alarms_are_retired_without_faking_recovery(session):
    other = dict(_event(SUNDAY, "other"), target_id="daily_bars")
    resolved = _event(FRIDAY, "done", blocked=False)
    legacy = [_event(HOLIDAY, "holiday"), _event(SUNDAY, "sun"), other, resolved]
    manager = _reload(session, legacy)
    manager._sync_strategy_data_alarm(session.runtime, False)
    events = manager.list_risk_events()
    assert len(events) == 4
    assert all(not row["blocked"] and row["resolved_at"] for row in events[:2])
    assert events[2:] == [other, resolved]
    assert all("休市日误报" in row["resolution"] for row in events[:2])


def test_closed_day_must_not_clear_trading_day_loss(session):
    session.manager = _reload(session, [_event(FRIDAY, "live")])
    session.strategy._data_missing = False
    session._record_data_alarm(dt.datetime.combine(SUNDAY, dt.time(14)))
    assert session.manager.list_risk_events() == [_event(FRIDAY, "live")]


def test_restart_real_new_event_recovers_with_no_intervening_failure(session):
    session.manager._sync_strategy_data_alarm(session.runtime, True)
    manager = StrategyRuntimeManager()
    manager._load_specs()
    assert manager.risk_summary()["open_events"] == 1
    manager._sync_strategy_data_alarm(session.runtime, False)
    assert manager.risk_summary()["open_events"] == 0
    assert manager.list_risk_events()[0]["title"] == "策略行情恢复"


def test_out_of_range_calendar_does_not_hide_weekday_alarm(session):
    future = dt.datetime(2027, 1, 5, 10)
    assert not session._factors_ready(future)
    assert session.manager.risk_summary()["open_events"] == 1


@pytest.mark.asyncio
async def test_close_window_stale_feed_still_warns_on_trading_day(session):
    assert not await session._dispatch_tick(dt.datetime.combine(FRIDAY, dt.time(14, 58)))
    event = session.manager.list_risk_events()[0]
    assert event["blocked"] and "实时行情" in event["message"]
