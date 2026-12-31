"""Trading calendar and restart rules for strategy market-data alerts."""

import datetime as dt
from typing import Any

from quantide.core.market_time import market_now
from quantide.data.models.calendar import calendar


def known_market_closure(day: dt.date) -> bool:
    """Unknown weekday coverage must not silence a genuine data outage."""
    if day.weekday() >= 5:
        return True
    frames = calendar.day_frames
    if frames is None or not len(frames):
        return False
    if not frames[0].as_py() <= day <= frames[-1].as_py():
        return False
    return not calendar.is_trade_day(day)


def _legacy_closure(event: dict[str, Any]) -> bool:
    """Retire only the old, time-of-day-only alert, never an undated outage."""
    if not str(event.get("message", "")).endswith("今日行情/覆盖不足，已跳过选股。"):
        return False
    try:
        day = dt.datetime.fromisoformat(str(event.get("created_at", ""))).date()
    except ValueError:
        return False
    return known_market_closure(day)


def restore_data_alarms(events: list[dict[str, Any]]) -> set[str]:
    """Rebuild open targets from newest-first history, retaining the original audit trail."""
    active: set[str] = set()
    for event in events:
        target = str(event.get("target_id", ""))
        if not (
            target.startswith("strategy_data:")
            and event.get("scope") == "system"
            and event.get("title") == "策略行情缺失"
            and event.get("blocked")
        ):
            continue
        if _legacy_closure(event):
            reason = "休市日误报"
        elif target in active:
            reason = "重复告警"
        else:
            active.add(target)
            continue
        event.update(
            blocked=False,
            resolved_at=market_now().isoformat(timespec="seconds"),
            resolution=f"策略行情缺失（{reason}，已关闭）",
        )
    return active
