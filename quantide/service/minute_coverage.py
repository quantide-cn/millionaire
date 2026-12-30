"""Coverage evidence required before discarding in-memory minute bars."""

import datetime
import math
from collections.abc import Collection

import pandas as pd

from quantide.data.coverage import _SessionCalendar, trading_sessions

MINUTE_GAP_CODE = "minute_coverage_gap"


class MinuteCoverageGap(RuntimeError):
    """An incomplete asset interval that does not block independent windows."""


def without_placeholder_days(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove no-turnover days with zero OHLC rows before asking for suspension evidence.

    A final flat close can accompany seven all-zero bars. Keep real sessions,
    including individual quiet intervals, and never infer tradestatus here.
    """
    prices = ["open", "high", "low", "close"]
    if frame.empty or not {"volume", "amount", *prices}.issubset(frame.columns):
        return frame
    if not frame["open"].eq(0).any():
        return frame
    dates = pd.to_datetime(frame["date"]).dt.date
    zero = frame[prices].eq(0).all(axis=1)
    quiet = frame[["volume", "amount"]].eq(0).all(axis=1)
    placeholder = zero.groupby(dates).transform("any") & quiet.groupby(dates).transform("all")
    return frame.loc[~placeholder].copy()


def _require_session_minutes(
    frame: pd.DataFrame,
    inactive_dates: Collection[datetime.date],
    period: int | str,
    expected: list[datetime.date],
) -> None:
    """Index timestamps once, including for year-long per-security reads."""
    dates = pd.to_datetime(frame["date"], errors="raise")
    if dates.isna().any() or dates.duplicated().any():
        raise MinuteCoverageGap("分钟线时间戳为空或重复")
    by_day: dict[datetime.date, set[pd.Timestamp]] = {}
    for stamp in dates:
        by_day.setdefault(stamp.date(), set()).add(stamp)
    if by_day.keys() & set(inactive_dates):
        raise RuntimeError("分钟线与停牌状态证据冲突")
    period = int(period)
    per_session = 240 // period
    extra_days = sorted(by_day.keys() - set(expected))
    if extra_days:
        raise RuntimeError(f"分钟线包含请求区间之外的日期: {extra_days[:5]}")
    missing = [day for day in expected if len(by_day.get(day, ())) != per_session]
    if missing:
        raise MinuteCoverageGap(f"分钟线缺失或不完整的交易日: {missing[:5]}")
    for day in expected:
        required_times = {
            pd.Timestamp(
                datetime.datetime.combine(day, opening) + datetime.timedelta(minutes=offset)
            )
            for opening in (datetime.time(9, 30), datetime.time(13))
            for offset in range(period, 121, period)
        }
        if by_day[day] != required_times:
            raise RuntimeError(f"分钟线时间戳不符合收盘边界: {day}")
    required = frame[["open", "high", "low", "close"]]
    if required.isna().any().any():
        raise MinuteCoverageGap("分钟线价格包含空值")
    if not (required.gt(0) & required.lt(math.inf)).all().all():
        raise MinuteCoverageGap("分钟线价格必须为正且有限")


def missing_minute_sessions(
    frame: pd.DataFrame | None,
    start: datetime.date,
    end: datetime.date,
    period: int | str,
    calendar: _SessionCalendar,
) -> list[datetime.date]:

    expected = list(trading_sessions(calendar, start, end))
    if frame is None or frame.empty:
        return expected
    counts = pd.to_datetime(frame["date"]).drop_duplicates().dt.date.value_counts()
    return [day for day in expected if counts.get(day, 0) != 240 // int(period)]


def require_minute_coverage(
    frame: pd.DataFrame | None,
    start: datetime.date,
    end: datetime.date,
    period: int | str,
    calendar: _SessionCalendar,
    inactive_dates: Collection[datetime.date] = (),
) -> None:
    """Require complete sessions; missing or partial source responses fail closed."""
    expected = list(trading_sessions(calendar, start, end))
    if not expected:
        raise RuntimeError("交易日历无法确定分钟线覆盖范围")
    expected = [day for day in expected if day not in inactive_dates]
    if frame is None or frame.empty:
        if not expected:
            return
        raise MinuteCoverageGap("分钟源未提供覆盖证据")
    _require_session_minutes(frame, inactive_dates, period, expected)
