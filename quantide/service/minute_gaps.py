"""Find internal minute-history gaps using stored bars and explicit suspension evidence."""

from __future__ import annotations

import dataclasses
import datetime
from collections.abc import Collection, Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, cast

import polars as pl
from filelock import FileLock

from quantide.core.atomic_files import write_json
from quantide.data.coverage import _SessionCalendar, trading_sessions
from quantide.data.fetchers.capabilities import SOURCE_CAPABILITIES
from quantide.data.stores.minute_suspensions import (
    SUSPENSION_EVIDENCE_SCHEMA_VERSION,
    SUSPENSION_EVIDENCE_SOURCE,
    read_minute_suspension_manifest,
)
from quantide.service.minute_backfill import (
    _asset_lifespans,
    _minute_source_scope,
    asset_interval,
    resolve_minute_assets,
)

if TYPE_CHECKING:
    from quantide.data.stores.minute_bars import MinuteBarsStore


#: Upper bound on minute gap windows produced per planning run.
MAX_MINUTE_GAP_WINDOWS = 12


def _evidence_path(store: MinuteBarsStore) -> Path:
    return Path(str(store._store_path) + ".suspensions.json")


def suspension_evidence(store: MinuteBarsStore) -> dict[str, list[str]]:
    """Load versioned explicit suspension evidence; ignore unversioned legacy files."""
    return read_minute_suspension_manifest(_evidence_path(store), raise_on_corrupt=False)


def record_suspensions(
    store: MinuteBarsStore,
    asset: str,
    start: datetime.date,
    end: datetime.date,
    inactive: Collection[datetime.date],
) -> None:
    """Persist only source-confirmed absences, replacing the checked interval."""
    path = _evidence_path(store)
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".transaction.lock", timeout=30):
        evidence = suspension_evidence(store)
        previous = {
            day
            for day in evidence.get(asset, [])
            if not start.isoformat() <= day <= end.isoformat()
        }
        evidence[asset] = sorted(previous | {day.isoformat() for day in inactive})
        write_json(
            path,
            {
                "schema_version": SUSPENSION_EVIDENCE_SCHEMA_VERSION,
                "source": SUSPENSION_EVIDENCE_SOURCE,
                "assets": evidence,
            },
        )


def _complete_sessions(
    store: MinuteBarsStore, start: datetime.date, end: datetime.date, period: int
) -> dict[str, set[datetime.date]]:
    frame = cast(pl.LazyFrame, store.get(start=start, end=end, eager_mode=False))
    if "date" not in frame.collect_schema().names():
        return {}
    times = [
        (datetime.datetime.combine(start, opening) + datetime.timedelta(minutes=offset)).time()
        for opening in (datetime.time(9, 30), datetime.time(13))
        for offset in range(period, 121, period)
    ]
    valid = pl.col("date").dt.time().is_in(times) & pl.all_horizontal(
        [pl.col(key).is_finite() & (pl.col(key) > 0) for key in ("open", "high", "low", "close")]
    )
    complete = (
        frame.group_by("asset", pl.col("date").cast(pl.Date).alias("day"))
        .agg(
            pl.col("date").n_unique().alias("count"),
            pl.len().alias("rows"),
            valid.fill_null(False).all().alias("valid"),
        )
        .filter((pl.col("count") == len(times)) & (pl.col("rows") == len(times)) & pl.col("valid"))
        .collect()
    )
    result: dict[str, set[datetime.date]] = {}
    for asset, day in complete.select("asset", "day").iter_rows():
        result.setdefault(asset, set()).add(day)
    return result


def coverage_starts(
    store: MinuteBarsStore,
    assets: Iterable[str],
    start: datetime.date,
    end: datetime.date,
    period: str | int,
) -> dict[str, datetime.date | None]:
    """Return the first missing session per asset, or None for complete history."""
    from quantide.data.models.calendar import calendar

    complete = _complete_sessions(store, start, end, int(period))
    evidence, lifespans = suspension_evidence(store), _asset_lifespans()
    result: dict[str, datetime.date | None] = {}
    for asset in assets:
        first, last = asset_interval(lifespans.get(asset, {}), start, end)
        if first > last:
            result[asset] = None
            continue
        inactive = {datetime.date.fromisoformat(day) for day in evidence.get(asset, [])}
        result[asset] = _first_missing(calendar, first, last, complete.get(asset, set()) | inactive)
    return result


@dataclasses.dataclass(frozen=True)
class MinuteGapWindow:
    """Bound one maintenance task. Recheck each asset against storage at execution."""

    start: datetime.date
    end: datetime.date
    assets: tuple[str, ...]


def missing_minute_windows(
    start: datetime.date,
    end: datetime.date,
    *,
    assets: Iterable[str] | None = None,
    exchanges: Iterable[str] | None = None,
    period: str | int = "30",
    store: MinuteBarsStore | None = None,
    calendar_obj: _SessionCalendar | None = None,
) -> tuple[MinuteGapWindow, ...]:
    """Return session windows where the selected minute assets are still incomplete.

    Only explicit suspension evidence for that asset/day excuses a missing slot;
    a missing daily row is never read as a suspension.  The result is bounded to
    ``MAX_MINUTE_GAP_WINDOWS`` newest-first so one backfill run cannot report the
    whole multi-year history as a single unbounded window.  ``calendar_obj`` lets
    a caller (or test) supply the session calendar explicitly.
    """
    if store is None:
        from quantide.data import get_minute_bars_store

        store = get_minute_bars_store()
    source = _minute_source_scope(None, None)[0]
    resolved = resolve_minute_assets(assets, source=source, exchanges=exchanges)
    sessions = _calendar_sessions(start, end, calendar_obj)
    if not resolved or not sessions:
        return ()
    missing_by_day: dict[datetime.date, list[str]] = {}
    for asset, days in _asset_gaps(store, resolved, sessions, period):
        for day in days:
            missing_by_day.setdefault(day, []).append(asset)
    return _group_minute_windows(missing_by_day, _history_span(source, period))


def _history_span(source: str, period: str | int) -> int | None:
    """Keep extension reads bounded when a task also runs provider-owned market slices."""
    from quantide.data.datasets.ownership import provider_owned_markets

    capability = SOURCE_CAPABILITIES.get(source)
    if not capability or str(period) != "30" or provider_owned_markets("bars:30m"):
        return None
    return capability.minute_history_span_days


def _asset_gaps(
    store: MinuteBarsStore,
    assets: Iterable[str],
    sessions: list[datetime.date],
    period: str | int,
) -> Iterator[tuple[str, list[datetime.date]]]:
    """Scan the store once, then subtract complete sessions and confirmed suspensions."""
    start, end = sessions[0], sessions[-1]
    complete = _complete_sessions(store, start, end, int(period))
    evidence, lifespans = suspension_evidence(store), _asset_lifespans()
    for asset in assets:
        first, last = asset_interval(lifespans.get(asset, {}), start, end)
        covered = complete.get(asset, set())
        covered.update(datetime.date.fromisoformat(d) for d in evidence.get(asset, ()))
        days = [day for day in sessions if first <= day <= last and day not in covered]
        if days:
            yield asset, days


def missing_minute_ranges(
    store: MinuteBarsStore,
    assets: Iterable[str],
    start: datetime.date,
    end: datetime.date,
    period: str | int,
) -> list[tuple[str, datetime.date, datetime.date]]:
    """Plan inclusive reads per asset. Weekends and holidays do not break a run."""
    sessions = _calendar_sessions(start, end, None)
    if not sessions:
        return []
    ordinal = {day: index for index, day in enumerate(sessions)}
    pending = []
    for asset, days in _asset_gaps(store, assets, sessions, period):
        first = previous = days[0]
        for day in days[1:]:
            if ordinal[day] != ordinal[previous] + 1:
                pending.append((asset, first, previous))
                first = day
            previous = day
        pending.append((asset, first, previous))
    return pending


def _calendar_sessions(
    start: datetime.date,
    end: datetime.date,
    calendar_obj: _SessionCalendar | None,
) -> list[datetime.date]:
    """Sessions from an injected calendar or the loaded global calendar."""
    if calendar_obj is not None:
        return trading_sessions(calendar_obj, start, end)
    from quantide.data.models.calendar import calendar as global_calendar

    return trading_sessions(global_calendar, start, end)


def _group_minute_windows(
    missing_by_day: dict[datetime.date, list[str]], span_days: int | None = None
) -> tuple[MinuteGapWindow, ...]:
    """Group newest-first, allowing range-capable sources to cross month boundaries."""
    if not missing_by_day:
        return ()
    latest = max(missing_by_day)
    groups: dict[int, list[datetime.date]] = {}
    for day in sorted(missing_by_day, reverse=True):
        key = (latest - day).days // span_days if span_days else day.year * 12 + day.month
        groups.setdefault(key, []).append(day)
    windows: list[MinuteGapWindow] = []
    for days in list(groups.values())[:MAX_MINUTE_GAP_WINDOWS]:
        assets = tuple(sorted({a for day in days for a in missing_by_day[day]}))
        windows.append(MinuteGapWindow(days[-1], days[0], assets))
    return tuple(windows)


def _first_missing(
    calendar: _SessionCalendar,
    start: datetime.date,
    end: datetime.date,
    covered: set[datetime.date],
) -> datetime.date | None:
    missing = set(trading_sessions(calendar, start, end)) - covered
    return min(missing) if missing else None
