"""Exercise the full maintenance planner and its per-asset reads without network access."""

import datetime as dt
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import polars as pl
import pytest

from quantide.data.stores.minute_bars import MinuteBarsStore
from quantide.service import maintenance, minute_backfill, minute_gaps
from quantide.service.data_sync import _to_minute_bars_frame
from quantide.service.minute30_plan import MinuteSyncFields

A, B, C = "600000.SH", "000001.SZ", "600519.SH"
DAYS = tuple(
    dt.date.fromisoformat(d)
    for d in (
        "2023-12-29",
        "2024-01-02",
        "2024-01-31",
        "2024-02-01",
        "2024-02-02",
        "2024-03-01",
    )
)


def bars(asset, days):
    return pd.DataFrame(
        [
            dict(
                date=dt.datetime.combine(day, opening) + dt.timedelta(minutes=offset),
                asset=asset,
                open=10.0,
                high=10.0,
                low=10.0,
                close=10.0,
                volume=1.0,
                amount=1.0,
            )
            for day in days
            for opening in (dt.time(9, 30), dt.time(13))
            for offset in (30, 60, 90, 120)
        ]
    )


@pytest.fixture
def market(tmp_path, monkeypatch):
    cal = SimpleNamespace(get_frames=lambda *_: DAYS, is_trade_day=lambda _: False)
    monkeypatch.setattr("quantide.data.models.calendar.calendar", cal)
    monkeypatch.setattr(maintenance, "calendar", cal)
    store = MinuteBarsStore(tmp_path / "bars.parquet", cal)
    monkeypatch.setattr("quantide.data.get_minute_bars_store", lambda: store)
    monkeypatch.setattr(
        "quantide.data.datasets.ownership.provider_owned_markets", lambda _, **kw: set()
    )
    monkeypatch.setattr(
        "quantide.data.models.stocks.stock_list",
        SimpleNamespace(
            data=pl.DataFrame(
                {
                    "asset": [A, B, C],
                    "list_date": [None, DAYS[1], None],
                    "delist_date": [None, DAYS[5], None],
                }
            ),
            size=3,
        ),
    )
    fields = MinuteSyncFields(True, (A, B, C), ("SH", "SZ"), DAYS[0], DAYS[-1])
    monkeypatch.setattr("quantide.service.minute30_plan.saved_minute_sync_fields", lambda: fields)
    adapter = Mock()
    adapter.minute_source_name.return_value = "baostock"
    adapter.fetch_minute_bars.side_effect = lambda asset, start, end, **kw: (
        bars(asset, [d for d in DAYS if start <= d <= end]),
        [],
    )
    monkeypatch.setattr("quantide.data.fetchers.registry.get_data_fetcher", lambda: adapter)
    monkeypatch.setattr("quantide.service.minute_bar_aggregator.minute_bar_aggregator", Mock())
    return store, adapter


def plan():
    return maintenance._minute_stage_windows(DAYS[0], DAYS[-1])


def run(window, cancel=None, publish=None):
    params = maintenance._build_backfill_sync_params(window)
    minute_backfill.MinuteBackfill(params, cancel or threading.Event(), publish or Mock()).run()


def test_cross_month_restart_skips_committed_stocks_and_covered_suffix(market):
    store, adapter = market
    store.append_data(_to_minute_bars_frame(bars(B, [DAYS[4]])))
    store.append_data(_to_minute_bars_frame(bars(C, DAYS)))
    (window,) = plan()
    cancel = threading.Event()
    run(window, cancel, lambda _: cancel.set())
    assert [c.args for c in adapter.fetch_minute_bars.call_args_list] == [(A, DAYS[0], DAYS[-1])]
    (retry,) = plan()
    assert (retry.start, retry.end) == (DAYS[1], DAYS[3])
    run(retry)
    assert [c.args for c in adapter.fetch_minute_bars.call_args_list] == [
        (A, DAYS[0], DAYS[-1]),
        (B, DAYS[1], DAYS[3]),
    ]
    assert not plan()
    assert store.get(start=DAYS[0], end=DAYS[-1]).height == 16 * 8


def test_independent_holes_preserve_complete_and_suspended_sessions(market):
    store, adapter = market
    store.append_data(_to_minute_bars_frame(bars(A, [DAYS[2], DAYS[5]])))
    minute_gaps.record_suspensions(store, B, DAYS[1], DAYS[1], {DAYS[1]})
    (window,) = plan()
    run(window)
    assert [c.args for c in adapter.fetch_minute_bars.call_args_list] == [
        (A, DAYS[0], DAYS[1]),
        (A, DAYS[3], DAYS[4]),
        (B, DAYS[2], DAYS[4]),
        (C, DAYS[0], DAYS[5]),
    ]
    assert not plan()
    assert minute_gaps.suspension_evidence(store)[B] == [str(DAYS[1])]


def test_other_sources_keep_their_existing_window_bounds(market):
    _, adapter = market
    adapter.minute_source_name.return_value = "tushare"
    assert [(w.start, w.end) for w in plan()] == [
        (DAYS[5], DAYS[5]),
        (DAYS[3], DAYS[4]),
        (DAYS[1], DAYS[2]),
        (DAYS[0], DAYS[0]),
    ]


def test_mixed_extension_market_never_receives_a_wider_task(market, monkeypatch):
    monkeypatch.setattr(
        "quantide.data.datasets.ownership.provider_owned_markets", lambda _, **kw: {"SZ"}
    )
    assert len(plan()) == 4


def test_real_baostock_adapter_passes_inclusive_year_to_sdk_once(market, monkeypatch):
    from contextlib import nullcontext

    import baostock as bs

    from quantide.data.fetchers.baostock_minute import BaostockMinuteFetcher
    from quantide.data.fetchers.multi import MultiSourceDataFetcher
    from quantide.data.models.calendar import calendar

    store, _ = market
    first = dt.date(2023, 12, 29)
    last = dt.date(2024, 12, 27)
    sessions = [d.date() for d in pd.bdate_range(first, last)[:241]] + [last]
    monkeypatch.setattr(calendar, "get_frames", lambda *_: sessions)
    fields = MinuteSyncFields(True, (A,), ("SH",), first, last)
    monkeypatch.setattr("quantide.service.minute30_plan.saved_minute_sync_fields", lambda: fields)
    source = MultiSourceDataFetcher(stages={"minute_bars": ["baostock"]})
    monkeypatch.setattr("quantide.data.fetchers.registry.get_data_fetcher", lambda: source)
    monkeypatch.setattr(BaostockMinuteFetcher, "_session", lambda _: nullcontext())
    charge = Mock()
    monkeypatch.setattr(BaostockMinuteFetcher, "_consume", charge)
    stamps = iter(bars(A, sessions)["date"])

    def row():
        stamp = next(stamps)
        return [
            str(stamp.date()),
            stamp.strftime("%Y%m%d%H%M%S000"),
            "sh.600000",
            "10",
            "10",
            "10",
            "10",
            "100",
            "1000",
        ]

    columns = "date,time,code,open,high,low,close,volume,amount"
    result = SimpleNamespace(
        error_code="0",
        fields=columns.split(","),
        next=Mock(side_effect=[True] * 1936 + [False]),
        get_row_data=row,
    )
    query = Mock(return_value=result)
    monkeypatch.setattr(bs, "query_history_k_data_plus", query)
    (window,) = maintenance._minute_stage_windows(first, last)
    run(window)
    query.assert_called_once_with(
        "sh.600000",
        columns,
        start_date=str(first),
        end_date=str(last),
        frequency="30",
        adjustflag="3",
    )
    charge.assert_called_once()
    assert store.get(start=first, end=last).height == 1936
    assert not maintenance._minute_stage_windows(first, last)


def test_rolling_year_is_bounded_but_need_not_split_at_new_year():
    recent = dt.date(2024, 12, 31)
    leap_year_start = dt.date(2023, 12, 31)
    older = dt.date(2023, 12, 29)
    windows = minute_gaps._group_minute_windows(
        {recent: [A], leap_year_start: [B], older: [C]}, 367
    )
    assert [(w.start, w.end) for w in windows] == [(leap_year_start, recent), (older, older)]


def test_manual_resume_handles_only_the_hole_in_a_stock(market):
    store, adapter = market
    store.append_data(_to_minute_bars_frame(bars(A, DAYS[:2] + DAYS[4:])))
    params = maintenance._build_backfill_sync_params(plan()[0])
    params.origin = "minute30_one_off"
    params.minute_assets = [A]
    minute_backfill.MinuteBackfill(params, threading.Event(), Mock()).run()
    assert [c.args for c in adapter.fetch_minute_bars.call_args_list] == [(A, DAYS[2], DAYS[3])]


@pytest.mark.parametrize("fault", ["null", "duplicate"])
def test_corrupt_session_is_not_skipped_or_accepted(market, fault):
    from quantide.data.models.calendar import calendar
    from quantide.service.minute_coverage import require_minute_coverage

    store, _ = market
    damaged = bars(A, DAYS)
    if fault == "null":
        damaged.loc[9, "high"] = None
    else:
        damaged = pd.concat([damaged, damaged.iloc[[9]]], ignore_index=True)
    _to_minute_bars_frame(damaged).write_parquet(store._store_path)
    pending = minute_gaps.missing_minute_ranges(store, [A], DAYS[0], DAYS[-1], "30")
    assert pending == [(A, DAYS[1], DAYS[1])]
    with pytest.raises(minute_backfill.MinuteCoverageGap):
        require_minute_coverage(damaged, DAYS[0], DAYS[-1], "30", calendar)
