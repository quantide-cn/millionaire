"""数据同步服务的单元测试。"""

from __future__ import annotations

import datetime
from types import SimpleNamespace
from unittest.mock import Mock, patch

from quantide.service.data_sync import (
    DataSyncService,
    SyncParams,
    _lower_background_priority,
    _month_end_snapshots,
)


def test_month_ranges_split_by_calendar_month():
    """区间按自然月切分。"""
    ranges = DataSyncService._month_ranges(datetime.date(2024, 1, 15), datetime.date(2024, 3, 10))
    assert ranges == [
        (datetime.date(2024, 1, 15), datetime.date(2024, 1, 31)),
        (datetime.date(2024, 2, 1), datetime.date(2024, 2, 29)),
        (datetime.date(2024, 3, 1), datetime.date(2024, 3, 10)),
    ]


def test_sync_params_round_trip():
    """同步参数可序列化还原。"""
    params = SyncParams(
        start_date=datetime.date(2015, 1, 1),
        end_date=datetime.date(2026, 10, 19),
        index_codes=["000300.SH", "000905.SH"],
    )
    restored = SyncParams.from_dict(params.to_dict())
    assert restored.start_date == params.start_date
    assert restored.end_date == params.end_date
    assert restored.index_codes == params.index_codes


def test_lower_background_priority_is_best_effort_and_once(monkeypatch):
    import quantide.service.data_sync as module

    nice = Mock(return_value=5)
    monkeypatch.setattr(module, "os", SimpleNamespace(name="posix", nice=nice))
    monkeypatch.setattr(module, "_BACKGROUND_PRIORITY_APPLIED", False)

    assert _lower_background_priority() is True
    assert _lower_background_priority() is True
    nice.assert_called_once_with(5)


def test_lower_background_priority_ignores_permission_error(monkeypatch):
    import quantide.service.data_sync as module

    nice = Mock(side_effect=PermissionError)
    monkeypatch.setattr(module, "os", SimpleNamespace(name="posix", nice=nice))
    monkeypatch.setattr(module, "_BACKGROUND_PRIORITY_APPLIED", False)

    assert _lower_background_priority() is False
    nice.assert_called_once_with(5)


def test_windows_background_priority_does_not_require_nice(monkeypatch):
    import quantide.service.data_sync as module

    monkeypatch.setattr(module, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(module, "_BACKGROUND_PRIORITY_APPLIED", False)
    assert _lower_background_priority() is False
    assert not module._BACKGROUND_PRIORITY_APPLIED


def test_task_lifecycle_is_persisted(db):
    """任务创建、查询与状态更新都落库。"""
    service = DataSyncService()
    params = SyncParams(start_date=datetime.date(2024, 1, 1), end_date=datetime.date(2024, 3, 31))
    task = service.create_task(params)
    assert task.task_id

    fetched = service.get_task(task.task_id)
    assert fetched is not None
    assert fetched.status == "pending"
    assert fetched.to_params()["start_date"] == "2024-01-01"

    service._update_task(task.task_id, status="running", progress=50, message="x")
    again = service.get_task(task.task_id)
    assert again.status == "running"
    assert again.progress == 50

    listed = service.list_tasks()
    assert any(t.task_id == task.task_id for t in listed)


def test_run_records_stages_and_completion(db):
    """执行成功后记录已完成阶段。"""
    service = DataSyncService()
    params = SyncParams(start_date=datetime.date(2024, 1, 1), end_date=datetime.date(2024, 1, 31))
    task = service.create_task(params)

    with patch.object(DataSyncService, "_run_stage") as mock_stage:
        assert service.run(task.task_id) is True
    assert mock_stage.call_count == 7  # 七个阶段各一次

    done = service.get_task(task.task_id)
    assert done.status == "done"
    assert done.progress == 100
    assert len(done.stage_list()) == 7


def test_daily_ready_precedes_failed_minutes(db, monkeypatch):
    from quantide.service import data_sync
    from quantide.service.data_readiness import data_readiness_monitor

    service = DataSyncService()
    today = datetime.date(2026, 12, 24)
    task = service.create_task(
        SyncParams(start_date=today, end_date=today, stages=["daily_bars", "minute_bars"])
    )
    events = []

    def publish(topic, msg_content):
        if topic == data_sync.DATA_SYNC_COMPLETED_TOPIC:
            events.append(msg_content)

    def run_stage(stage, params, task_id):
        if stage == "minute_bars":
            assert service.get_task(task_id).stage_list() == ["daily_bars"]
            assert len(events) == 1
            raise RuntimeError("minute download failed")

    monkeypatch.setattr(data_sync.msg_hub, "publish", publish)
    monkeypatch.setattr(data_sync, "market_now", lambda: datetime.datetime(2026, 12, 24, 17, 35))
    monkeypatch.setattr(data_readiness_monitor, "is_daily_ready", lambda now: True)
    monkeypatch.setattr(service, "_run_stage", run_stage)
    assert not service.run(task.task_id)
    assert service.get_task(task.task_id).error == "minute download failed"
    assert events == [
        {
            "task_id": task.task_id,
            "stage": "daily_bars",
            "day": today.isoformat(),
            "completed": True,
        }
    ]
    events.clear()
    monkeypatch.setattr(data_readiness_monitor, "is_daily_ready", lambda now: False)
    data_sync._notify_daily_ready(task.task_id, SyncParams(start_date=today, end_date=today))
    assert not events


def test_run_supports_two_argument_stage_monkeypatches(db):
    """Older tests and embedders patch _run_stage with (stage, params)."""
    service = DataSyncService()
    params = SyncParams(start_date=datetime.date(2024, 1, 1), end_date=datetime.date(2024, 1, 31))
    task = service.create_task(params)
    stages: list[str] = []

    def two_arguments(stage, _params):
        stages.append(stage)

    with patch.object(DataSyncService, "_run_stage", side_effect=two_arguments):
        assert service.run(task.task_id) is True
    assert len(stages) == 7


def test_run_marks_failed_on_stage_error(db):
    """阶段异常时任务标记为失败并记录错误。"""
    service = DataSyncService()
    params = SyncParams(start_date=datetime.date(2024, 1, 1), end_date=datetime.date(2024, 1, 31))
    task = service.create_task(params)

    with patch.object(DataSyncService, "_run_stage", side_effect=RuntimeError("抓取失败")):
        assert service.run(task.task_id) is False

    failed = service.get_task(task.task_id)
    assert failed.status == "failed"
    assert "抓取失败" in failed.error


def test_run_resumes_skipping_completed_stages(db):
    """重跑时跳过已完成阶段（断点续传）。"""
    service = DataSyncService()
    params = SyncParams(start_date=datetime.date(2024, 1, 1), end_date=datetime.date(2024, 1, 31))
    task = service.create_task(params)
    service._update_task(task.task_id, stages=["calendar", "stock_list"])

    with patch.object(DataSyncService, "_run_stage") as mock_stage:
        assert service.run(task.task_id) is True
    assert mock_stage.call_count == 5


def test_run_is_exclusive(db):
    """同一时间只允许一个任务执行。"""
    service = DataSyncService()
    params = SyncParams(start_date=datetime.date(2024, 1, 1), end_date=datetime.date(2024, 1, 31))
    task = service.create_task(params)

    with patch.object(DataSyncService, "_run_stage", side_effect=RuntimeError("x")):
        service.run(task.task_id)
    # 失败后锁应已释放
    assert service.is_running is False


def test_cancel_stops_between_stages(db):
    """取消请求会让任务在阶段之间停止。"""
    service = DataSyncService()
    params = SyncParams(start_date=datetime.date(2024, 1, 1), end_date=datetime.date(2024, 1, 31))
    task = service.create_task(params)

    def _cancel_after_first(*args, **kwargs):
        service._cancel.set()

    with patch.object(DataSyncService, "_run_stage", side_effect=_cancel_after_first):
        assert service.run(task.task_id) is False

    cancelled = service.get_task(task.task_id)
    assert cancelled.status == "cancelled"


def test_month_end_snapshots_uses_calendar(asset_dir):
    """成分快照日来自交易日历的月末。"""
    from quantide.data.models.calendar import calendar

    calendar.load(asset_dir / "baseline_calendar.parquet")
    snapshots = _month_end_snapshots(datetime.date(2024, 1, 1), datetime.date(2024, 3, 31))
    assert snapshots
    assert all(isinstance(d, datetime.date) for d in snapshots)
    assert len(snapshots) == 3


def test_sync_calendar_updates_full_range(monkeypatch):
    """日历同步必须走完整 update，不能按本次起始日截断历史。"""
    from quantide.data.models.calendar import calendar

    calls: list[bool] = []
    monkeypatch.setattr(calendar, "update", lambda: calls.append(True))
    DataSyncService()._sync_calendar(
        SyncParams(
            start_date=datetime.date(2026, 10, 20),
            end_date=datetime.date(2026, 10, 23),
        )
    )
    assert calls == [True]


def test_daily_event_awaits_all_planned_inputs_and_recovers_friday(db, monkeypatch):
    from quantide.service import daily_selection, data_sync
    from quantide.service.data_readiness import data_readiness_monitor

    friday = datetime.date(2024, 1, 5)
    monday = datetime.datetime(2024, 1, 8, 2)
    service = DataSyncService()
    events = []
    stages = ["daily_bars", "daily_basic", "index_bars", "index_weight", "minute_bars"]
    task = service.create_task(SyncParams(friday, friday, stages=stages))
    monkeypatch.setattr(data_sync, "market_now", lambda: monday)
    monkeypatch.setattr(daily_selection, "overnight_day", lambda _: friday)
    monkeypatch.setattr(
        daily_selection,
        "close_moment",
        lambda day: datetime.datetime.combine(day, datetime.time(15)),
    )
    monkeypatch.setattr(data_readiness_monitor, "is_daily_ready", lambda tm: tm.date() == friday)

    def publish(topic, msg_content):
        if topic == data_sync.DATA_SYNC_COMPLETED_TOPIC:
            events.append(msg_content)

    def run(stage, params, task_id):
        assert service.daily_pending(friday) == (stage != "minute_bars")
        assert len(events) == int(stage == "minute_bars")
        if stage == "minute_bars":
            raise RuntimeError("unavailable")

    monkeypatch.setattr(data_sync.msg_hub, "publish", publish)
    monkeypatch.setattr(service, "_run_stage", run)
    assert not service.run(task.task_id)
    assert service.get_task(task.task_id).stage_list() == stages[:-1]
    assert len(events) == 1 and events[0]["day"] == "2024-01-05"


def _seed_daily_bar(market, day: datetime.date, asset: str = "600519.SH") -> None:
    import polars as pl

    from quantide.data.datasets.store import write_daily_bars

    write_daily_bars(
        pl.DataFrame(
            [
                {
                    "date": day,
                    "asset": asset,
                    "open": 10.0,
                    "high": 10.5,
                    "low": 9.5,
                    "close": 10.2,
                    "volume": 1000.0,
                    "amount": 10200.0,
                    "adjust": 1.25,
                    "is_st": False,
                    "up_limit": 11.2,
                    "down_limit": 9.2,
                }
            ]
        ),
        market,
    )


def _enable_full_market_provider(
    tmp_path,
    monkeypatch,
    *,
    provider_id: str = "ext_full",
    markets: tuple[str, ...] = ("SH", "SZ", "BJ"),
    include_30m: bool = True,
):
    from quantide.config.paths import set_app_config_dir_override
    from quantide.data.datasets.ports import DatasetCapability
    from quantide.data.datasets.registry import enable_provider, record_check

    config = tmp_path / "config"
    market = tmp_path / "market"
    previous = set_app_config_dir_override(config)
    monkeypatch.setenv("QUANTIDE_DATA_HOME", str(market))
    caps = [
        DatasetCapability(dataset="calendar", markets=markets),
        DatasetCapability(dataset="security_list", markets=markets),
        DatasetCapability(dataset="bars:1d", markets=markets, interval="1d"),
    ]
    if include_30m:
        caps.append(DatasetCapability(dataset="bars:30m", markets=markets, interval="30m"))
    record_check(
        provider_id=provider_id,
        version="1.0.0",
        source_hash="h",
        sample_version="v",
        sample_digest="d",
        checker_version="c",
        fingerprint="fp",
        status="PASS",
        capabilities=tuple(caps),
    )
    for m in markets:
        enable_provider(provider_id, dataset="calendar", market=m)
        enable_provider(provider_id, dataset="security_list", market=m)
        enable_provider(provider_id, dataset="bars:1d", market=m, interval="1d")
        if include_30m:
            enable_provider(provider_id, dataset="bars:30m", market=m, interval="30m")
    return config, market, previous


def test_selected_stages_respects_include_minute():
    start = datetime.date(2025, 2, 3)
    end = datetime.date(2025, 2, 28)

    assert SyncParams(start, end, include_minute=False).selected_stages() == (
        "calendar",
        "stock_list",
        "daily_bars",
        "daily_basic",
        "index_bars",
        "index_weight",
    )
    assert SyncParams(start, end, include_minute=True).selected_stages()[-1] == "minute_bars"
    assert SyncParams(
        start, end, stages=["daily_bars", "minute_bars"], include_minute=False
    ).selected_stages() == ("daily_bars",)
    assert (
        SyncParams(start, end, stages=["minute_bars"], include_minute=False).selected_stages() == ()
    )
    assert (
        SyncParams(start, end, include_minute=False, minute_assets=["600519.SH"]).selected_stages()[
            -1
        ]
        == "minute_bars"
    )


def test_full_market_extension_historical_backfill_requests_actual_range_and_skips_minutes(
    db, tmp_path, monkeypatch
):
    from quantide.data.models.daily_bars import daily_bars
    from quantide.service import data_sync

    _config, market, previous = _enable_full_market_provider(tmp_path, monkeypatch)
    try:
        # Local store already contains a much later date than the historical window.
        _seed_daily_bar(market, datetime.date(2025, 12, 31))
        calls: list[tuple[str, str, datetime.date, datetime.date]] = []
        monkeypatch.setattr(
            data_sync,
            "_run_provider_sync",
            lambda pid, ds, start, end: calls.append((pid, ds, start, end)),
        )
        monkeypatch.setattr(
            daily_bars,
            "fetch",
            lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("builtin daily fetch ran")),
        )
        monkeypatch.setattr(DataSyncService, "_dataset_available", staticmethod(lambda _ds: False))

        service = DataSyncService()
        params = SyncParams(
            start_date=datetime.date(2025, 2, 3),
            end_date=datetime.date(2025, 2, 28),
            include_minute=False,
        )
        task = service.create_task(params)
        assert service.run(task.task_id) is True

        done = service.get_task(task.task_id)
        assert done is not None
        assert "minute_bars" not in done.stage_list()
        assert (
            "ext_full",
            "bars:1d",
            datetime.date(2025, 2, 3),
            datetime.date(2025, 2, 28),
        ) in calls
        assert all(dataset != "bars:30m" for _, dataset, _, _ in calls)
    finally:
        from quantide.config.paths import set_app_config_dir_override

        set_app_config_dir_override(previous)


def test_full_market_extension_upgrade_requests_only_refetch_date_spans(tmp_path, monkeypatch):
    from quantide.data.models.daily_bars import daily_bars
    from quantide.service import data_sync

    _config, market, previous = _enable_full_market_provider(tmp_path, monkeypatch)
    try:
        _seed_daily_bar(market, datetime.date(2025, 12, 31))
        calls: list[tuple[str, str, datetime.date, datetime.date]] = []
        monkeypatch.setattr(
            data_sync,
            "_run_provider_sync",
            lambda pid, ds, start, end: calls.append((pid, ds, start, end)),
        )
        monkeypatch.setattr(
            daily_bars,
            "fetch",
            lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("builtin daily fetch ran")),
        )
        monkeypatch.setattr(
            DataSyncService,
            "_refetch_daily_dates",
            staticmethod(
                lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("builtin refetch ran"))
            ),
        )

        params = SyncParams(
            start_date=datetime.date(2025, 2, 5),
            end_date=datetime.date(2025, 2, 12),
            include_minute=False,
            stages=["daily_bars"],
            daily_refetch_dates=[
                datetime.date(2025, 2, 5),
                datetime.date(2025, 2, 6),
                datetime.date(2025, 2, 12),
            ],
        )
        DataSyncService()._sync_daily_bars(params)

        assert calls == [
            ("ext_full", "bars:1d", datetime.date(2025, 2, 5), datetime.date(2025, 2, 6)),
            ("ext_full", "bars:1d", datetime.date(2025, 2, 12), datetime.date(2025, 2, 12)),
        ]
    finally:
        from quantide.config.paths import set_app_config_dir_override

        set_app_config_dir_override(previous)


def test_full_market_extension_gap_retry_pulls_target_date_and_resolves_adjustment_gap(
    tmp_path, monkeypatch
):
    from quantide.service import data_sync
    from quantide.service.data_gaps import DataGapRecord, DataGapStore

    _config, market, previous = _enable_full_market_provider(tmp_path, monkeypatch)
    try:
        _seed_daily_bar(market, datetime.date(2025, 12, 31))
        gap_day = datetime.date(2025, 2, 10)
        gap_store = DataGapStore()
        gap_store.record(
            DataGapRecord(
                dataset="daily_bars",
                start=gap_day,
                end=gap_day,
                asset="600519.SH",
                reason_code="missing_adj_factor",
                source="baostock",
                retryable=True,
            )
        )
        calls: list[tuple[str, str, datetime.date, datetime.date]] = []

        def _fake_provider_sync(pid, ds, start, end):
            calls.append((pid, ds, start, end))
            _seed_daily_bar(market, start, asset="600519.SH")

        monkeypatch.setattr(data_sync, "_run_provider_sync", _fake_provider_sync)
        params = SyncParams(
            start_date=gap_day,
            end_date=gap_day,
            include_minute=False,
            stages=["daily_bars"],
            daily_refetch_dates=[gap_day],
        )
        DataSyncService()._sync_daily_bars(params)

        assert calls == [("ext_full", "bars:1d", gap_day, gap_day)]
        assert DataGapStore().active() == []
    finally:
        from quantide.config.paths import set_app_config_dir_override

        set_app_config_dir_override(previous)


def test_provider_switch_append_sync_preserves_tail_clamping_and_owner_scoping(
    tmp_path, monkeypatch
):
    from quantide.data.models.daily_bars import daily_bars
    from quantide.service import data_sync

    _config, market, previous = _enable_full_market_provider(tmp_path, monkeypatch)
    try:
        _seed_daily_bar(market, datetime.date(2025, 12, 20))
        calls: list[tuple[str, str, datetime.date, datetime.date]] = []
        monkeypatch.setattr(
            data_sync,
            "_run_provider_sync",
            lambda pid, ds, start, end: calls.append((pid, ds, start, end)),
        )
        monkeypatch.setattr(
            daily_bars,
            "fetch",
            lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("builtin daily fetch ran")),
        )

        # Partial overlap: converted rows <= 2025-12-20 stay untouched; append starts 2025-12-21.
        append_params = SyncParams(
            start_date=datetime.date(2025, 12, 1),
            end_date=datetime.date(2025, 12, 31),
            include_minute=False,
            stages=["calendar", "stock_list", "daily_bars"],
            origin="provider_switch:sw-1",
            provider_id="ext_full",
        )
        DataSyncService()._sync_daily_bars(append_params)
        assert calls == [
            ("ext_full", "bars:1d", datetime.date(2025, 12, 21), datetime.date(2025, 12, 31))
        ]

        # Entirely covered switch window: skips pulling without falling back to built-in fetch.
        calls.clear()
        covered_params = SyncParams(
            start_date=datetime.date(2025, 12, 1),
            end_date=datetime.date(2025, 12, 20),
            include_minute=False,
            stages=["calendar", "stock_list", "daily_bars"],
            origin="provider_switch:sw-2",
            provider_id="ext_full",
        )
        DataSyncService()._sync_daily_bars(covered_params)
        assert calls == []

        # When multiple providers own different markets, a switch task targets only its provider_id.
        from quantide.data.datasets import ownership

        calls.clear()
        monkeypatch.setattr(
            ownership,
            "provider_owners_for",
            lambda _ds: {"ext_sh": ["bars:1d|SH|1d"], "ext_sz": ["bars:1d|SZ|1d"]},
        )
        scoped_params = SyncParams(
            start_date=datetime.date(2025, 12, 1),
            end_date=datetime.date(2025, 12, 31),
            include_minute=False,
            stages=["daily_bars"],
            origin="provider_switch:sw-3",
            provider_id="ext_sz",
        )
        assert DataSyncService()._provider_sync("bars:1d", scoped_params) is True
        assert calls == [
            ("ext_sz", "bars:1d", datetime.date(2025, 12, 21), datetime.date(2025, 12, 31))
        ]
    finally:
        from quantide.config.paths import set_app_config_dir_override

        set_app_config_dir_override(previous)


def test_extension_minute_requests_blocked_when_include_minute_false_and_allowed_when_true(
    tmp_path, monkeypatch
):
    from quantide.service import data_sync

    _config, _market, previous = _enable_full_market_provider(tmp_path, monkeypatch)
    try:
        calls: list[tuple[str, str, datetime.date, datetime.date]] = []
        monkeypatch.setattr(
            data_sync,
            "_run_provider_sync",
            lambda pid, ds, start, end: calls.append((pid, ds, start, end)),
        )
        monkeypatch.setattr(
            data_sync,
            "MinuteBackfill",
            lambda *_a, **_k: SimpleNamespace(run=lambda: None),
        )
        service = DataSyncService()
        start = datetime.date(2025, 2, 3)
        end = datetime.date(2025, 2, 28)

        # Direct _sync_minute_bars and _provider_sync with include_minute=False never request 30m.
        service._sync_minute_bars(SyncParams(start, end, include_minute=False))
        service._sync_minute_bars(
            SyncParams(start, end, include_minute=False, minute_assets=["600519.SH"])
        )
        assert (
            service._provider_sync("bars:30m", SyncParams(start, end, include_minute=False))
            is False
        )
        assert calls == []

        # When include_minute=True, the extension provider receives the requested minute window.
        service._sync_minute_bars(SyncParams(start, end, include_minute=True))
        assert calls == [("ext_full", "bars:30m", start, end)]
    finally:
        from quantide.config.paths import set_app_config_dir_override

        set_app_config_dir_override(previous)
