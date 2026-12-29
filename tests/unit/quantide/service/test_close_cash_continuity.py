"""Daily mark-to-market must agree with a separate, fee-aware cash ledger."""

import asyncio
import datetime as dt
from unittest.mock import Mock

import polars as pl
import pytest

from quantide.data.opening_factors import opening_factors
from quantide.data.sqlite import db
from quantide.service import shadow_broker
from quantide.service import strategy_tasks as tasks
from quantide.service.discovery import strategy_loader
from quantide.service.runtime_models import StrategyRuntime
from quantide.service.strategy_close_reconciliation import already_reconciled
from quantide.service.strategy_runtime import StrategyRuntimeManager
from quantide.service.strategy_tracking import TrackingStore
from quantide.web.pages.tracking import _tracking_series
from tests.unit.quantide.service import test_daily_close_recovery as tc
from tests.unit.quantide.service.test_trading_day_replay import _queue


def test_restart_position_order_does_not_invalidate_daily_reconciliation():
    positions = [
        {"asset": "301049.SZ", "shares": 1800, "avail": 1800},
        {"asset": "000888.SZ", "shares": 9400, "avail": 9400},
    ]
    trades = [{"asset": "301049.SZ"}, {"asset": "000888.SZ"}]
    row = dict(date=tc.DAY.isoformat(), raw_cash=1000, positions=positions, trades=trades)
    restored = positions[::-1]
    assert already_reconciled(row, tc.DAY, 1000, restored, trades)
    assert not already_reconciled(row, tc.DAY, 1000, restored, trades[::-1])
    assert not already_reconciled(row, tc.DAY, 1000, restored + restored[:1], trades)
    changed = [dict(restored[0], avail=0), restored[1]]
    assert not already_reconciled(row, tc.DAY, 1000, changed, trades)
    assert positions[0]["asset"] == "301049.SZ"


class Hold:
    def __init__(self, broker, config):
        self.broker = broker

    async def init(self):
        pass

    async def on_bar(self, tm):
        pass


rid = tc.RID
symbol = tc.OLD_ASSET


@pytest.mark.parametrize("op,rate", [(10.01, 0.0), (10.01, 0.0001), (10.0, 0.0001), (9.99, 0.0001)])
def test_same_close_hold_has_no_fictitious_return(tmp_path, monkeypatch, op, rate):
    path = tmp_path
    m = monkeypatch
    tc._isolate_calendar(m)
    start = dt.datetime.combine(tc.DAY, dt.time(9, 25))
    paper, handle, hub, store, clock = tc._paper_stack(path, m, start=start, principal=130000)
    paper.apply_fee_config(commission=rate)
    paper._strict_factors = True
    m.setattr(opening_factors, "read", lambda d: {symbol: 1.0})
    config = dict(
        fill_mode="next_open",
        commission=rate,
        stamp_duty=0,
        transfer_fee=0,
        min_commission=0,
        slippage_pct=0,
    )
    runtime = StrategyRuntime(
        runtime_id=rid,
        strategy_name="Hold",
        broker=handle,
        mode="paper",
        status="running",
        interval="1d",
        strategy_id="s1",
        portfolio_id="p1",
        source_backtest_portfolio_id="bt",
        account_kind="sim",
        principal=130000,
        config=config,
    )
    m.setattr(strategy_loader, "load_from_cache", lambda: {"Hold": Hold})
    m.setattr(tasks, "tracking_store", store)
    m.setattr(tasks, "market_now", lambda: clock.current)
    m.setattr(tasks, "msg_hub", Mock())
    events = Mock()
    m.setattr(
        "quantide.service.strategy_runtime.strategy_runtime_manager.record_system_event", events
    )
    m.setattr("quantide.service.runtime_proxies.tracking_store", store)
    m.setattr(
        shadow_broker.daily_bars,
        "get_bars_in_range",
        lambda s, e, **kw: tc._daily_frame(s).with_columns(pl.lit(10.0).alias("close")),
    )
    m.setattr(tasks, "_close_bars", lambda day, assets: {symbol: dict(open=10.0, close=10.0)})
    manager = StrategyRuntimeManager(tracking=store)
    manager._strategy_runtimes[rid] = runtime
    sm = tasks.StrategyTaskManager()
    m.setattr(sm, "_runtime", lambda _: runtime)
    m.setattr(sm, "_ensure_model", lambda *_: None)
    m.setattr(sm, "_trading_day", lambda *args: clock.current.date())
    sm._attached.add(rid)
    try:
        store.ensure_run(rid, "p1", start_date=tc.DAY, fill_timing="next_open", bar_interval="1d")
        store.save_shadow_state(rid, "p1", cash=130000, positions=[])
        _queue(store, tc.DAY - dt.timedelta(days=1), tc.DAY, [("buy", symbol, 10000)])
        clock.current = start.replace(minute=30)
        paper.set_clock(clock.current)
        tc._seed_quotes(
            hub,
            paper,
            clock.current,
            {symbol: dict(price=op, open=op, volume=100000.0)},
            {symbol: dict(up_limit=12.0, down_limit=8.0)},
        )
        assert asyncio.run(manager.process_next_open_intents(rid, clock.current)) == 1
        assert sm.run_shadow_next_open(rid, clock.current) == 1
        for d in [tc.DAY, tc.NEXT]:
            clock.current = dt.datetime.combine(d, dt.time(17, 36))
            paper.set_clock(clock.current)
            sm._on_sync_completed(dict(completed=True, stage="daily_bars", day=d.isoformat()))
            sm._on_sync_completed(dict(completed=True, job_id="daily_bars_sync"))
            assert sm.run_eod(rid)
        assert events.call_count == (1 if op != 10 else 0)
        rows = TrackingStore(store.path).list_daily(portfolio_id="p1")
        series = _tracking_series(rows)
        expected = [130000 - 100000 * rate] * 2
        assert series.actual_values == pytest.approx(expected, abs=1e-7)
        assert series.shadow_values == pytest.approx(expected, abs=1e-7)
        assert len(rows) == 4
        for row in rows:
            assert row["raw_cash"] == pytest.approx(130000 - 10000 * op * (1 + rate))
            if row["trades"]:
                assert row["trades"][0]["price"] == op
                assert row["trades"][0]["fee"] == pytest.approx(10000 * op * rate)
    finally:
        paper.close()
        db.close()


@pytest.mark.parametrize("source", ["actual", "dry_run"])
def test_buy_hold_sell_flat_cash_with_duty_and_transfer(tmp_path, source):
    """Independent ledger, with restart/retry every day and no securities after exit."""
    from types import SimpleNamespace

    from quantide.service.strategy_close_reconciliation import reconcile_close_rows

    path = tmp_path / "run.db"
    runtime = SimpleNamespace(
        runtime_id="r",
        portfolio_id="p",
        config=dict(commission=0.0001, min_commission=5, stamp_duty=0.0005, transfer_fee=0.00001),
    )
    buy = dict(asset=symbol, side=1, shares=10000, price=10.01, fee=11.011)
    sell = dict(asset=symbol, side=-1, shares=10000, price=10.99, fee=67.039)
    # Raw cash 130000 - 100100 - 11.011, then + 109900 - 67.039.
    # Daily reference 100000 + 11 costs, 110000 - (11 + 55 + 1.10) proceeds.
    for day, trades, held, raw, expected in [
        (tc.DAY, [buy], True, 29888.989, 129989.0),
        (tc.NEXT, [], True, 29888.989, 129989.0),
        (tc.NEXT + dt.timedelta(days=3), [sell], False, 139721.95, 139921.90),
        (tc.NEXT + dt.timedelta(days=4), [], False, 139721.95, 139921.90),
    ]:
        store = TrackingStore(path)
        store.save_daily(
            runtime_id="r",
            portfolio_id="p",
            day=day,
            source=source,
            cash=raw,
            nav=raw,
            market_value=0,
            trades=trades,
            positions=[dict(asset=symbol, shares=10000)] if held else [],
        )
        bars = {symbol: dict(open=10 if held else 11, close=10)} if held or trades else {}
        for attempt in range(2):
            store = TrackingStore(path)
            row = store.latest_daily("r", source)
            with store.transaction() as tx:
                result = reconcile_close_rows(tx, runtime, day, (row,), bars, "open")
            if attempt:
                assert result is None
            fact = store.latest_daily("r", source)
            assert fact["raw_cash"] == pytest.approx(raw, abs=1e-7)
            assert fact["nav"] == pytest.approx(expected, abs=1e-7)
            assert fact["trades"] == trades


def test_minimum_commission_stays_fixed_and_buy_has_no_stamp():
    from quantide.service.strategy_close_reconciliation import canonicalize_row

    rates = dict(commission=0.0001, min_commission=5, stamp_duty=0.0005, transfer_fee=0.00001)
    _, details, delta = canonicalize_row(
        dict(cash=0),
        {symbol: dict(open=10)},
        [dict(asset=symbol, side=1, price=10.01, shares=100, fee=5.01001)],
        rates=rates,
    )
    assert delta == pytest.approx(1.00001)
    assert details[0]["fee_delta"] == pytest.approx(0.00001)


@pytest.mark.parametrize("first_failure", ["snapshot", "replay", "bars", "partial"])
def test_final_notification_retries_only_unfinished_close(tmp_path, monkeypatch, first_failure):
    from types import SimpleNamespace

    store = TrackingStore(tmp_path / "tracking.db")
    store.ensure_schema()
    monkeypatch.setattr(tasks, "tracking_store", store)
    monkeypatch.setattr(tasks, "msg_hub", Mock())
    monkeypatch.setattr(tasks, "market_now", lambda: dt.datetime.combine(tc.DAY, dt.time(17, 36)))
    sm = tasks.StrategyTaskManager()
    sm._attached.add(rid)
    runtime = SimpleNamespace(
        runtime_id=rid,
        portfolio_id="p1",
        status="running",
        interval="1d",
        config={},
        execution_plan=SimpleNamespace(queued=True),
    )
    monkeypatch.setattr(sm, "_runtime", lambda _: runtime)
    monkeypatch.setattr(sm, "_trading_day", lambda *_: tc.DAY)
    monkeypatch.setattr(sm, "_ensure_model", Mock())
    facts = dict(
        runtime_id=rid,
        portfolio_id="p1",
        day=tc.DAY,
        cash=100,
        nav=100,
        market_value=0,
        positions=[],
        trades=[dict(asset=symbol, price=10, side=1, shares=100)],
    )

    def snapshot(*_):
        if initial and first_failure == "snapshot":
            return False
        store.save_daily(**facts, source="actual")
        return True

    def replay(*_):
        if not initial or first_failure != "replay":
            store.save_daily(**facts, source="dry_run")

    def bars(*_):
        if initial and first_failure == "bars":
            return {}
        if initial and first_failure == "partial":
            return {symbol: {"close": 10}}
        return {symbol: {"open": 10, "close": 10}}

    monkeypatch.setattr(sm, "_actual_snapshot", snapshot)
    monkeypatch.setattr(sm, "_replay_through", replay)
    monkeypatch.setattr(tasks, "_close_bars", bars)
    initial = True
    sm._on_sync_completed(dict(completed=True, stage="daily_bars", day=tc.DAY.isoformat()))
    assert rid not in sm._daily_events
    initial = False
    sm._on_sync_completed(dict(completed=True, job_id="daily_bars_sync"))
    for source in ("actual", "dry_run"):
        assert store.latest_daily(rid, source)["raw_cash"] == 100
