"""Regression tests for simulation account management safety and reset handling."""

from __future__ import annotations

import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from fasthtml.common import Mount, to_xml
from starlette.middleware import Middleware
from starlette.testclient import TestClient

from quantide.core.enums import BidType, BrokerKind, OrderSide, OrderStatus
from quantide.core.runtime.adapter_registry import AdapterRegistry
from quantide.core.runtime.registration import register_port_backed_broker
from quantide.data.models import Asset, Order, Portfolio, Position, StrategyLog, Trade
from quantide.data.sqlite import db
from quantide.service.registry import BrokerRegistry
from quantide.service.runtime_models import StrategyRuntime
from quantide.service.sim_broker import PaperBroker
from quantide.service.strategy_runtime import strategy_runtime_manager
from quantide.service.strategy_signals import StrategySignalStore
from quantide.service.strategy_tracking import TrackingStore
from quantide.service.trade_lightning import add_trade_lightning_entry
from quantide.web.application import fast_app
from quantide.web.middleware import BrokerRegistryMiddleware
from quantide.web.pages import accounts as accounts_page
from tests.e2e.support.sqlite_state import capture_sqlite_state, restore_sqlite_state


def _clear_runtime_manager() -> None:
    with strategy_runtime_manager._lock:
        strategy_runtime_manager._account_runtimes.clear()
        strategy_runtime_manager._strategy_runtimes.clear()
        strategy_runtime_manager._backtest_runtimes.clear()
        strategy_runtime_manager._backtest_history.clear()
        strategy_runtime_manager._runtime_specs.clear()
        strategy_runtime_manager._blocked_accounts.clear()
        strategy_runtime_manager._blocked_strategies.clear()
        strategy_runtime_manager._risk_events.clear()


@pytest.fixture
def accounts_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide isolated SQLite, BrokerRegistry, AdapterRegistry and TestClient."""
    previous_db = capture_sqlite_state()
    db_path = tmp_path / "accounts.db"
    db.close()
    db._initialized = False
    db.init(db_path)

    reg = BrokerRegistry()
    saved_brokers = dict(reg._brokers)
    saved_default = reg._default
    reg._brokers.clear()
    reg._default = None

    adapters = AdapterRegistry()
    runtime = SimpleNamespace(registry=reg, adapters=adapters, market_data=None)
    previous_runtime = getattr(accounts_page.accounts_app.state, "runtime", None)
    accounts_page.accounts_app.state.runtime = runtime

    monkeypatch.setattr(
        strategy_runtime_manager,
        "_state_file",
        lambda: tmp_path / "strategy_runtimes.json",
    )
    _clear_runtime_manager()

    app, _ = fast_app(
        secret_key="test-accounts-secret-only-not-for-production",
        middleware=[Middleware(BrokerRegistryMiddleware, registry=reg)],
        routes=[Mount("/system/accounts", accounts_page.accounts_app)],
    )
    created_brokers: list[PaperBroker] = []

    def create_sim(
        account_id: str,
        name: str = "空闲仿真账户",
        principal: float = 1_000_000.0,
        *,
        wrapped: bool = True,
        with_idle_runtime: bool = False,
    ) -> PaperBroker:
        broker = PaperBroker.create(
            portfolio_id=account_id,
            portfolio_name=name,
            principal=principal,
        )
        created_brokers.append(broker)
        if wrapped:
            register_port_backed_broker(
                registry=reg,
                adapters=adapters,
                port=broker,  # type: ignore[arg-type]
                portfolio_id=account_id,
                kind=BrokerKind.SIMULATION,
                portfolio_name=name,
                status=True,
                is_connected=True,
            )
        else:
            reg.register(BrokerKind.SIMULATION, account_id, broker)
        if with_idle_runtime:
            with strategy_runtime_manager._lock:
                strategy_runtime_manager._account_runtimes[f"paper:{account_id}"] = StrategyRuntime(
                    runtime_id=f"paper:{account_id}",
                    mode="paper",
                    strategy_name="",
                    strategy_id="",
                    portfolio_id=account_id,
                    account_kind=BrokerKind.SIMULATION.value,
                    status="idle",
                    config={},
                    broker=reg.get(BrokerKind.SIMULATION, account_id),
                )
        return broker

    client = TestClient(app)
    try:
        yield SimpleNamespace(
            client=client,
            registry=reg,
            adapters=adapters,
            db_path=db_path,
            create_sim=create_sim,
        )
    finally:
        client.close()
        for broker in created_brokers:
            broker.close()
        _clear_runtime_manager()
        accounts_page.accounts_app.state.runtime = previous_runtime
        reg._brokers.clear()
        reg._brokers.update(saved_brokers)
        reg._default = saved_default
        restore_sqlite_state(previous_db)


def test_delete_clean_idle_sim_account_removes_all_db_and_registry_state(accounts_env):
    """Deleting a clean idle simulation account leaves zero orphan rows or registry entries."""
    broker = accounts_env.create_sim(
        "sim_clean",
        name="干净账户",
        principal=500_000.0,
        wrapped=True,
        with_idle_runtime=True,
    )

    page = accounts_env.client.get("/system/accounts/")
    assert page.status_code == 200
    assert "/system/accounts/sim/sim_clean/delete" in page.text
    assert "/system/accounts/sim/sim_clean/reset" not in page.text

    response = accounts_env.client.post(
        "/system/accounts/sim/sim_clean/delete",
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert response.headers["location"] == "/system/accounts"

    assert accounts_env.registry.get(BrokerKind.SIMULATION, "sim_clean") is None
    assert broker._closed is True
    with pytest.raises(KeyError):
        accounts_env.adapters.resolve("broker", "sim:sim_clean")
    assert "paper:sim_clean" not in strategy_runtime_manager._account_runtimes

    assert db.get_portfolio("sim_clean") is None
    assert db.assets_all("sim_clean").is_empty()
    assert list(db["paper_broker_settings"].rows_where("portfolio_id = ?", ("sim_clean",))) == []

    # Recreating the same portfolio_id must succeed without orphan-asset inconsistency errors.
    recreated = PaperBroker.create(
        portfolio_id="sim_clean",
        portfolio_name="干净账户-重建",
        principal=500_000.0,
    )
    recreated.close()


@pytest.mark.parametrize(
    "kind",
    [
        "holding",
        "order",
        "trade",
        "asset_history",
        "asset_mutated",
        "position_snapshot",
        "strategy_log",
        "tracking_run",
        "signal_history",
        "lightning_entry",
        "memory_position",
        "memory_active_order",
    ],
)
def test_delete_sim_account_rejects_holdings_orders_trades_and_history(accounts_env, kind: str):
    """Any holding, order, trade, log, tracking or balance history blocks deletion."""
    account_id = f"sim_{kind}"
    broker = accounts_env.create_sim(account_id, name=f"历史-{kind}", principal=1_000_000.0)
    today = datetime.date.today()

    if kind == "holding":
        db.upsert_positions(
            Position(account_id, today, "000001.SZ", 100.0, 100.0, 10.0, 0.0, 1000.0)
        )
    elif kind == "order":
        db.insert_order(
            Order(
                portfolio_id=account_id,
                asset="000001.SZ",
                side=OrderSide.BUY,
                shares=100,
                bid_type=BidType.FIXED,
                price=10.0,
                qtoid=f"ord_{kind}",
            )
        )
    elif kind == "trade":
        order = Order(
            portfolio_id=account_id,
            asset="000001.SZ",
            side=OrderSide.BUY,
            shares=100,
            bid_type=BidType.FIXED,
            price=10.0,
            status=OrderStatus.SUCCEEDED,
            filled=100.0,
            qtoid=f"ord_{kind}",
        )
        db.insert_order(order)
        db.insert_trades(
            Trade(
                portfolio_id=account_id,
                tid=f"trd_{kind}",
                qtoid=order.qtoid,
                foid="",
                asset="000001.SZ",
                shares=100,
                price=10.0,
                amount=1000.0,
                tm=datetime.datetime.now(),
                side=OrderSide.BUY,
                cid="",
            )
        )
    elif kind == "asset_history":
        next_day = today + datetime.timedelta(days=1)
        db.upsert_asset(Asset.initial(account_id, next_day, 1_000_000.0))
    elif kind == "asset_mutated":
        db.update_asset(today, account_id, cash=900_000.0, market_value=100_000.0)
    elif kind == "position_snapshot":
        db.replace_positions(account_id, today, [])
    elif kind == "strategy_log":
        db.insert_strategy_logs(
            StrategyLog(
                portfolio_id=account_id,
                dt=datetime.datetime.now(),
                key="nav",
                value=1.01,
            )
        )
    elif kind == "tracking_run":
        store = TrackingStore(accounts_env.db_path)
        store.ensure_run(f"paper:{account_id}:s1", account_id)
    elif kind == "signal_history":
        sig_store = StrategySignalStore(accounts_env.db_path)
        sig_store.record(
            runtime_id=f"paper:{account_id}:s1",
            portfolio_id=account_id,
            source="actual",
            slot=today.isoformat(),
            signal_date=today.isoformat(),
            status="ready",
        )
    elif kind == "lightning_entry":
        add_trade_lightning_entry(account_id, "000001.SZ", amount_wan=10.0, price_ref="current")
    elif kind == "memory_position":
        broker._positions["000001.SZ"] = Position(
            account_id, today, "000001.SZ", 100.0, 100.0, 10.0, 0.0, 1000.0
        )
    elif kind == "memory_active_order":
        broker._active_orders["000001.SZ"].append(
            Order(
                portfolio_id=account_id,
                asset="000001.SZ",
                side=OrderSide.BUY,
                shares=100,
                bid_type=BidType.FIXED,
                price=10.0,
            )
        )

    response = accounts_env.client.post(
        f"/system/accounts/sim/{account_id}/delete",
        follow_redirects=False,
    )
    assert response.status_code == 409
    assert 'id="account-operation-alert"' in response.text
    assert accounts_env.registry.get(BrokerKind.SIMULATION, account_id) is not None
    assert broker._closed is False
    assert db.get_portfolio(account_id) is not None
    assert not db.assets_all(account_id).is_empty()


def test_delete_sim_account_protects_running_and_attached_accounts(accounts_env):
    """Running strategies, attached stopped specs and risk-blocked accounts are all protected."""
    running_broker = accounts_env.create_sim("sim_running", name="运行账户")
    stopped_broker = accounts_env.create_sim("sim_attached", name="关联策略账户")
    blocked_broker = accounts_env.create_sim("sim_blocked", name="封锁账户")

    with strategy_runtime_manager._lock:
        strategy_runtime_manager._strategy_runtimes["paper:sim_running:s1"] = StrategyRuntime(
            runtime_id="paper:sim_running:s1",
            mode="paper",
            strategy_name="DualMAStrategy",
            strategy_id="s1",
            portfolio_id="sim_running",
            account_kind=BrokerKind.SIMULATION.value,
            status="running",
            config={},
        )
        strategy_runtime_manager._runtime_specs["paper:sim_attached:s2"] = {
            "runtime_id": "paper:sim_attached:s2",
            "mode": "paper",
            "strategy_name": "MeanReversion",
            "strategy_id": "s2",
            "portfolio_id": "sim_attached",
            "account_kind": BrokerKind.SIMULATION.value,
            "status": "stopped",
        }
        strategy_runtime_manager._blocked_accounts["paper:sim_blocked"] = {
            "target_id": "paper:sim_blocked",
            "reason": "风控触发",
        }

    page = accounts_env.client.get("/system/accounts/")
    assert page.status_code == 200
    assert "运行中" in page.text
    assert "/system/accounts/sim/sim_running/delete" not in page.text

    for account_id, broker, expected_phrase in (
        ("sim_running", running_broker, "正在运行的策略"),
        ("sim_attached", stopped_broker, "持久化策略配置"),
        ("sim_blocked", blocked_broker, "风控封锁"),
    ):
        resp = accounts_env.client.post(
            f"/system/accounts/sim/{account_id}/delete",
            follow_redirects=False,
        )
        assert resp.status_code == 409
        assert expected_phrase in resp.text
        assert accounts_env.registry.get(BrokerKind.SIMULATION, account_id) is not None
        assert broker._closed is False
        assert db.get_portfolio(account_id) is not None


def test_delete_sim_account_rejects_non_simulation_portfolio(accounts_env):
    """The sim delete endpoint must never delete a backtest portfolio."""
    db.insert_portfolio(
        Portfolio(
            portfolio_id="bt_1",
            kind=BrokerKind.BACKTEST,
            start=datetime.date(2024, 1, 1),
            name="BacktestOnly",
        )
    )

    resp = accounts_env.client.post(
        "/system/accounts/sim/bt_1/delete",
        follow_redirects=False,
    )
    assert resp.status_code == 409
    assert "不是仿真账户" in resp.text
    assert db.get_portfolio("bt_1") is not None


def test_delete_sim_account_keeps_registry_and_rolls_back_db_on_db_failure(accounts_env):
    """A DB failure rolls back every table delete and leaves the registry and broker untouched."""
    broker = accounts_env.create_sim("sim_fail_db", name="故障账户")
    db.execute(
        "CREATE TRIGGER abort_sim_fail_db_delete "
        "BEFORE DELETE ON portfolios "
        "WHEN OLD.portfolio_id = 'sim_fail_db' "
        "BEGIN SELECT RAISE(ABORT, 'disk failure'); END;"
    )

    resp = accounts_env.client.post(
        "/system/accounts/sim/sim_fail_db/delete",
        follow_redirects=False,
    )
    assert resp.status_code == 500
    assert "数据库删除失败" in resp.text
    assert accounts_env.registry.get(BrokerKind.SIMULATION, "sim_fail_db") is not None
    assert broker._closed is False
    assert db.get_portfolio("sim_fail_db") is not None
    assert not db.assets_all("sim_fail_db").is_empty()
    assert (
        len(list(db["paper_broker_settings"].rows_where("portfolio_id = ?", ("sim_fail_db",)))) == 1
    )


def test_bulk_delete_deletes_clean_accounts_and_reports_per_account_failures(accounts_env):
    """Bulk delete removes clean idle accounts, protects unsafe ones and reports every failure."""
    clean_broker = accounts_env.create_sim("sim_clean_1", name="空闲一")
    running_broker = accounts_env.create_sim("sim_run_1", name="运行一")
    history_broker = accounts_env.create_sim("sim_hist_1", name="历史一")
    db_fail_broker = accounts_env.create_sim("sim_dbfail_1", name="失败一")

    with strategy_runtime_manager._lock:
        strategy_runtime_manager._strategy_runtimes["paper:sim_run_1:strat"] = StrategyRuntime(
            runtime_id="paper:sim_run_1:strat",
            mode="paper",
            strategy_name="MomentumStrategy",
            strategy_id="strat",
            portfolio_id="sim_run_1",
            account_kind=BrokerKind.SIMULATION.value,
            status="running",
            config={},
        )

    order = Order(
        portfolio_id="sim_hist_1",
        asset="000001.SZ",
        side=OrderSide.BUY,
        shares=100,
        bid_type=BidType.FIXED,
        price=10.0,
        qtoid="ord_bulk_hist",
    )
    db.insert_order(order)

    db.execute(
        "CREATE TRIGGER abort_bulk_fail "
        "BEFORE DELETE ON portfolios "
        "WHEN OLD.portfolio_id = 'sim_dbfail_1' "
        "BEGIN SELECT RAISE(ABORT, 'simulated db error'); END;"
    )

    resp = accounts_env.client.post(
        "/system/accounts/sim/all/delete",
        follow_redirects=False,
    )
    assert resp.status_code == 409

    # Clean idle account is removed completely.
    assert accounts_env.registry.get(BrokerKind.SIMULATION, "sim_clean_1") is None
    assert clean_broker._closed is True
    assert db.get_portfolio("sim_clean_1") is None
    assert db.assets_all("sim_clean_1").is_empty()

    # Protected and DB-failed accounts remain intact in both registry and DB.
    for account_id, broker in (
        ("sim_run_1", running_broker),
        ("sim_hist_1", history_broker),
        ("sim_dbfail_1", db_fail_broker),
    ):
        assert accounts_env.registry.get(BrokerKind.SIMULATION, account_id) is not None
        assert broker._closed is False
        assert db.get_portfolio(account_id) is not None
        assert not db.assets_all(account_id).is_empty()

    # Response reports deleted summary and per-account failure details.
    assert "空闲一（sim_clean_1）" in resp.text
    assert "运行一（sim_run_1）" in resp.text
    assert "正在运行的策略" in resp.text
    assert "历史一（sim_hist_1）" in resp.text
    assert "存在委托记录" in resp.text
    assert "失败一（sim_dbfail_1）" in resp.text
    assert "数据库删除失败" in resp.text


def test_bulk_delete_preserves_protected_active_session_and_reselects_when_active_deleted(
    accounts_env,
):
    """Bulk delete only replaces active session when the active account was actually deleted."""
    accounts_env.create_sim("sim_active_run", name="活动运行")
    accounts_env.create_sim("sim_idle_drop", name="待删空闲")

    with strategy_runtime_manager._lock:
        strategy_runtime_manager._strategy_runtimes["paper:sim_active_run:s1"] = StrategyRuntime(
            runtime_id="paper:sim_active_run:s1",
            mode="paper",
            strategy_name="DualMA",
            strategy_id="s1",
            portfolio_id="sim_active_run",
            account_kind=BrokerKind.SIMULATION.value,
            status="running",
            config={},
        )

    session_keep: dict[str, str] = {
        "active_account_kind": BrokerKind.SIMULATION.value,
        "active_account_id": "sim_active_run",
    }
    req_keep = SimpleNamespace(
        scope={"registry": accounts_env.registry, "session": session_keep},
        headers={},
        query_params={},
        app=accounts_page.accounts_app,
    )
    resp_keep = accounts_page.delete_all_sim_accounts(req_keep)  # type: ignore[arg-type]
    assert resp_keep.status_code == 409
    assert session_keep["active_account_id"] == "sim_active_run"

    # Re-create an idle account, mark it active, and verify bulk delete switches to sim_active_run.
    accounts_env.create_sim("sim_idle_active", name="活动空闲")
    session_switch: dict[str, str] = {
        "active_account_kind": BrokerKind.SIMULATION.value,
        "active_account_id": "sim_idle_active",
    }
    req_switch = SimpleNamespace(
        scope={"registry": accounts_env.registry, "session": session_switch},
        headers={},
        query_params={},
        app=accounts_page.accounts_app,
    )
    resp_switch = accounts_page.delete_all_sim_accounts(req_switch)  # type: ignore[arg-type]
    assert resp_switch.status_code == 409
    assert session_switch["active_account_kind"] == BrokerKind.SIMULATION.value
    assert session_switch["active_account_id"] == "sim_active_run"


def test_reset_hidden_for_actual_brokers_and_unsupported_post_rejected(accounts_env):
    """Actual PaperBroker / PortBackedBroker hide reset UI and reject POST with 501."""
    accounts_env.create_sim("sim_wrapped", name="实装包装账户", wrapped=True)
    accounts_env.create_sim("sim_bare", name="裸Paper账户", wrapped=False)

    page = accounts_env.client.get("/system/accounts/")
    assert page.status_code == 200
    assert "reset-dialog-" not in page.text
    assert "/system/accounts/sim/sim_wrapped/reset" not in page.text
    assert "/system/accounts/sim/sim_bare/reset" not in page.text

    for account_id in ("sim_wrapped", "sim_bare"):
        resp = accounts_env.client.post(
            f"/system/accounts/sim/{account_id}/reset",
            follow_redirects=False,
        )
        assert resp.status_code == 501
        assert "不支持重置操作" in resp.text
        assert accounts_env.registry.get(BrokerKind.SIMULATION, account_id) is not None

    missing = accounts_env.client.post(
        "/system/accounts/sim/does_not_exist/reset",
        follow_redirects=False,
    )
    assert missing.status_code == 404


def test_reset_works_for_explicitly_resettable_broker_and_protects_running_one(accounts_env):
    """A broker with an explicit callable reset() renders reset UI and executes when idle."""

    class ResettableBroker:
        portfolio_name = "可重置账户"
        principal = 100_000.0
        total_assets = 100_000.0
        status = True

        def __init__(self) -> None:
            self.reset_calls = 0

        def reset(self) -> None:
            self.reset_calls += 1

    custom = ResettableBroker()
    accounts_env.registry.register(BrokerKind.SIMULATION, "sim_resettable", custom)

    page = accounts_env.client.get("/system/accounts/")
    assert page.status_code == 200
    assert "/system/accounts/sim/sim_resettable/reset" in page.text

    # Running strategy blocks reset.
    with strategy_runtime_manager._lock:
        strategy_runtime_manager._strategy_runtimes["paper:sim_resettable:s1"] = StrategyRuntime(
            runtime_id="paper:sim_resettable:s1",
            mode="paper",
            strategy_name="DualMA",
            strategy_id="s1",
            portfolio_id="sim_resettable",
            account_kind=BrokerKind.SIMULATION.value,
            status="running",
            config={},
        )
    blocked = accounts_env.client.post(
        "/system/accounts/sim/sim_resettable/reset",
        follow_redirects=False,
    )
    assert blocked.status_code == 409
    assert custom.reset_calls == 0

    with strategy_runtime_manager._lock:
        strategy_runtime_manager._strategy_runtimes.clear()

    ok = accounts_env.client.post(
        "/system/accounts/sim/sim_resettable/reset",
        follow_redirects=False,
    )
    assert ok.status_code == 303
    assert custom.reset_calls == 1


def test_sim_account_card_omits_reset_by_default():
    """Calling SimAccountCard with a plain dict omits reset controls unless explicitly enabled."""
    html_default = to_xml(
        accounts_page.SimAccountCard(
            {"id": "sim_1", "name": "Demo", "principal": 100_000, "total": 100_000}
        )
    )
    assert "/system/accounts/sim/sim_1/reset" not in html_default
    assert "/system/accounts/sim/sim_1/delete" in html_default
