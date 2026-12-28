"""Safe lifecycle operations for simulation accounts."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

from loguru import logger

from quantide.core.enums import BrokerKind
from quantide.data.portfolio_ledger import UnsafePortfolioDeletionError
from quantide.data.sqlite import db
from quantide.service.registry import BrokerRegistry
from quantide.service.strategy_runtime import strategy_runtime_manager


@dataclass(frozen=True)
class AccountDeleteResult:
    """Outcome of deleting one simulation account."""

    account_id: str
    account_name: str
    deleted: bool
    reason: str = ""
    code: str = ""

    @property
    def http_status(self) -> int:
        """Map the deletion outcome to an explicit HTTP status code."""
        if self.deleted:
            return 200
        if self.code == "not_found":
            return 404
        if self.code == "db_error":
            return 500
        if self.code == "registry_unavailable":
            return 503
        return 409


@dataclass(frozen=True)
class BulkDeleteResult:
    """Per-account outcome of bulk simulation account deletion."""

    deleted: tuple[AccountDeleteResult, ...]
    failed: tuple[AccountDeleteResult, ...]

    @property
    def deleted_ids(self) -> set[str]:
        """Return the IDs that were removed from both DB and registry."""
        return {item.account_id for item in self.deleted}

    @property
    def http_status(self) -> int:
        """Map the aggregate bulk outcome to an explicit HTTP status code."""
        if not self.failed:
            return 200
        codes = {item.code for item in self.failed}
        if codes == {"registry_unavailable"}:
            return 503
        if codes == {"db_error"}:
            return 500
        return 409


@dataclass(frozen=True)
class AccountResetResult:
    """Outcome of attempting to reset one simulation account."""

    account_id: str
    account_name: str
    reset: bool
    supported: bool
    reason: str = ""
    status_code: int = 200


def _resolve_reset_callable(broker: object | None) -> Callable[[], Any] | None:
    if broker is None:
        return None
    direct = getattr(broker, "reset", None)
    if callable(direct):
        return cast(Callable[[], Any], direct)
    port = getattr(broker, "port", None)
    port_reset = getattr(port, "reset", None)
    if callable(port_reset):
        return cast(Callable[[], Any], port_reset)
    return None


def supports_account_reset(broker: object | None) -> bool:
    """Return whether a broker exposes an explicit reset method."""
    return _resolve_reset_callable(broker) is not None


def _account_display_name(account_id: str, broker: object | None, portfolio: Any) -> str:
    broker_name = str(getattr(broker, "portfolio_name", "") or "").strip()
    if broker_name:
        return broker_name
    portfolio_name = str(getattr(portfolio, "name", "") or "").strip()
    return portfolio_name or account_id


def _optional_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _iter_positions(raw: object) -> list[object]:
    if isinstance(raw, dict):
        return list(raw.values())
    if isinstance(raw, (list, tuple)):
        return list(raw)
    return []


def _broker_has_positions(broker: object, port: object) -> bool:
    raw_positions = getattr(port, "_positions", None)
    items = _iter_positions(raw_positions) if raw_positions is not None else []
    if not items and raw_positions is None:
        items = _iter_positions(getattr(broker, "positions", None))
    return any(float(getattr(pos, "shares", 0) or 0) > 0 for pos in items)


def _broker_balance_changed(broker: object, port: object) -> str | None:
    principal = _optional_float(getattr(port, "principal", getattr(broker, "principal", None)))
    if principal is None:
        return None
    cash = _optional_float(getattr(port, "cash", getattr(broker, "cash", None)))
    if cash is not None and abs(cash - principal) > 1e-6:
        return "账户资金相对初始本金已发生变动，无法删除"
    total = _optional_float(getattr(port, "total_assets", getattr(broker, "total_assets", None)))
    if total is not None and abs(total - principal) > 1e-6:
        return "账户总资产相对初始本金已发生变动，无法删除"
    return None


def _inspect_broker_state(broker: object | None) -> tuple[str, str] | None:
    if broker is None:
        return None
    port = getattr(broker, "port", broker)
    if getattr(broker, "is_running", False) is True or getattr(port, "is_running", False) is True:
        return ("running", "账户正在运行中，无法删除")
    active_orders = getattr(port, "_active_orders", None)
    if isinstance(active_orders, dict) and any(bool(items) for items in active_orders.values()):
        return ("has_history", "账户存在未完成委托，无法删除")
    dry_run_signals = getattr(port, "_dry_run_signals", None)
    if isinstance(dry_run_signals, list) and dry_run_signals:
        return ("has_history", "账户存在仿真信号记录，无法删除")
    if _broker_has_positions(broker, port):
        return ("has_history", "账户存在持仓，无法删除")
    drift_reason = _broker_balance_changed(broker, port)
    if drift_reason is not None:
        return ("has_history", drift_reason)
    return None


def _inspect_runtime_state(account_id: str, runtime_manager: Any) -> tuple[str, str] | None:
    checker = getattr(runtime_manager, "account_attachment_status", None)
    if callable(checker):
        return cast(tuple[str, str] | None, checker(account_id))
    return None


def _inspect_injected_tracking(account_id: str, runtime_manager: Any) -> tuple[str, str] | None:
    tracking = getattr(runtime_manager, "_tracking_store", None)
    if tracking is None:
        return None
    try:
        if any(run.get("portfolio_id") == account_id for run in tracking.list_runs()):
            return ("attached", "已关联影子运行或策略跟踪记录")
        if tracking.list_daily(portfolio_id=account_id, limit=1):
            return ("has_history", "存在策略每日跟踪记录")
        if tracking.list_bars(portfolio_id=account_id, limit=1):
            return ("has_history", "存在策略分钟跟踪记录")
    except Exception as exc:
        logger.warning("检查跟踪存储失败 {}: {}", account_id, exc)
        return ("db_error", "暂时无法确认账户跟踪状态，请稍后重试")
    return None


def inspect_sim_account_deletion(
    account_id: str,
    *,
    broker: object | None,
    runtime_manager: Any = None,
    store: Any = None,
) -> tuple[str, str] | None:
    """Return ``(code, reason)`` if ``account_id`` cannot be safely deleted, else ``None``."""
    manager = strategy_runtime_manager if runtime_manager is None else runtime_manager
    data_store = db if store is None else store
    blocker = (
        _inspect_runtime_state(account_id, manager)
        or _inspect_injected_tracking(account_id, manager)
        or _inspect_broker_state(broker)
    )
    if blocker is not None:
        return blocker
    if not getattr(data_store, "is_ready", True):
        return None
    try:
        portfolio = data_store.get_portfolio(account_id)
        if portfolio is not None and portfolio.kind != BrokerKind.SIMULATION:
            return ("invalid_kind", "目标账户不是仿真账户，拒绝删除")
        reasons = data_store.inspect_portfolio_history(account_id)
    except Exception as exc:
        logger.warning("检查仿真账户删除安全性失败 {}: {}", account_id, exc)
        return ("db_error", "无法校验账户历史记录，请稍后重试")
    return ("has_history", "；".join(reasons)) if reasons else None


def _close_broker(broker: object | None) -> None:
    if broker is None:
        return
    target = getattr(broker, "port", None)
    for candidate in (target, broker):
        close = getattr(candidate, "close", None)
        if callable(close):
            try:
                close()
            except Exception as exc:
                logger.warning("关闭仿真账户 broker 失败: {}", exc)
            return


def _unregister_adapter(adapters: Any, account_id: str) -> None:
    unregister = getattr(adapters, "unregister", None)
    if callable(unregister):
        unregister("broker", f"{BrokerKind.SIMULATION.value}:{account_id}")


def delete_sim_account(
    account_id: str,
    *,
    registry: BrokerRegistry | None,
    adapters: Any = None,
    runtime_manager: Any = None,
    store: Any = None,
) -> AccountDeleteResult:
    """Delete one clean idle simulation account; reject unsafe or failing removals."""
    if registry is None:
        return AccountDeleteResult(
            account_id=account_id,
            account_name=account_id,
            deleted=False,
            reason="系统错误：无法访问账户注册表",
            code="registry_unavailable",
        )
    manager = strategy_runtime_manager if runtime_manager is None else runtime_manager
    data_store = db if store is None else store
    broker = registry.get(BrokerKind.SIMULATION, account_id)
    try:
        portfolio = data_store.get_portfolio(account_id)
    except Exception as exc:
        logger.error("读取仿真账户数据库记录失败 {}: {}", account_id, exc)
        return AccountDeleteResult(
            account_id=account_id,
            account_name=_account_display_name(account_id, broker, None),
            deleted=False,
            reason="数据库读取失败，请查看服务日志",
            code="db_error",
        )
    if broker is None and portfolio is None:
        return AccountDeleteResult(
            account_id=account_id,
            account_name=account_id,
            deleted=False,
            reason="仿真账户不存在",
            code="not_found",
        )
    account_name = _account_display_name(account_id, broker, portfolio)
    if portfolio is not None and portfolio.kind != BrokerKind.SIMULATION:
        return AccountDeleteResult(
            account_id=account_id,
            account_name=account_name,
            deleted=False,
            reason="目标账户不是仿真账户，拒绝删除",
            code="invalid_kind",
        )
    blocker = (
        _inspect_runtime_state(account_id, manager)
        or _inspect_injected_tracking(account_id, manager)
        or _inspect_broker_state(broker)
    )
    if blocker is not None:
        return AccountDeleteResult(
            account_id=account_id,
            account_name=account_name,
            deleted=False,
            reason=blocker[1],
            code=blocker[0],
        )
    return _commit_sim_account_delete(
        account_id=account_id,
        account_name=account_name,
        broker=broker,
        registry=registry,
        adapters=adapters,
        manager=manager,
        data_store=data_store,
    )


def _commit_sim_account_delete(
    *,
    account_id: str,
    account_name: str,
    broker: object | None,
    registry: BrokerRegistry,
    adapters: Any,
    manager: Any,
    data_store: Any,
) -> AccountDeleteResult:
    try:
        data_store.delete_clean_sim_portfolio(account_id)
    except UnsafePortfolioDeletionError as exc:
        return AccountDeleteResult(
            account_id=account_id,
            account_name=account_name,
            deleted=False,
            reason=str(exc),
            code="has_history",
        )
    except Exception as exc:
        logger.error("删除仿真账户数据库记录失败 {}: {}", account_id, exc)
        return AccountDeleteResult(
            account_id=account_id,
            account_name=account_name,
            deleted=False,
            reason="数据库删除失败，请查看服务日志",
            code="db_error",
        )
    _close_broker(broker)
    registry.unregister(BrokerKind.SIMULATION, account_id)
    _unregister_adapter(adapters, account_id)
    remover = getattr(manager, "remove_idle_account_runtime", None)
    if callable(remover):
        remover(account_id)
    logger.info("Deleted clean simulation account: {}", account_id)
    return AccountDeleteResult(
        account_id=account_id,
        account_name=account_name,
        deleted=True,
        code="deleted",
    )


def delete_all_sim_accounts(
    *,
    registry: BrokerRegistry | None,
    adapters: Any = None,
    runtime_manager: Any = None,
    store: Any = None,
) -> BulkDeleteResult:
    """Delete all clean idle simulation accounts and report every per-account failure."""
    if registry is None:
        failure = AccountDeleteResult(
            account_id="",
            account_name="全部仿真账户",
            deleted=False,
            reason="系统错误：无法访问账户注册表",
            code="registry_unavailable",
        )
        return BulkDeleteResult(deleted=(), failed=(failure,))
    deleted: list[AccountDeleteResult] = []
    failed: list[AccountDeleteResult] = []
    account_ids = [
        str(info["id"]) for info in registry.list_by_kind(BrokerKind.SIMULATION) if info.get("id")
    ]
    for account_id in account_ids:
        outcome = delete_sim_account(
            account_id,
            registry=registry,
            adapters=adapters,
            runtime_manager=runtime_manager,
            store=store,
        )
        if outcome.deleted:
            deleted.append(outcome)
        else:
            failed.append(outcome)
    return BulkDeleteResult(deleted=tuple(deleted), failed=tuple(failed))


def reset_sim_account(
    account_id: str,
    *,
    registry: BrokerRegistry | None,
    runtime_manager: Any = None,
) -> AccountResetResult:
    """Reset a simulation account only when its broker explicitly supports reset."""
    if registry is None:
        return AccountResetResult(
            account_id=account_id,
            account_name=account_id,
            reset=False,
            supported=False,
            reason="系统错误：无法访问账户注册表",
            status_code=503,
        )
    broker = registry.get(BrokerKind.SIMULATION, account_id)
    if broker is None:
        return AccountResetResult(
            account_id=account_id,
            account_name=account_id,
            reset=False,
            supported=False,
            reason=f"仿真账户 {account_id} 不存在",
            status_code=404,
        )
    account_name = _account_display_name(account_id, broker, None)
    reset_fn = _resolve_reset_callable(broker)
    if reset_fn is None:
        logger.warning("Rejected unsupported reset request for account: {}", account_id)
        return AccountResetResult(
            account_id=account_id,
            account_name=account_name,
            reset=False,
            supported=False,
            reason=f"账户「{account_name}」（{account_id}）不支持重置操作",
            status_code=501,
        )
    manager = strategy_runtime_manager if runtime_manager is None else runtime_manager
    blocker = _inspect_runtime_state(account_id, manager)
    if blocker is not None and blocker[0] == "running":
        return AccountResetResult(
            account_id=account_id,
            account_name=account_name,
            reset=False,
            supported=True,
            reason=blocker[1],
            status_code=409,
        )
    try:
        reset_fn()
    except Exception as exc:
        logger.error("重置仿真账户失败 {}: {}", account_id, exc)
        return AccountResetResult(
            account_id=account_id,
            account_name=account_name,
            reset=False,
            supported=True,
            reason=f"重置失败：{exc}",
            status_code=500,
        )
    logger.info("Reset simulation account: {}", account_id)
    return AccountResetResult(
        account_id=account_id,
        account_name=account_name,
        reset=True,
        supported=True,
        status_code=200,
    )
