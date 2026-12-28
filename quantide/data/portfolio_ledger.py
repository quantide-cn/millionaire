"""Atomic portfolio snapshots and paper execution commits.

Use sqlite3 directly here: sqlite-utils write helpers commit independently,
which would split a fill from its cash, order and position facts.
"""

import datetime
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager

from quantide.core.enums import BrokerKind
from quantide.data.models.base import Entity
from quantide.data.models.entities import Asset, Order, Position, Trade

SNAPSHOT_SCHEMA = """
CREATE TABLE IF NOT EXISTS position_snapshots (
    portfolio_id TEXT NOT NULL,
    dt TEXT NOT NULL,
    PRIMARY KEY (portfolio_id, dt)
)
"""

_PORTFOLIO_HISTORY_TABLES: tuple[tuple[str, str], ...] = (
    ("positions", "存在持仓或历史持仓记录"),
    ("orders", "存在委托记录"),
    ("trades", "存在成交记录"),
    ("position_snapshots", "存在历史持仓快照"),
    ("strategy_logs", "存在策略日志记录"),
    ("backtest_logs", "存在回测日志记录"),
    ("strategy_tracking_runs", "已关联影子运行或策略跟踪记录"),
    ("strategy_tracking_daily", "存在策略每日跟踪记录"),
    ("strategy_tracking_bars", "存在策略分钟跟踪记录"),
    ("strategy_shadow_state", "存在影子账户状态记录"),
    ("strategy_next_open_intents", "存在待执行或历史意图记录"),
    ("strategy_signals", "存在选股信号历史记录"),
    ("tracking_factor_gaps", "存在复权因子缺口跟踪记录"),
    ("trade_lightning_entries", "存在闪电单配置记录"),
)

_RUNTIME_HISTORY_TABLES: tuple[str, ...] = (
    "strategy_shadow_open_basis",
    "strategy_shadow_open_snapshots",
    "strategy_close_window_claims",
    "minute_rank_checkpoint",
)

_CLEAN_SIM_DELETE_TABLES: tuple[str, ...] = (
    "paper_broker_settings",
    "assets",
    "portfolios",
)


class UnsafePortfolioDeletionError(RuntimeError):
    """Raised when deleting a portfolio would discard active or historical data."""


@contextmanager
def _write_transaction(connection: sqlite3.Connection) -> Iterator[None]:
    """Acquire an immediate write transaction when none is active."""
    started = not connection.in_transaction
    if started:
        connection.execute("BEGIN IMMEDIATE")
    try:
        yield
        if started:
            connection.commit()
    except BaseException:
        if started and connection.in_transaction:
            connection.rollback()
        raise


def _existing_tables(connection: sqlite3.Connection) -> set[str]:
    rows = connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    return {str(row[0]) for row in rows}


def _asset_history_reason(connection: sqlite3.Connection, portfolio_id: str) -> str | None:
    rows = connection.execute(
        "SELECT principal, cash, frozen_cash, market_value, total "
        "FROM assets WHERE portfolio_id = ?",
        (portfolio_id,),
    ).fetchall()
    if len(rows) > 1:
        return "存在历史资产快照记录"
    if len(rows) == 1:
        principal, cash, frozen_cash, market_value, total = (
            float(value or 0.0) for value in rows[0]
        )
        if (
            abs(cash - principal) > 1e-6
            or abs(frozen_cash) > 1e-6
            or abs(market_value) > 1e-6
            or abs(total - principal) > 1e-6
        ):
            return "存在资金或市值变动记录"
    return None


def _runtime_table_has_portfolio(
    connection: sqlite3.Connection, table: str, portfolio_id: str
) -> bool:
    paper_exact = f"paper:{portfolio_id}"
    sim_exact = f"sim:{portfolio_id}"
    paper_prefix = f"{paper_exact}:"
    sim_prefix = f"{sim_exact}:"
    row = connection.execute(
        f'SELECT 1 FROM "{table}" '
        "WHERE runtime_id IN (?, ?) "
        "OR substr(runtime_id, 1, ?) = ? "
        "OR substr(runtime_id, 1, ?) = ? "
        "LIMIT 1",
        (
            paper_exact,
            sim_exact,
            len(paper_prefix),
            paper_prefix,
            len(sim_prefix),
            sim_prefix,
        ),
    ).fetchone()
    return row is not None


def inspect_portfolio_history(connection: sqlite3.Connection, portfolio_id: str) -> list[str]:
    """Return human-readable reasons why ``portfolio_id`` holds protected records."""
    tables = _existing_tables(connection)
    reasons: list[str] = []
    for table, reason in _PORTFOLIO_HISTORY_TABLES:
        if table not in tables:
            continue
        found = connection.execute(
            f'SELECT 1 FROM "{table}" WHERE portfolio_id = ? LIMIT 1',
            (portfolio_id,),
        ).fetchone()
        if found is not None:
            reasons.append(reason)
    if "assets" in tables:
        asset_reason = _asset_history_reason(connection, portfolio_id)
        if asset_reason is not None:
            reasons.append(asset_reason)
    for table in _RUNTIME_HISTORY_TABLES:
        if table in tables and _runtime_table_has_portfolio(connection, table, portfolio_id):
            reasons.append("存在关联的运行时历史记录")
            break
    return reasons


def delete_clean_sim_portfolio(connection: sqlite3.Connection, portfolio_id: str) -> None:
    """Atomically delete an idle simulation portfolio that has no historical records."""
    with _write_transaction(connection):
        tables = _existing_tables(connection)
        if "portfolios" in tables:
            row = connection.execute(
                "SELECT kind FROM portfolios WHERE portfolio_id = ?",
                (portfolio_id,),
            ).fetchone()
            if row is not None and str(row[0]) != BrokerKind.SIMULATION.value:
                raise UnsafePortfolioDeletionError("目标账户不是仿真账户，拒绝删除")
        reasons = inspect_portfolio_history(connection, portfolio_id)
        if reasons:
            raise UnsafePortfolioDeletionError("；".join(reasons))
        for table in _CLEAN_SIM_DELETE_TABLES:
            if table in tables:
                connection.execute(
                    f'DELETE FROM "{table}" WHERE portfolio_id = ?',
                    (portfolio_id,),
                )


def _write_entity(connection: sqlite3.Connection, entity: Entity) -> None:
    values = entity.to_dict()
    values = {
        key: value.isoformat() if isinstance(value, datetime.date) else value
        for key, value in values.items()
    }
    columns = ", ".join(f'"{key}"' for key in values)
    placeholders = ", ".join("?" for _ in values)
    keys = entity.__pk__
    keys = [keys] if isinstance(keys, str) else keys
    conflict = ", ".join(f'"{key}"' for key in keys)
    updates = ", ".join(f'"{key}"=excluded."{key}"' for key in values if key not in keys)
    connection.execute(
        f'INSERT INTO "{entity.__table_name__}" ({columns}) VALUES ({placeholders}) '
        f"ON CONFLICT ({conflict}) DO UPDATE SET {updates}",
        tuple(values.values()),
    )


def _replace_positions(
    connection: sqlite3.Connection,
    portfolio_id: str,
    dt: datetime.date | datetime.datetime,
    positions: Iterable[Position],
) -> None:
    day = dt.date() if isinstance(dt, datetime.datetime) else dt
    connection.execute(
        "DELETE FROM positions WHERE portfolio_id=? AND dt=?",
        (portfolio_id, day.isoformat()),
    )
    for position in positions:
        _write_entity(connection, position)
    connection.execute(
        "INSERT OR REPLACE INTO position_snapshots(portfolio_id, dt) VALUES (?, ?)",
        (portfolio_id, day.isoformat()),
    )


def replace_positions(
    connection: sqlite3.Connection,
    portfolio_id: str,
    dt: datetime.date | datetime.datetime,
    positions: Iterable[Position],
) -> None:
    """Persist even an empty snapshot, retaining historical snapshots."""
    with connection:
        _replace_positions(connection, portfolio_id, dt, positions)


def save_snapshot(
    connection: sqlite3.Connection, asset: Asset, positions: Iterable[Position]
) -> None:
    """Commit cash and the complete position snapshot together."""
    with connection:
        _replace_positions(connection, asset.portfolio_id, asset.dt, positions)
        _write_entity(connection, asset)


def save_execution(
    connection: sqlite3.Connection,
    order: Order,
    trade: Trade,
    asset: Asset,
    positions: Iterable[Position],
) -> None:
    """Commit one fill and all resulting account facts in one transaction."""
    with connection:
        _write_entity(connection, trade)
        _write_entity(connection, order)
        _replace_positions(connection, asset.portfolio_id, asset.dt, positions)
        _write_entity(connection, asset)


def save_fill(
    connection: sqlite3.Connection,
    order: Order,
    trade: Trade,
    asset: Asset,
    positions: Iterable[Position],
) -> None:
    """Commit a backtest fill and its resulting order/cash/position facts atomically.

    The trade, the order's new status/filled count, the complete position
    snapshot and the account snapshot are one transaction.  The asset row is
    upserted on its primary key, so a failed snapshot never leaves a trade or
    order behind without the matching account facts (BT8).
    """
    with connection:
        _write_entity(connection, trade)
        _write_entity(connection, order)
        _replace_positions(connection, asset.portfolio_id, asset.dt, positions)
        _write_entity(connection, asset)
