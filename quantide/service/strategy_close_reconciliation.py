"""Canonical end-of-day valuation for paper and shadow tracking rows.

The paper matcher may see an opening tick before the final daily bar is
published.  Once the raw daily bar is available, tracking values are repaired
from that canonical bar while the original trades remain unchanged for audit.
"""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, Any

from quantide.service.backtest_params import resolve_fee_config

if TYPE_CHECKING:
    import datetime

    from quantide.service.runtime_models import StrategyRuntime
    from quantide.service.strategy_tracking import TrackingStore


def _side_sign(value: Any) -> int:
    text = str(getattr(value, "name", value)).upper()
    return -1 if value == -1 or "SELL" in text or "卖" in text else 1


def _trade_rows(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if hasattr(value, "to_dicts"):
        return [dict(row) for row in value.to_dicts()]
    return [dict(row) for row in value if isinstance(row, dict)]


def _canonical_fee(turnover: float, sell: bool, rates: dict[str, float]) -> float:
    commission = max(rates["min_commission"], turnover * rates["commission"])
    duty = turnover * rates["stamp_duty"] if sell else 0.0
    return commission + turnover * rates["transfer_fee"] + duty


def _positive(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value) and value > 0


def _positions_by_asset(positions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ignore broker iteration order when comparing holdings after a restart."""
    return sorted(positions, key=lambda position: position["asset"])


def already_reconciled(
    previous: dict[str, Any] | None,
    day: datetime.date,
    cash: float,
    positions: Any,
    trades: Any,
) -> bool:
    """Keep corrected snapshots through retries with the same underlying ledger."""
    return bool(
        previous
        and previous["date"] == day.isoformat()
        and previous.get("raw_cash") == cash
        and previous.get("positions") is not None
        and _positions_by_asset(previous["positions"]) == _positions_by_asset(positions)
        and previous.get("trades") == json.loads(json.dumps(trades, default=str))
    )


def missing_fill_bar(
    rows: tuple[dict[str, Any], ...], bars: dict[str, dict[str, Any]], field: str
) -> bool:
    """Require a price reference for actual fills, allowing suspended holdings."""
    return any(
        not _positive(bars.get(str(trade.get("asset")), {}).get(field))
        for row in rows
        for trade in _trade_rows(row.get("trades"))
        if _positive(trade.get("price")) and _positive(trade.get("shares"))
    )


def _trade_adjustment(
    trades: Any,
    bars: dict[str, dict[str, Any]],
    fill_field: str,
    rates: dict[str, float] | None,
) -> tuple[list[dict[str, Any]], float]:
    details: list[dict[str, Any]] = []
    cash_delta = 0.0
    for trade in _trade_rows(trades):
        raw = trade.get("price", 0.0)
        canonical = bars.get(str(trade.get("asset")), {}).get(fill_field, 0.0)
        shares = trade.get("shares", 0.0)
        if not all(map(_positive, (raw, canonical, shares))):
            continue
        difference = float(raw) - float(canonical)
        if abs(difference) <= 1e-9:
            continue
        sign = _side_sign(trade.get("side"))
        # Older snapshots lack a fee. Do not invent a charge for those fills.
        fee_delta = 0.0
        charged = trade.get("fee")
        if rates is not None and isinstance(charged, (float, int)) and math.isfinite(charged):
            fee_delta = charged - _canonical_fee(float(canonical) * shares, sign < 0, rates)
        adjustment = sign * shares * difference + fee_delta
        cash_delta += adjustment
        details.append(
            {
                "asset": trade["asset"],
                "stored_price": raw,
                "canonical_price": canonical,
                "shares": shares,
                "difference": difference,
                "fee_delta": fee_delta,
                "cash_delta": adjustment,
            }
        )
    return details, cash_delta


def _market_value(positions: Any, bars: dict[str, dict[str, Any]]) -> float:
    total = 0.0
    for position in positions or []:
        asset = str(position.get("asset") or "")
        shares_value = position.get("shares") or 0
        close_value = (bars.get(asset) or {}).get("close")
        if not isinstance(shares_value, (int, float)):
            continue
        if (
            not isinstance(close_value, (int, float))
            or not math.isfinite(close_value)
            or close_value <= 0
        ):
            # Missing close is not a zero valuation. Keep the last marked value.
            total += float(position.get("mv") or 0)
            continue
        shares = float(shares_value)
        close = float(close_value)
        if shares > 0 and close > 0:
            total += shares * close
    return total


def canonicalize_row(
    row: dict[str, Any],
    bars: dict[str, dict[str, Any]],
    trades: Any = (),
    *,
    fill_field: str = "open",
    rates: dict[str, float] | None = None,
    carry: float = 0.0,
) -> tuple[dict[str, Any], list[dict[str, Any]], float]:
    """Revalue one daily tracking row using raw daily bars.

    Apply prior cumulative corrections and today's price and fee differences.
    The original positions and trades stay intact. The
    returned details are safe to render in a user-facing risk event.
    """
    details, cash_delta = _trade_adjustment(trades, bars, fill_field, rates)
    market_value = _market_value(row.get("positions"), bars)
    corrected = dict(row)
    corrected["cash"] = float(row.get("cash") or 0) + carry + cash_delta
    corrected["market_value"] = market_value
    corrected["nav"] = corrected["cash"] + market_value
    return corrected, details, cash_delta


def canonical_bars(frame: Any) -> dict[str, dict[str, Any]]:
    if frame is None:
        return {}
    rows = frame.to_dicts() if hasattr(frame, "to_dicts") else frame
    return {str(row["asset"]): dict(row) for row in rows if row.get("asset")}


def _prior_adjustment(store: TrackingStore, rid: str, source: str, day: str) -> float:
    """Read the prior cumulative balance, excluding today even when retried."""
    with store._connect() as connection:
        row = connection.execute(
            """SELECT cash - raw_cash FROM strategy_tracking_daily
               WHERE runtime_id=? AND source=? AND date<? AND raw_cash IS NOT NULL
                 AND bar_interval='1d' ORDER BY date DESC LIMIT 1""",
            (rid, source, day),
        ).fetchone()
    return float(row[0]) if row else 0.0


def _revalue(
    store: TrackingStore,
    runtime: StrategyRuntime,
    day: datetime.date,
    row: dict[str, Any],
    bars: dict[str, dict[str, Any]],
    fill_field: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    carry = _prior_adjustment(store, runtime.runtime_id, row["source"], day.isoformat())
    corrected, details, _ = canonicalize_row(
        row,
        bars,
        row.get("trades"),
        fill_field=fill_field,
        rates=resolve_fee_config(runtime.config),
        carry=carry,
    )
    for item in details:
        item["source"] = row["source"]
    return corrected, details


def reconcile_close_rows(
    store: TrackingStore,
    runtime: StrategyRuntime,
    day: datetime.date,
    rows: tuple[dict[str, Any], ...],
    bars: dict[str, dict[str, Any]],
    fill_field: str,
) -> tuple[list[dict[str, Any]], float] | None:
    """Revalue from the original cash. Persist the basis and valuation together."""
    changed = False
    details: list[dict[str, Any]] = []
    corrected_nav: list[float] = []
    for row in rows:
        raw_cash = row.get("raw_cash")
        basis = row if raw_cash is None else dict(row, cash=raw_cash)
        corrected, row_details = _revalue(store, runtime, day, basis, bars, fill_field)
        corrected_nav.append(float(corrected["nav"]))
        if raw_cash is not None and all(
            row[key] == corrected[key] for key in ("cash", "nav", "market_value")
        ):
            continue
        changed = True
        details.extend(row_details)
        store.save_daily(
            raw_cash=float(basis["cash"]),
            runtime_id=runtime.runtime_id,
            portfolio_id=runtime.portfolio_id,
            day=day,
            source=str(corrected["source"]),
            nav=float(corrected["nav"]),
            cash=float(corrected["cash"]),
            market_value=float(corrected["market_value"]),
            positions=list(corrected.get("positions") or []),
            trades=list(corrected.get("trades") or []),
            model_hash=str(corrected.get("model_hash") or ""),
            bar_interval=str(corrected.get("bar_interval") or "1d"),
        )
    if not changed:
        return None
    return details, abs(corrected_nav[0] - corrected_nav[1]) if len(corrected_nav) == 2 else 0.0


__all__ = ["canonical_bars", "canonicalize_row", "reconcile_close_rows"]
