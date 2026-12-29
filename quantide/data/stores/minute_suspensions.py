"""Read the versioned, provider-confirmed suspension manifest shared by minute readers."""

import datetime
import json
from pathlib import Path
from typing import Any

import polars as pl

SUSPENSION_EVIDENCE_SCHEMA_VERSION = 2
SUSPENSION_EVIDENCE_SOURCE = "explicit_suspension"


def _validate_suspension_dates(
    raw_days: list[Any], *, raise_on_corrupt: bool, source_name: str
) -> list[str]:
    valid: list[str] = []
    for raw_day in raw_days:
        try:
            if not isinstance(raw_day, str):
                raise ValueError("date entry must be ISO YYYY-MM-DD string")
            text = raw_day.strip()
            if len(text) != 10 or text[4] != "-" or text[7] != "-":
                raise ValueError("date entry must match YYYY-MM-DD")
            parsed = datetime.date.fromisoformat(text)
        except ValueError as exc:
            if raise_on_corrupt:
                raise ValueError(f"本地停牌记录 {source_name} 含非法日期 {raw_day!r}") from exc
            continue
        valid.append(parsed.isoformat())
    return sorted(set(valid))


def _read_manifest_json(path: Path, *, raise_on_corrupt: bool) -> dict[str, Any] | None:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        if raise_on_corrupt:
            raise ValueError(f"本地停牌记录 {path.name} 不可读取：{exc}") from exc
        return None
    if isinstance(raw, dict):
        return raw
    if raise_on_corrupt:
        raise ValueError(f"本地停牌记录 {path.name} 格式无效")
    return None


def _parse_manifest_assets(
    assets: dict[Any, Any], *, raise_on_corrupt: bool, source_name: str
) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for asset, days in assets.items():
        if not isinstance(asset, str) or not asset.strip() or not isinstance(days, list):
            if raise_on_corrupt:
                raise ValueError(f"本地停牌记录 {source_name} 中标的 {asset!r} 的日期列表无效")
            continue
        cleaned = _validate_suspension_dates(
            days, raise_on_corrupt=raise_on_corrupt, source_name=source_name
        )
        if cleaned:
            result[asset.strip()] = cleaned
    return result


def read_minute_suspension_manifest(
    path: Path, *, raise_on_corrupt: bool = False
) -> dict[str, list[str]]:
    """Read v2 explicit minute suspension manifest; ignore unversioned/non-explicit files."""
    if not path.exists():
        return {}
    raw = _read_manifest_json(path, raise_on_corrupt=raise_on_corrupt)
    if raw is None:
        return {}
    schema_version = raw.get("schema_version")
    if (
        type(schema_version) is not int
        or schema_version != SUSPENSION_EVIDENCE_SCHEMA_VERSION
        or raw.get("source") != SUSPENSION_EVIDENCE_SOURCE
    ):
        # Legacy unversioned or non-explicit manifests may contain daily-gap
        # inferences (pre-R3). Ignore them so missing sessions are re-verified.
        return {}
    assets = raw.get("assets")
    if not isinstance(assets, dict):
        if raise_on_corrupt:
            raise ValueError(f"本地停牌记录 {path.name} 缺少 assets 映射")
        return {}
    return _parse_manifest_assets(assets, raise_on_corrupt=raise_on_corrupt, source_name=path.name)


def visible_minutes(frame: pl.LazyFrame, path: Path) -> pl.LazyFrame:
    """Hide legacy zero-turnover rows only on explicitly suspended asset dates.

    Preserve original files and any conflicting actual trades for integrity checks.
    """
    if not {"date", "asset", "amount", "volume"}.issubset(frame.collect_schema().names()):
        return frame
    evidence = read_minute_suspension_manifest(
        Path(str(path) + ".suspensions.json"), raise_on_corrupt=False
    )
    if not evidence:
        return frame
    keys = [(a, datetime.date.fromisoformat(d)) for a, days in evidence.items() for d in days]
    suspended = pl.DataFrame(keys, schema={"asset": pl.String, "day": pl.Date}, orient="row")
    quiet = (pl.col("volume") == 0) & (pl.col("amount") == 0)
    day_key = pl.struct("asset", pl.col("date").dt.date().alias("day"))
    inactive = day_key.is_in(suspended.to_struct().implode())
    return frame.filter(~(quiet & inactive).fill_null(False))
