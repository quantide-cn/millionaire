"""Record approved public quote samples independently and replay without network access."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import polars as pl

from quantide.config.output_paths import external_runtime_path
from quantide.core.market_time import market_now
from quantide.providers import quote_transport, quote_wire
from quantide.providers.quote_plan import parse_plan
from quantide.providers.workshop import (
    OPEN_RETRIES,
    SYMBOL,
    opening_minute,
    polling_time,
    request_slot,
)


def destination(source: str, symbols: list[str]) -> tuple[str, str]:
    """Freeze a previously approved public subscription, without keys or credentialed feeds."""
    plan = json.loads(source)
    if plan["source"] != "wire" or not 1 <= len(symbols) <= 100:
        raise ValueError("Only public wire plans with 1–100 symbols are supported")
    if not all(SYMBOL.fullmatch(s) for s in symbols) or len(set(symbols)) != len(symbols):
        raise ValueError("Invalid or duplicate symbol")
    host = quote_wire.origin(plan["endpoint"])
    path = plan["endpoint"][len("https://" + host) :]
    if plan["symbol_style"] == "prefix":
        symbols = [s[-2:].lower() + s[:6] for s in symbols]
    return host, path + ",".join(symbols)


def is_session(calendar: Path, day: dt.date) -> bool:
    """Consult the installed market calendar, with no provider requests."""
    frame = pl.read_parquet(calendar, columns=["date", "is_open"])
    return not frame.filter((pl.col("date") == day) & (pl.col("is_open") == 1)).is_empty()


def reserve(db: sqlite3.Connection, slot: str, source: str, symbols: list[str]) -> bool:
    """Claim once across starts, retaining interrupted slots as explicit gaps."""
    with db:
        db.execute("CREATE TABLE IF NOT EXISTS config(id INTEGER PRIMARY KEY, plan, symbols)")
        db.execute(
            "CREATE TABLE IF NOT EXISTS tape(slot TEXT PRIMARY KEY, received, raw BLOB, sha, error)"
        )
        config = (source, json.dumps(symbols))
        db.execute("INSERT OR IGNORE INTO config VALUES(1,?,?)", config)
        if db.execute("SELECT plan,symbols FROM config").fetchone() != config:
            raise ValueError("Cannot mix subscriptions within a day")
        if db.execute("SELECT 1 FROM tape WHERE error='QuoteError' LIMIT 1").fetchone():
            return False
        return (
            db.execute(
                "INSERT OR IGNORE INTO tape(slot,error) VALUES(?, 'interrupted')", (slot,)
            ).rowcount
            == 1
        )


def capture(root: Path, source: str, symbols: list[str], now: dt.datetime) -> None:
    """Persist raw bytes before any parsing. Never publish or call the AI."""
    if not polling_time(now):
        return
    target = destination(source, symbols)
    slot = request_slot(now)
    path = external_runtime_path(root / f"{now.date()}.sqlite3")
    with closing(sqlite3.connect(path)) as db:
        if not reserve(db, slot, source, symbols):
            return
        try:
            raw = quote_transport._get(*target)
            error = ""
        except Exception as exc:
            raw, error = b"", type(exc).__name__
        received = market_now().isoformat(timespec="microseconds")
        with db:
            db.execute(
                "UPDATE tape SET received=?,raw=?,sha=?,error=? WHERE slot=?",
                (received, raw, hashlib.sha256(raw).hexdigest(), error, slot),
            )
        print(received, slot, len(raw), error or "recorded", flush=True)


def _verified_frames(rows: list[tuple]) -> list[tuple[dt.datetime, bytes]]:
    frames = []
    for slot, received, raw, sha, error in rows:
        if error:
            continue
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(f"Damaged frame {slot}")
        frames.append((dt.datetime.fromisoformat(received), raw))
    if not frames:
        raise ValueError("No recorded responses")
    return frames


def _missing_minutes(day: str, rows: list[tuple]) -> list[str]:
    start = dt.datetime.fromisoformat(day)
    present = {row[0][:16] for row in rows}
    minutes = (start + dt.timedelta(minutes=i) for i in range(1440))
    scheduled = {m.isoformat(timespec="minutes") for m in minutes if polling_time(m)}
    return sorted(scheduled - present)


def replay(path: Path, replacement: Path | None = None) -> dict:
    """Rebuild from original timestamps and bytes with the production decoder."""
    from quantide.service import quote_day, quote_replay

    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        source, symbols = db.execute("SELECT plan,symbols FROM config").fetchone()
        rows = db.execute("SELECT slot,received,raw,sha,error FROM tape ORDER BY slot").fetchall()
    frames = _verified_frames(rows)
    state = {"symbols": json.loads(symbols), "day": rows[0][0][:10]}
    plan = parse_plan(replacement.read_text(encoding="utf-8") if replacement else source)
    result = quote_replay._rebuild(plan, state, frames, None)
    issues = {s: quote_day.coverage_issue(v) for s, v in result["assets"].items()}
    return {
        "day": state["day"],
        "frames": len(frames),
        "missing_minutes": _missing_minutes(state["day"], rows),
        "errors": {s: e for s, _, _, _, e in rows if e},
        "coverage_issues": {s: reason for s, reason in issues.items() if reason},
        "assets": result["assets"],
    }


def watch(root: Path, calendar: Path) -> None:
    """Sample the same approved list every session, independently of Studio state."""
    source = (root / "plan.json").read_text(encoding="utf-8")
    symbols = json.loads((root / "symbols.json").read_text(encoding="utf-8"))
    destination(source, symbols)
    print("ready", market_now(), len(symbols), flush=True)
    while True:
        now = market_now()
        if polling_time(now) and is_session(calendar, now.date()):
            capture(root, source, symbols, now)
        current = market_now()
        delay = 60 - current.second
        if opening_minute(current):
            delay = min(s - current.second for s in (*OPEN_RETRIES, 60) if s > current.second)
        time.sleep(max(0.1, delay - current.microsecond / 1e6))


def main() -> None:
    """Run a local recording worker or inspect one archived trading day."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--watch", type=Path)
    mode.add_argument("--replay", type=Path)
    parser.add_argument("--calendar", type=Path)
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    if args.replay:
        result = replay(args.replay, args.plan)
        print(json.dumps(result, ensure_ascii=False))
        if result["coverage_issues"] or result["errors"] or result["missing_minutes"]:
            raise SystemExit(1)
    elif args.calendar:
        os.umask(0o077)
        watch(external_runtime_path(args.watch), args.calendar)
    else:
        parser.error("--watch requires --calendar")


if __name__ == "__main__":
    main()
