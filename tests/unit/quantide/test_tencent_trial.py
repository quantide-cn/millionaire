"""Non-renewable opt-in and HTTP enforcement, without contacting Tencent."""

import datetime
from unittest.mock import Mock

import pytest

from quantide.config.tencent_trial import configure_trial, require_tencent_access, trial_status
from quantide.data.fetchers.tencent import TencentDataFetcher, to_tencent_symbol
from quantide.data.sqlite import db

START = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)


@pytest.fixture(autouse=True)
def isolated_database(tmp_path):
    db.init(tmp_path / "trial.db")
    yield
    db.close()


def test_default_disabled_and_disabling_does_not_start_trial():
    assert not trial_status(START).enabled
    assert not configure_trial(False, START).first_enabled_at


def test_restart_reconfiguration_and_toggling_cannot_renew(tmp_path):
    first = configure_trial(True, START)
    configure_trial(False, START + datetime.timedelta(days=3))
    db.close()
    db._initialized = False
    db.init(tmp_path / "trial.db")
    again = configure_trial(True, START + datetime.timedelta(days=10))
    assert again.expires_at == first.expires_at
    end = START + datetime.timedelta(days=90)
    assert again.expires_at == end.isoformat()
    assert trial_status(end - datetime.timedelta(microseconds=1)).enabled
    assert not trial_status(end).enabled
    with pytest.raises(ValueError, match="演示期已结束"):
        configure_trial(True, end + datetime.timedelta(days=1))
    assert not trial_status(START).enabled  # expiry remains sticky after clock rollback


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("day", [20, 30, 31])
def test_upgrade_extends_only_unexpired_trials_from_original_start(enabled, day):
    configure_trial(True, START)
    old_end = START + datetime.timedelta(days=30)
    with db.db.conn:
        db.db.conn.execute(
            "UPDATE tencent_trial SET enabled=?, expires_at=? WHERE id=1",
            (enabled, old_end.isoformat()),
        )
    now = START + datetime.timedelta(days=day)
    status = trial_status(now)
    assert status.first_enabled_at == START.isoformat()
    assert status.enabled == (enabled and day < 30)
    assert status.expired == (day >= 30)
    if day < 30:
        assert status.expires_at == (START + datetime.timedelta(days=90)).isoformat()
        assert (
            configure_trial(True, START + datetime.timedelta(days=60)).expires_at
            == status.expires_at
        )
    else:
        assert status.expires_at == old_end.isoformat()
        assert trial_status(START).expired
        with pytest.raises(ValueError, match="演示期已结束"):
            configure_trial(True, now)


def test_http_is_blocked_before_any_network_request():
    session = Mock()
    fetcher = TencentDataFetcher(session=session)
    assert fetcher.fetch_quote_snapshot(["000001.SZ"]) == {}
    session.get.assert_not_called()


@pytest.mark.parametrize(
    "asset,expected",
    [
        ("920000.BJ", "bj920000"),
        ("000001.SH", "sh000001"),
        ("000001.SZ", "sz000001"),
        ("830001.BJ", "bj830001"),
    ],
)
def test_exchange_mapping(asset, expected):
    assert to_tencent_symbol(asset) == expected


def test_expired_trial_still_rejects_access_and_http(monkeypatch):
    configure_trial(True, START)
    expired = START + datetime.timedelta(days=90)
    monkeypatch.setattr(
        "quantide.config.tencent_trial.trial_status",
        lambda now=None: trial_status(expired),
    )
    session = Mock()
    fetcher = TencentDataFetcher(session=session)
    with pytest.raises(PermissionError):
        require_tencent_access()
    assert fetcher.fetch_quote_snapshot(["000001.SZ"]) == {}
    session.get.assert_not_called()
