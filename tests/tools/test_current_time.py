"""current_time: the present moment in UTC, ISO 8601."""

from datetime import UTC, datetime, timedelta


def test_returns_now_in_utc(registry):
    before = datetime.now(UTC)
    result = registry.execute("current_time", {})
    after = datetime.now(UTC)

    assert result.ok
    moment = datetime.fromisoformat(result.content)
    assert moment.utcoffset() == timedelta(0)
    assert before <= moment <= after


def test_unknown_arguments_are_refused(registry):
    assert registry.risk_of("current_time").value == "low"
    result = registry.execute("current_time", {"timezone": "Europe/Madrid"})
    assert not result.ok and result.content.startswith("Invalid input for current_time")
