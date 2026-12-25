from langchain_core.tools import tool

SAMPLE_ALERT = {
    "id": "sample-alert-1",
    "title": "Successful login after repeated failures",
    "timestamp": "2026-01-10T09:05:00Z",
    "account": "demo-user",
    "host": "demo-host",
}

LOGIN_EVENTS = (
    ("sample-event-1", "2026-01-10T09:00:00Z", "failure"),
    ("sample-event-2", "2026-01-10T09:01:00Z", "failure"),
    ("sample-event-3", "2026-01-10T09:02:00Z", "failure"),
    ("sample-event-4", "2026-01-10T09:05:00Z", "success"),
)


@tool
def search_login_events(account: str, host: str) -> list[dict[str, str]]:
    """Retrieve synthetic login records for an account and host in the sample case."""
    if account != SAMPLE_ALERT["account"] or host != SAMPLE_ALERT["host"]:
        return []
    return [
        {"id": event_id, "timestamp": timestamp, "outcome": outcome,
         "account": account, "host": host, "source_ip": "192.0.2.10"}
        for event_id, timestamp, outcome in LOGIN_EVENTS
    ]
