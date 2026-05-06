from datetime import UTC, datetime


def utc_now() -> datetime:
    return datetime.now(UTC)


def timestamp_compact() -> str:
    return utc_now().strftime("%Y%m%d_%H%M%S")
