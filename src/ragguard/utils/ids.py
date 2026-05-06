from ragguard.utils.hashing import short_hash
from ragguard.utils.time import timestamp_compact


def make_run_id(name: str, seed: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in name.lower())
    return f"{safe}_{timestamp_compact()}_{short_hash(seed, 6)}"


def make_comparison_id(base_run_id: str, candidate_run_id: str) -> str:
    return f"cmp_{short_hash(base_run_id + candidate_run_id, 10)}"
