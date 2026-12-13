"""Long-term recruiter preference storage built on LangGraph Store (InMemoryStore)."""

from typing import Any, Dict, Optional, Tuple

from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

PREFERENCES_KEY = "preferences"
PREFERENCES_ALLOWLIST = (
    "preferred_currency",
    "default_location",
    "preferred_work_type",
    "preferred_experience",
)


def create_store() -> BaseStore:
    """Create a LangGraph Store instance (InMemoryStore for local development).

    Note: InMemoryStore is in-process and does not persist across application restarts.
    Swap this factory to a persistent Store backend (e.g. PostgresStore) in production.
    """
    return InMemoryStore()


def _recruiter_namespace(recruiter_id: Optional[str]) -> Tuple[str, str]:
    """Return an isolated namespace tuple per recruiter."""
    cleaned = (recruiter_id or "default_recruiter").strip() or "default_recruiter"
    return ("recruiters", cleaned)


def sanitize_preferences(raw_prefs: Dict[str, Any]) -> Dict[str, Optional[str]]:
    """Keep only allowlisted preference fields; drop secrets, PII, or job data."""
    sanitized: Dict[str, Optional[str]] = {}
    for field in PREFERENCES_ALLOWLIST:
        val = raw_prefs.get(field)
        if isinstance(val, str) and val.strip():
            sanitized[field] = val.strip()
        else:
            sanitized[field] = None
    return sanitized


def get_recruiter_preferences(
    store: Optional[BaseStore],
    recruiter_id: Optional[str],
) -> Dict[str, Optional[str]]:
    """Retrieve saved preferences for a recruiter, or empty defaults if none."""
    if store is None:
        return sanitize_preferences({})
    item = store.get(_recruiter_namespace(recruiter_id), PREFERENCES_KEY)
    if item is None or not isinstance(item.value, dict):
        return sanitize_preferences({})
    return sanitize_preferences(item.value)


def save_recruiter_preferences(
    store: Optional[BaseStore],
    recruiter_id: Optional[str],
    prefs: Dict[str, Any],
) -> Dict[str, Optional[str]]:
    """Save or merge allowlisted preferences for a recruiter in LangGraph Store."""
    existing = get_recruiter_preferences(store, recruiter_id)
    incoming = sanitize_preferences(prefs)
    merged = {
        field: incoming[field] if incoming[field] is not None else existing.get(field)
        for field in PREFERENCES_ALLOWLIST
    }
    if store is not None:
        store.put(_recruiter_namespace(recruiter_id), PREFERENCES_KEY, merged)
    return merged


def clear_recruiter_preferences(
    store: Optional[BaseStore],
    recruiter_id: Optional[str],
) -> None:
    """Delete all saved preferences for a recruiter."""
    if store is not None:
        store.delete(_recruiter_namespace(recruiter_id), PREFERENCES_KEY)
