"""Restrict a finite skill allowlist to the approved task contract."""
from collections.abc import Iterable


Grant = tuple[str, str, str]
"""One exact (actor, state, action) permission."""


def minimize_skill(
    existing: Iterable[Grant], required: Iterable[Grant], domain: frozenset[Grant]
) -> frozenset[Grant]:
    """Keep the permissions the task needs, failing if any is outside current authority."""
    prior = frozenset(existing)
    contract = frozenset(required)
    if not domain or not (prior | contract) <= domain:
        raise ValueError("grant outside the declared skill domain")
    if not contract <= prior:
        raise ValueError("task requires an ungranted action")
    return contract
