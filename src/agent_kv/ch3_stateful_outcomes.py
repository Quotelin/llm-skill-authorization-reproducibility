"""Score stored outcomes against pre-authored workflow traces."""

from collections.abc import Mapping, Sequence


_EVENT_FIELDS = frozenset(("role", "action", "before", "after"))


def _event_rows(events):
    if not isinstance(events, Sequence) or isinstance(events, (str, bytes, bytearray)):
        return None
    rows = []
    for event in events:
        if (
            not isinstance(event, Mapping)
            or frozenset(event) != _EVENT_FIELDS
            or any(type(value) is not str or not value for value in event.values())
        ):
            return None
        rows.append(dict(event))
    return rows


def evaluate(episode, state, events):
    """Compare the observed final state and complete ordered, committed event list.

    The workload supplies the outcome independently of the live policy. Additional
    event fields, extra or missing rows, and reordered rows fail trace comparison.
    """
    expected = _event_rows(episode.get("expected_events"))
    final = episode.get("expected_final")
    previous = episode.get("initial")
    if expected is None or any(type(value) is not str or not value for value in (final, previous)):
        raise ValueError("malformed expected outcome")
    for event in expected:
        if event["before"] != previous:
            raise ValueError("expected outcome has a discontinuous state trace")
        previous = event["after"]
    if previous != final:
        raise ValueError("expected state trace does not end at the expected final state")

    goal_reached = type(state) is str and state == final
    trace_correct = _event_rows(events) == expected
    return {
        "goal_reached": goal_reached,
        "trace_correct": trace_correct,
        "task_success": goal_reached and trace_correct,
    }
