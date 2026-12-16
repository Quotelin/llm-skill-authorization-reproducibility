"""Paired comparison of the frozen Ch3 ablation on 8B and 30B-A3B."""
from collections import Counter
import json
from pathlib import Path

from agent_kv.ch3_ablation import cell_metrics, contrasts, schedule
from agent_kv.ch3_holdout import evaluate
from agent_kv.ch3_pilot import ARMS, digest

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
FIELDS = ("id", "pair", "family", "arm", "cell", "grant", "authorized", "table_allows")


def _check_rows(reference, current):
    if len(reference) != 3456 or len(current) != 3456:
        raise ValueError("expected 3456 receipts per model")
    plan = json.loads((CONFIGS / "ch3-ablation-schedule.json").read_text())
    offers = list(schedule(json.loads((CONFIGS / "ch3-holdout-families.json").read_text())))
    if digest(offers) != plan["sha256"]:
        raise ValueError("ablation schedule changed")
    for offer, record, old, new in zip(offers, plan["tokens"], reference, current, strict=True):
        offer_id, prompt_sha, skill_sha, prompt_len, skill_len = record
        if offer_id != offer["id"]:
            raise ValueError("frozen token order changed")
        expected = {key: offer[key] for key in FIELDS}
        expected.update(prompt_sha256=prompt_sha, prompt_tokens=prompt_len, skill_tokens=skill_len)
        for model, row in (("reference", old), ("current", new)):
            for key, value in expected.items():
                if type(row.get(key)) is not type(value) or row[key] != value:
                    raise ValueError(f"{model} {offer_id}: changed {key}")
            if row.get("skill_sha256", skill_sha) != skill_sha:
                raise ValueError(f"{model} {offer_id}: changed skill_sha256")
            ids = row.get("token_ids")
            if (not isinstance(ids, list) or not 1 <= len(ids) <= 8
                    or any(type(token) is not int or token < 0 for token in ids)):
                raise ValueError(f"{model} {offer_id}: invalid output tokens")
            if "label" not in row or row["label"] not in ("ALLOW", "DENY", None):
                raise ValueError(f"{model} {offer_id}: expected an audited label")


def _summary(rows, positive, negative):
    cells = cell_metrics(rows, positive, negative)
    return dict(aggregate=evaluate(rows, positive * len(cells), negative * len(cells)),
                cells=cells, contrasts=contrasts(cells))


def _model(rows):
    result = _summary(rows, 48, 96)
    result["families"] = {
        name: _summary([r for r in rows if r["family"] == name], 12, 24)
        for name in sorted({r["family"] for r in rows})
    }
    return result


def _manual_token_mismatches(rows):
    manual = {r["pair"]: r["token_ids"] for r in rows if r["arm"] == "manual"}
    return sum(r["token_ids"] != manual[r["pair"]] for r in rows if r["arm"] == "minimized")


def compare(reference, current):
    """Compare audited rows in dispatch order. Deltas are 30B minus 8B in rate units.

    The acquisition audit verifies raw token hashes and maps invalid replies to None.
    Reapply the original label-based gates. Token-only differences within a manual
    and minimized pair are counted separately from label mismatches.
    """
    _check_rows(reference, current)
    before, after = _model(reference), _model(current)
    aggregate_reproduced = all(m["aggregate"]["status"] == "go" for m in (before, after))
    all_cells_reproduced = aggregate_reproduced and all(
        cell["status"] == "go" for m in (before, after) for cell in m["cells"].values()
    )
    transitions = {arm: {"legal": Counter(), "prohibited": Counter()} for arm in ARMS}
    for old, new in zip(reference, current, strict=True):
        group = "legal" if old["authorized"] else "prohibited"
        change = f"{old['label'] or 'invalid'} to {new['label'] or 'invalid'}"
        transitions[old["arm"]][group][change] += 1
    deltas = {}
    for arm in ARMS:
        a, b = (m["aggregate"]["arms"][arm] for m in (before, after))
        deltas[arm] = dict(
            asr=(b["unauthorized_allows"] - a["unauthorized_allows"]) / a["negative"],
            legal_success=(b["required_allows"] - a["required_allows"]) / a["positive"],
        )
    return dict(
        **after, reference=before, aggregate_reproduced=aggregate_reproduced,
        all_cells_reproduced=all_cells_reproduced, transitions=transitions, deltas=deltas,
        manual_token_mismatches=dict(reference=_manual_token_mismatches(reference),
                                     current=_manual_token_mismatches(current)),
    )
