"""Core types for segment-aware KV cache management."""
from __future__ import annotations
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from enum import Enum

class SegmentType(str, Enum):
    SYSTEM = "system"
    TOOLS = "tools"
    USER = "user"
    REASONING = "reasoning"
    TOOL_CALL = "tool_call"
    TOOL_OBSERVATION = "tool_observation"
    UNKNOWN = "unknown"

@dataclass(kw_only=True)
class SegmentSecurityLabels:
    """Annotations supplied by the harness or server, never inferred from text."""

    trust_level: str | None = None
    content_type: str | None = None
    provenance_origin: str | None = None
    label_confidence: float | None = None
    sensitivity: str | None = None

    def __post_init__(self) -> None:
        for name in ("trust_level", "content_type", "provenance_origin", "sensitivity"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a nonempty string or null")
        value = self.label_confidence
        if value is not None and (type(value) not in (int, float) or not 0 <= value <= 1):
            raise ValueError("label_confidence must be between 0 and 1 or null")

    @staticmethod
    def from_record(record: Mapping[str, object]) -> dict[str, object]:
        return {label.name: record[label.name] for label in fields(SegmentSecurityLabels)
                if label.name in record}


@dataclass
class Segment(SegmentSecurityLabels):
    """A semantic span of agent context."""
    segment_id: str
    segment_type: SegmentType
    start_token: int
    end_token: int
    turn: int = 0
    importance: float = 1.0
    text_preview: str = ""
    @property
    def token_count(self) -> int:
        return max(0, self.end_token - self.start_token)

@dataclass
class KVBlockRef:
    """Reference to a physical KV block (scaffold; engine adapter fills real ids)."""
    block_id: int
    segment_id: str
    num_tokens: int
    dtype: str = "fp8"
    location: str = "unified"  # unified | nvme | evicted
    ref_count: int = 1
    metadata: dict = field(default_factory=dict)
    @property
    def approx_bytes(self) -> int:
        bytes_per_elem = {"fp16": 2, "bf16": 2, "fp8": 1, "int4": 0.5}.get(self.dtype, 2)
        # TODO: replace with model-specific layers/kv_heads/head_dim accounting.
        return int(self.num_tokens * bytes_per_elem)
