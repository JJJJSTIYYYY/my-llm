"""Shared token accounting carried as Usage throughout the conversion pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field, fields


@dataclass(slots=True)
class Usage:
    """Reported token counters shared by encoders, stream state and decoders.

    All counters are optional nonnegative integers; booleans are not counts.
    input includes protocol-defined cache additions, while cached and cache_write
    retain their independently reported portions. total remains None when absent.
    Native decoders own any protocol-specific total defaults.

    Models are mutable. Message results, stream state and instance accessors own
    independent copies. to_record/from_record are flat serialization boundaries,
    not an intermediate representation used while generating or converting.
    """

    input: int | None = None
    output: int | None = None
    total: int | None = None
    cached: int | None = None
    reasoning: int | None = None
    cache_write: int | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        """Reject malformed counters when constructing a Usage value."""
        for counter in fields(self):
            value = getattr(self, counter.name)
            if value is not None and (
                not isinstance(value, int) or isinstance(value, bool) or value < 0
            ):
                raise ValueError(f"{counter.name} must be a nonnegative integer or None")

    @classmethod
    def from_record(cls, value: dict | None) -> Usage | None:
        """Read a flat serialized record; malformed optional accounting returns None.

        Unknown keys are ignored and absent fields stay None. An empty record
        restores an empty Usage model. Grouped or native protocol counts are not
        accepted here; native formats belong to their protocol encoders.
        """
        if not isinstance(value, dict):
            return None
        try:
            return cls(
                **{
                    counter.name: value[counter.name]
                    for counter in fields(cls)
                    if counter.name in value
                }
            )
        except ValueError:
            return None

    def to_record(self) -> dict[str, int]:
        """Serialize reported counters as flat fields, omitting None values."""
        return {
            counter.name: value
            for counter in fields(self)
            if (value := getattr(self, counter.name)) is not None
        }
