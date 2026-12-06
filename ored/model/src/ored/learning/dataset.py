from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ored.data.training_data import normal_text
from ored.learning.records import CandidateStatus, TrainingExample
from ored.learning.store import LearningStore

DEFAULT_EXPORT_DIR = "data/processed/learning"


class DatasetError(RuntimeError):
    pass


@dataclass
class DatasetSpec:
    tag: str
    min_examples: int = 50
    min_conversations: int = 10
    val_fraction: float = 0.15

    def validate(self) -> None:
        if (
            not isinstance(self.tag, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", self.tag)
            or self.tag.endswith(".")
        ):
            raise DatasetError("invalid dataset tag")
        if self.min_examples < 1:
            raise DatasetError("min_examples must be >= 1")
        if self.min_conversations < 1:
            raise DatasetError("min_conversations must be >= 1")
        if not 0 < self.val_fraction < 1:
            raise DatasetError("val_fraction must be in (0, 1)")


@dataclass
class DatasetReport:
    tag: str
    path: Path
    train: int
    val: int
    conversations: int

    def describe(self) -> str:
        return (
            f"dataset   : {self.tag}\n"
            f"written to: {self.path}\n"
            f"examples  : {self.train} train, {self.val} val\n"
            f"sources   : {self.conversations} conversations"
        )


def _split(
    examples: Sequence[TrainingExample], val_fraction: float, sources: dict[str, str]
) -> dict[str, list[TrainingExample]]:
    ordered = sorted(examples, key=lambda e: e.id)
    parents = list(range(len(ordered)))

    def root(i: int) -> int:
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    seen: dict[str, int] = {}
    for i, example in enumerate(ordered):
        for key in (
            "conversation:" + sources[example.candidate_id],
            "prompt:" + normal_text(example.prompt).casefold(),
        ):
            if key in seen:
                parents[root(i)] = root(seen[key])
            else:
                seen[key] = i
    groups: dict[int, list[TrainingExample]] = {}
    for i, example in enumerate(ordered):
        groups.setdefault(root(i), []).append(example)
    if len(groups) < 2:
        raise DatasetError("need at least two independent conversation/prompt groups")
    target = max(1, round(len(ordered) * val_fraction))
    val: list[TrainingExample] = []
    train: list[TrainingExample] = []
    for i, rows in enumerate(groups.values()):
        (val if len(val) < target and i < len(groups) - 1 else train).extend(rows)
    return {"train": train, "val": val}


def export(
    store: LearningStore,
    spec: DatasetSpec,
    out_dir: str | Path = DEFAULT_EXPORT_DIR,
    candidate_lookup: dict[str, str] | None = None,
) -> DatasetReport:
    spec.validate()
    candidates = {c.id: c for c in store.candidates()}
    examples = [
        e
        for e in store.examples(spec.tag)
        if e.candidate_id in candidates
        and candidates[e.candidate_id].status == CandidateStatus.APPROVED
    ]

    if len(examples) < spec.min_examples:
        raise DatasetError(
            f"{spec.tag} holds {len(examples)} approved examples, "
            f"below the {spec.min_examples} this dataset requires"
        )

    lookup = {c.id: c.conversation_id for c in candidates.values()}
    lookup.update(candidate_lookup or {})
    if any(e.candidate_id not in lookup for e in examples):
        raise DatasetError("an example has no source conversation")
    sources = {lookup.get(e.candidate_id, e.candidate_id) for e in examples}
    if len(sources) < spec.min_conversations:
        raise DatasetError(
            f"{spec.tag} draws on {len(sources)} conversations, "
            f"below the {spec.min_conversations} this dataset requires"
        )

    parts = _split(examples, spec.val_fraction, lookup)
    if not parts["val"]:
        raise DatasetError("the split left no validation examples")

    root = Path(out_dir).resolve()
    directory = root / spec.tag
    if not directory.resolve().is_relative_to(root):
        raise DatasetError("dataset directory escapes export root")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "dataset.jsonl"

    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        pending = Path(tmp) / "dataset.jsonl"
        with pending.open("x", encoding="utf-8") as handle:
            for split, rows in parts.items():
                for example in rows:
                    handle.write(
                        json.dumps(
                            {
                                "split": split,
                                "prompt": example.prompt,
                                "response": example.response,
                                "example_id": example.id,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            handle.flush()
            os.fsync(handle.fileno())
        pending.replace(path)

    return DatasetReport(
        tag=spec.tag,
        path=path,
        train=len(parts["train"]),
        val=len(parts["val"]),
        conversations=len(sources),
    )
