from __future__ import annotations

import copy
import itertools
import json
import os
import random
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import test_ored50m
import test_security
import torch
from ored.data.text_dataset import TextDataset
from ored.data.token_shards import (
    BuildSettings,
    ShardError,
    TokenWindowDataset,
    validate_manifest,
)
from ored.data.tokenizer import SubwordTokenizer, _to_symbols
from ored.learning import InMemoryStore, approve, build_candidates
from ored.learning.dataset import DatasetError, DatasetSpec, export
from ored.storage.objects import publish_token_dataset
from ored.training.best_checkpoint import BestCheckpoint
from ored.utils.checkpoint import write_payload
from test_checkpoint_store import FakeBucket
from test_learning import conversation_with

server = test_security.server
shards = test_ored50m.shards
artifact = test_ored50m.artifact
tokenizer = test_ored50m.tokenizer


def reference_encode(tokenizer, word):
    pieces = list(_to_symbols(word))
    while len(pieces) > 1:
        choices = [
            (tokenizer.ranks[(a, b)], i)
            for i, (a, b) in enumerate(itertools.pairwise(pieces))
            if (a, b) in tokenizer.ranks
        ]
        if not choices:
            break
        _, i = min(choices)
        pieces[i : i + 2] = [pieces[i] + pieces[i + 1]]
    return [tokenizer.stoi[p] for p in pieces]


def test_long_bpe_matches_original_ids():
    rng = random.Random(7)
    tokenizer = SubwordTokenizer.from_text(
        "abacaba café 你好 aaaaaaaaaaaaaaaaaaa " * 30, vocab_size=300
    )
    words = ["a" * 3000, "abacaba" * 80, "你好" * 150, "café" * 150]
    words += ["".join(rng.choices("abcé你", k=200)) for _ in range(30)]
    original = tokenizer.to_dict()
    for word in words:
        assert tokenizer._encode_word(word) == reference_encode(tokenizer, word)
    assert tokenizer.to_dict() == original


@pytest.mark.parametrize(
    "path", ["../outside", "/tmp/outside", "train/../../outside", r"train\outside"]
)
def test_manifest_rejects_escaping_paths(shards, path):
    directory, manifest, *_ = shards
    manifest = copy.deepcopy(manifest)
    manifest["shards"][0]["path"] = path
    with pytest.raises(ShardError, match="unsafe"):
        validate_manifest(manifest, directory)


def test_manifest_rejects_duplicates(shards):
    directory, manifest, *_ = shards
    manifest = copy.deepcopy(manifest)
    manifest["shards"].append(manifest["shards"][0])
    with pytest.raises(ShardError, match="duplicate"):
        validate_manifest(manifest, directory)


def test_token_window_rejects_out_of_vocab(shards):
    directory, manifest, *_ = shards
    dataset = TokenWindowDataset(directory, manifest, "train", 4, 4)
    data = np.memmap(directory / dataset.paths[0], dtype="<u2", mode="r+")
    data[0] = manifest["tokenizer"]["vocab_size"]
    data.flush()
    with pytest.raises(ShardError, match="invalid tokens"):
        dataset[0]


@pytest.mark.parametrize(
    "fractions",
    [
        {"train": float("nan"), "val": 0, "test": 0},
        {"train": 1.2, "val": -0.2, "test": 0},
    ],
)
def test_invalid_split_fractions(fractions):
    with pytest.raises(ShardError):
        BuildSettings("text", None, fractions=fractions).validate()


def test_existing_r2_shard_needs_matching_hash(shards, tmp_path):
    directory, manifest, *_ = shards
    store = FakeBucket()
    entry = manifest["shards"][0]
    bad = tmp_path / "bad.bin"
    bad.write_bytes(b"\xff" * entry["bytes"])
    store.upload(bad, "dataset/" + entry["path"])
    from ored.learning.store import StoreError

    with pytest.raises(StoreError, match="different content"):
        publish_token_dataset(store, directory, "dataset", log=lambda _: None)


@pytest.mark.parametrize("body", [[], None, 4, {"message": []}, {"message": 4}])
def test_http_rejects_nonstring_messages(server, body):
    assert (
        test_security.request(
            server + "/chat", json.dumps(body).encode(), test_security.KEY
        )[0]
        == 400
    )


def test_http_rejects_unknown_route(server):
    assert test_security.request(server + "/unknown", token=test_security.KEY)[0] == 404


def test_http_hides_internal_errors(server, monkeypatch):
    def broken(*args):
        raise RuntimeError("private filesystem detail")

    monkeypatch.setattr(test_security.EchoChat, "reply", broken)
    status, body = test_security.request(server, token=test_security.KEY)
    assert status == 500 and body == {"error": "Inference failed"}


def test_checkpoint_concurrent_writes_are_atomic(tmp_path, monkeypatch):
    original = torch.save
    barrier = threading.Barrier(2)

    def synchronized_save(payload, handle):
        original(payload, handle)
        barrier.wait(timeout=10)

    monkeypatch.setattr(torch, "save", synchronized_save)
    target = tmp_path / "live.pt"
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda i: write_payload(target, {"value": i}), range(2)))
    assert torch.load(target, weights_only=True)["value"] in (0, 1)
    assert list(tmp_path.iterdir()) == [target]


def test_checkpoint_constructor_preserves_active_writer(tmp_path):
    active = tmp_path / f"best.pt.tmp-{os.getpid()}-active"
    active.write_bytes(b"in progress")
    BestCheckpoint(tmp_path)
    assert active.exists()


def test_learning_export_counts_conversations(tmp_path):
    store = InMemoryStore()
    conv = conversation_with(
        store, [(f"question {i} here", f"answer {i} here") for i in range(20)]
    )
    for candidate in store.add_candidates(
        build_candidates(conv.id, store.messages_for(conv.id))
    ):
        approve(store, candidate, reviewer="admin", dataset_tag="v1")
    with pytest.raises(DatasetError, match="conversations"):
        export(
            store, DatasetSpec("v1", min_examples=10, min_conversations=10), tmp_path
        )


def test_learning_export_keeps_conversation_together(tmp_path):
    store = InMemoryStore()
    source = {}
    for c in range(5):
        conv = conversation_with(
            store,
            [(f"question {c} {i} here", f"answer {c} {i} here") for i in range(8)],
        )
        for candidate in store.add_candidates(
            build_candidates(conv.id, store.messages_for(conv.id))
        ):
            example = approve(store, candidate, reviewer="admin", dataset_tag="v1")
            source[example.id] = conv.id
    report = export(
        store, DatasetSpec("v1", min_examples=10, min_conversations=5), tmp_path
    )
    groups = {"train": set(), "val": set()}
    for line in report.path.read_text().splitlines():
        row = json.loads(line)
        groups[row["split"]].add(source[row["example_id"]])
    assert groups["train"] and groups["val"]
    assert not groups["train"] & groups["val"]


def test_text_windows_do_not_allocate_all_offsets():
    dataset = TextDataset(torch.arange(10000), 8, 1)
    assert isinstance(dataset.starts, range)
    torch.testing.assert_close(dataset[-1][1], torch.arange(9992, 10000))


def test_supabase_reads_pages_beyond_server_cap(monkeypatch):
    from urllib.parse import parse_qs, urlsplit

    from ored.learning.records import TrainingExample
    from ored.learning.supabase_store import SupabaseStore

    store = SupabaseStore("https://example.invalid", "test")
    rows = [
        {
            "id": str(i),
            "candidate_id": "c",
            "prompt": "p",
            "response": "r",
            "dataset_tag": "v1",
        }
        for i in range(7)
    ]

    def call(method, path):
        query = parse_qs(urlsplit(path).query)
        assert "id.asc" in query["order"][0]
        offset = int(query.get("offset", ["0"])[0])
        return rows[offset : offset + 2]

    monkeypatch.setattr(store, "_call", call)
    assert len(store._select(TrainingExample)) == 7


def test_snapshot_refuses_input_leakage(tmp_path):
    from ored.data.snapshot import SnapshotError, _Writer
    from ored.data.training_data import split_of
    from test_training_data import row

    fractions = {"train": 0.5, "val": 0.25, "test": 0.25}
    writer = _Writer(tmp_path, 1337, fractions, 32)
    first = row(
        type="qna",
        category="general",
        input="same question",
        output="one answer",
        metadata={"group": "0"},
    )
    first_split = split_of("group:0", 1337, fractions)
    second_group = next(
        str(i)
        for i in range(1, 100)
        if split_of("group:" + str(i), 1337, fractions) != first_split
    )
    second = row(
        type="qna",
        category="general",
        input="same question",
        output="other answer",
        metadata={"group": second_group},
    )
    try:
        writer.add(first)
        with pytest.raises(SnapshotError, match="different splits"):
            writer.add(second)
    finally:
        writer.close()


def test_distributed_signature_checks_content(tiny_lm_cfg):
    from types import SimpleNamespace

    from ored.distributed.trainer import DistributedTrainer

    dataset = TextDataset(torch.arange(20), 4, 4)
    trainer = SimpleNamespace(
        datasets={"train": dataset, "val": dataset, "test": dataset},
        task=SimpleNamespace(checkpoint_extra=dict),
    )
    before = DistributedTrainer.data_signature(trainer)
    dataset.token_ids[0] = 99
    assert DistributedTrainer.data_signature(trainer) != before


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1])
def test_invalid_training_numbers_rejected(value):
    from ored.config import TrainingConfig

    for field in ("learning_rate", "weight_decay", "grad_clip"):
        cfg = TrainingConfig()
        setattr(cfg, field, value)
        with pytest.raises(ValueError):
            cfg.validate()


def test_r2_upload_streams_file(tmp_path, monkeypatch):
    from pathlib import Path

    from ored.learning.r2 import R2Store

    path = tmp_path / "model.pt"
    path.write_bytes(b"weights" * 100)
    store = R2Store("acct", "id", "secret")

    def request(method, key, data, payload_sha256, headers):
        assert hasattr(data, "read")
        assert data.read() == b"weights" * 100
        assert int(headers["content-length"]) == 700
        assert len(payload_sha256) == 64

    monkeypatch.setattr(store, "_request", request)
    monkeypatch.setattr(
        Path, "read_bytes", lambda _: pytest.fail("whole-file allocation")
    )
    store.upload(path, "model.pt")


@pytest.mark.parametrize("temperature", [1e-300, 1e300])
def test_extreme_finite_temperature_is_valid(temperature):
    from ored.inference.generator import generate_tokens
    from test_model_regressions import ScriptedModel

    model = ScriptedModel(3, [1])
    result = generate_tokens(model, torch.tensor([[0]]), 1, 4, temperature=temperature)
    assert result.shape == (1, 2)


def test_nonfinite_gradients_do_not_update_weights():
    from ored.training.gpu import make_scaler, optimizer_step

    param = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = torch.optim.SGD([param], lr=0.1)
    param.grad = torch.tensor([float("nan")])
    with pytest.raises(RuntimeError, match="non-finite"):
        optimizer_step(make_scaler(False), optimizer)
    assert param.item() == 1.0


def test_distributed_cli_validates_token_shards_before_start(monkeypatch):
    from ored.distributed.cli import build_parser, cmd_train
    from ored.distributed.env import DistEnv

    args = build_parser().parse_args(
        ["train", "--config", str(test_ored50m.CONFIG_50M)]
    )
    monkeypatch.setattr(
        DistEnv, "init", lambda _: pytest.fail("must validate before networking")
    )
    with pytest.raises(ValueError, match="single-GPU"):
        cmd_train(args)


def test_evaluation_uses_checkpoint_tokenizer_and_batch_limit(tiny_lm_cfg, monkeypatch):
    from ored.evaluation import lm_evaluator

    token = object()
    dataset = TextDataset(torch.arange(12) % 3, 2, 2)

    def build(cfg, tokenizer=None):
        assert tokenizer is token
        return {"val": dataset}, tokenizer

    monkeypatch.setattr(lm_evaluator, "build_text_datasets", build)
    tiny_lm_cfg.data.batch_size = 1

    def model(ids):
        assert ids.size(0) == 1
        return torch.zeros(*ids.shape, 3)

    result = lm_evaluator.measure_splits(
        model, tiny_lm_cfg, torch.device("cpu"), ["val"], token
    )
    assert result["val"]["tokens"] == len(dataset) * 2


def test_evaluation_does_not_hide_damaged_shards(monkeypatch, tiny_lm_cfg):
    from ored.evaluation import lm_evaluator

    def broken(*args):
        raise ShardError("corrupt")

    monkeypatch.setattr(lm_evaluator, "measure_token_shards", broken)
    with pytest.raises(ShardError, match="corrupt"):
        lm_evaluator.evaluate_token_model(
            None,
            None,
            tiny_lm_cfg,
            {"device": torch.device("cpu"), "tokenizer_info": {}},
            0,
            1,
            1,
        )


def test_raw_fetch_refuses_parent_paths(tmp_path):
    from types import SimpleNamespace

    from ored.storage.raw import fetch_raw

    store = SimpleNamespace(list_objects=lambda _: {"raw/../../escape": 5})
    with pytest.raises(ShardError, match="unsafe"):
        fetch_raw(store, "raw", tmp_path)


def test_candidate_status_round_trips_from_supabase():
    from ored.learning.records import CandidateStatus, LearningCandidate
    from ored.learning.review import ReviewError, _move
    from ored.learning.supabase_store import SupabaseStore

    candidate = SupabaseStore._build(LearningCandidate, {"status": "withdrawn"})
    assert candidate.status is CandidateStatus.WITHDRAWN
    with pytest.raises(ReviewError, match="cannot move"):
        _move(candidate, CandidateStatus.APPROVED, "admin", "")


def test_withdrawn_example_is_not_exported(tmp_path):
    from ored.learning.review import withdraw

    store = InMemoryStore()
    conv = conversation_with(store, [("question here", "answer here")])
    candidate = store.add_candidates(
        build_candidates(conv.id, store.messages_for(conv.id))
    )[0]
    approve(store, candidate, reviewer="admin", dataset_tag="v1")
    withdraw(store, candidate, reviewer="admin")
    with pytest.raises(DatasetError, match="0 approved examples"):
        export(store, DatasetSpec("v1", min_examples=1, min_conversations=1), tmp_path)


def test_raw_fetch_preserves_distinct_folders(tmp_path):
    from types import SimpleNamespace

    from ored.storage.raw import fetch_raw

    values = {"a/same.txt": b"one", "b/same.txt": b"two"}

    def download(key, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(values[key])

    store = SimpleNamespace(
        list_objects=lambda _: {k: len(v) for k, v in values.items()}, download=download
    )
    fetch_raw(store, "", tmp_path, log=lambda _: None)
    assert (tmp_path / "a/same.txt").read_bytes() == b"one"
    assert (tmp_path / "b/same.txt").read_bytes() == b"two"


def test_complete_cli_honors_token_budget(monkeypatch, tiny_lm_cfg):
    from ored.inference import generate_cli

    monkeypatch.setattr(
        generate_cli,
        "load_language_model",
        lambda *args: (None, None, tiny_lm_cfg, {"device": "cpu"}),
    )

    def complete(*args, max_new_tokens):
        assert max_new_tokens == 17
        return "answer"

    monkeypatch.setattr(generate_cli, "complete", complete)
    assert (
        generate_cli.main(["--complete", "Question", "--tokens", "17", "--quiet"]) == 0
    )


def test_ask_cli_requests_full_token_continuation(monkeypatch):
    from types import SimpleNamespace

    from ored.inference import predictor

    args = SimpleNamespace(
        ask=["Why?"],
        ask_type="qna",
        tokens=12,
        text=None,
        a=None,
        b=None,
        pairs=[],
        interactive=False,
    )
    model = SimpleNamespace(model=None, tokenizer=None, block_size=16, device="cpu")

    def generate(*args, **kwargs):
        assert args[2] == "Question: Why?\nAnswer: "
        assert kwargs["continuation_only"]
        assert not kwargs.get("stop_on_newline")
        return "First.\nSecond."

    monkeypatch.setattr(predictor, "generate_text", generate)
    assert predictor._run_language_model(model, args) == 0
