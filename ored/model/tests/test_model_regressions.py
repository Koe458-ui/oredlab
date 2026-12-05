from __future__ import annotations

import copy
import math

import pytest
import torch
from ored.data.tokenizer import END_OF_TEXT, CharTokenizer, SubwordTokenizer
from ored.inference.generator import complete, generate_text, generate_tokens
from ored.serving.server import ChatModel
from ored.training.trainer import Trainer


class ScriptedModel(torch.nn.Module):
    def __init__(self, vocab, tokens):
        super().__init__()
        self.vocab = vocab
        self.tokens = iter(tokens)
        self.inputs = []

    def forward(self, ids):
        self.inputs.append(ids.clone())
        logits = torch.full((1, ids.size(1), self.vocab), -1000.0)
        logits[:, -1, next(self.tokens)] = 1000.0
        return logits


def test_chat_formats_question_and_preserves_multiline_answer():
    tok = SubwordTokenizer(special_tokens=[END_OF_TEXT])
    chat = ChatModel.__new__(ChatModel)
    chat.tokenizer = tok
    chat.block_size = 128
    chat.device = torch.device("cpu")
    answer = "First.\nSecond."
    chat.model = ScriptedModel(
        tok.vocab_size, tok.encode(answer) + [tok.special_id()] * 30
    )
    assert chat.reply("Why?", max_new_tokens=30) == answer
    assert tok.decode(chat.model.inputs[0][0].tolist()) == "Question: Why?\nAnswer: "


def test_completion_slices_token_ids_not_unknown_prompt_characters():
    tok = CharTokenizer("ab\n")
    model = ScriptedModel(tok.vocab_size, tok.encode("b\n"))
    assert complete(model, tok, "☃a", 8, torch.device("cpu"), 2) == "b"


def test_eos_is_allowed_and_stops_generation():
    tok = SubwordTokenizer(special_tokens=[END_OF_TEXT, "<pad>"])
    model = ScriptedModel(tok.vocab_size, [tok.special_id()] * 5)
    assert generate_text(model, tok, "x", 5, 8, torch.device("cpu"), greedy=True) == "x"
    assert len(model.inputs) == 1


@pytest.mark.parametrize(
    "options",
    [
        {"temperature": float("nan")},
        {"temperature": float("inf")},
        {"top_k": -1},
        {"top_k": True},
        {"top_k": 1.5},
        {"top_p": -0.1},
        {"top_p": 1.1},
        {"top_p": float("nan")},
        {"block_size": 0},
        {"block_size": -1},
        {"max_new_tokens": -1},
        {"max_new_tokens": True},
    ],
)
def test_invalid_generation_options_fail_before_forward(options):
    model = ScriptedModel(3, [1] * 5)
    kw = {"max_new_tokens": 1, "block_size": 8, "greedy": True}
    kw.update(options)
    with pytest.raises(ValueError):
        generate_tokens(model, torch.tensor([[1]]), **kw)
    assert not model.inputs


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("greedy", [True, False])
def test_invalid_distributions_raise_clear_error(bad, greedy):
    class Invalid(torch.nn.Module):
        def forward(self, ids):
            return torch.full((1, ids.size(1), 3), bad)

    with pytest.raises(ValueError, match="logits|finite|distribution"):
        generate_tokens(Invalid(), torch.tensor([[1]]), 1, 8, greedy=greedy)


def test_banning_entire_vocabulary_is_rejected():
    with pytest.raises(ValueError, match="finite|distribution|banned"):
        generate_tokens(
            ScriptedModel(3, [1]),
            torch.tensor([[1]]),
            1,
            8,
            greedy=True,
            banned_ids=[0, 1, 2],
        )


def test_standard_accumulation_matches_full_batch_with_partial_tail(tiny_corpus):
    cfg = copy.deepcopy(tiny_corpus)
    cfg.training.epochs = 1
    cfg.training.grad_clip = 0
    cfg.training.scheduler = "none"
    cfg.data.shuffle_train = False
    cfg.data.batch_size = 3
    cfg.training.grad_accum_steps = 2
    small = Trainer(cfg)
    cfg2 = copy.deepcopy(cfg)
    cfg2.data.batch_size = 6
    cfg2.training.grad_accum_steps = 1
    full = Trainer(cfg2)
    # Force a final accumulation group with unequal micro-batch sizes.
    dataset = torch.utils.data.Subset(small.datasets["train"], range(11))
    for trainer, size in ((small, 3), (full, 6)):
        trainer.loaders["train"] = torch.utils.data.DataLoader(dataset, batch_size=size)
        trainer.epoch = 1
        trainer._train_one_epoch()
    assert small.global_step == full.global_step == 2
    for name, value in full.model.state_dict().items():
        torch.testing.assert_close(
            small.model.state_dict()[name], value, atol=2e-6, rtol=2e-5
        )


def test_schedule_counts_optimizer_updates(tiny_corpus):
    tiny_corpus.training.grad_accum_steps = 3
    trainer = Trainer(tiny_corpus)
    assert trainer.steps_per_epoch == math.ceil(len(trainer.loaders["train"]) / 3)


def test_accumulation_only_synchronizes_at_boundaries(tiny_corpus):
    from contextlib import contextmanager

    tiny_corpus.training.grad_accum_steps = 2
    trainer = Trainer(tiny_corpus)
    dataset = torch.utils.data.Subset(trainer.datasets["train"], range(11))
    trainer.loaders["train"] = torch.utils.data.DataLoader(dataset, batch_size=3)

    class SyncWrapper(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model
            self.deferred = 0

        @contextmanager
        def no_sync(self):
            self.deferred += 1
            yield

        def forward(self, ids):
            return self.model(ids)

    wrapper = SyncWrapper(trainer.model)
    trainer.forward_model = wrapper
    trainer.epoch = 1
    trainer._train_one_epoch()
    assert wrapper.deferred == 2
    assert trainer.global_step == 2


def test_accumulated_dropout_resume_matches_uninterrupted(tiny_corpus, monkeypatch):
    cfg = copy.deepcopy(tiny_corpus)
    cfg.training.grad_accum_steps = 2
    cfg.training.epochs = 1
    cfg.model.dropout = 0.2
    cfg.checkpoint.save_live_every_steps = 1
    full = Trainer(cfg)
    full.fit()
    interrupted_cfg = copy.deepcopy(cfg)
    interrupted_cfg.run_name += "_interrupted"
    interrupted = Trainer(interrupted_cfg)
    save = interrupted.checkpoints.save_live_checkpoint

    class StopTraining(Exception):
        pass

    def stop_after_save(snapshot):
        save(snapshot)
        raise StopTraining()

    monkeypatch.setattr(
        interrupted.checkpoints, "save_live_checkpoint", stop_after_save
    )
    with pytest.raises(StopTraining):
        interrupted.fit()
    interrupted_cfg.training.resume = "live"
    resumed = Trainer(interrupted_cfg)
    resumed.fit()
    assert resumed.global_step == full.global_step
    for name, value in full.model.state_dict().items():
        torch.testing.assert_close(
            resumed.model.state_dict()[name], value, atol=0, rtol=0
        )
