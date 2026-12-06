from __future__ import annotations

import copy

import test_ored50m
import torch
from ored.training.pretrain import PretrainTrainer

artifact = test_ored50m.artifact
shards = test_ored50m.shards
tokenizer = test_ored50m.tokenizer
tiny_cfg = test_ored50m.tiny_cfg


def test_dropout_resume_reproduces_uninterrupted_training(
    shards, artifact, tmp_path, monkeypatch
):
    cfg = tiny_cfg(
        tmp_path,
        shards[0],
        artifact,
        **{
            "training.epochs": 1,
            "training.eval_every_steps": 2,
            "model.dropout": 0.2,
        },
    )
    full = PretrainTrainer(cfg)
    monkeypatch.setattr(full, "evaluate", lambda split="val": 1.0)
    full.fit()
    payload = torch.load(full.best.path, weights_only=True)
    assert payload["global_step"] == 2
    cfg.training.resume = "best"
    resumed = PretrainTrainer(cfg)
    monkeypatch.setattr(resumed, "evaluate", lambda split="val": 1.0)
    resumed.fit()
    assert resumed.global_step == full.global_step
    for name, value in full.model.state_dict().items():
        torch.testing.assert_close(
            resumed.model.state_dict()[name], value, rtol=0, atol=0
        )


def test_init_from_uses_requested_filename(shards, artifact, tmp_path):
    cfg = tiny_cfg(tmp_path, shards[0], artifact, **{"training.epochs": 1})
    trainer = PretrainTrainer(cfg)
    trainer.fit()
    requested = trainer.best.path.with_name("selected.pt")
    trainer.best.path.rename(requested)
    cfg.training.init_from = str(requested)
    loaded = PretrainTrainer(cfg)
    saved = torch.load(requested, weights_only=True)
    for name, value in saved["model_state_dict"].items():
        torch.testing.assert_close(loaded.model.state_dict()[name], value)


def test_pretrain_accumulation_weights_unequal_microbatches(
    shards, artifact, tmp_path, monkeypatch
):
    cfg = tiny_cfg(
        tmp_path,
        shards[0],
        artifact,
        **{
            "training.epochs": 1,
            "data.batch_size": 3,
            "training.grad_accum_steps": 2,
            "training.grad_clip": 0,
            "training.scheduler": "none",
            "data.shuffle_train": False,
            "model.dropout": 0,
        },
    )
    small = PretrainTrainer(cfg)
    full_cfg = copy.deepcopy(cfg)
    full_cfg.data.batch_size = 6
    full_cfg.training.grad_accum_steps = 1
    full = PretrainTrainer(full_cfg)
    dataset = torch.utils.data.Subset(small.data.train, range(11))
    for trainer in (small, full):
        trainer.data.train = dataset
        trainer.sampler.size = len(dataset)
        trainer.loaders["train"] = trainer._loader(dataset, trainer.sampler)
        trainer.micro_batches_per_epoch = len(trainer.loaders["train"])
        monkeypatch.setattr(trainer, "_evaluate_and_keep", lambda *a: None)
        trainer._train_epoch(1)
    assert small.global_step == full.global_step == 2
    for name, value in full.model.state_dict().items():
        torch.testing.assert_close(
            small.model.state_dict()[name], value, atol=2e-6, rtol=2e-5
        )


def test_skipped_amp_update_does_not_advance_steps(
    shards, artifact, tmp_path, monkeypatch
):
    cfg = tiny_cfg(tmp_path, shards[0], artifact, **{"training.epochs": 1})
    trainer = PretrainTrainer(cfg)

    class SkipFirst:
        calls = 0
        scale_value = 16.0

        def scale(self, loss):
            return loss

        def unscale_(self, optimizer):
            pass

        def get_scale(self):
            return self.scale_value

        def step(self, optimizer):
            self.calls += 1
            if self.calls > 1:
                optimizer.step()

        def update(self):
            if self.calls == 1:
                self.scale_value /= 2

        def state_dict(self):
            return {}

    trainer.scaler = SkipFirst()
    monkeypatch.setattr(trainer, "_evaluate_and_keep", lambda *a: None)
    trainer._train_epoch(1)
    assert trainer.global_step == trainer.steps_per_epoch - 1
