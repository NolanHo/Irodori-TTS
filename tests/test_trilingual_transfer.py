"""Tests for multilingual text-encoder swap and Stage-1 alignment freeze."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import torch

from irodori_tts.config import ModelConfig, TrainConfig, load_config_yaml
from irodori_tts.initialization import TEXT_ENCODER_SWAP_PREFIXES, initialize
from irodori_tts.model import TextToLatentRFDiT
from irodori_tts.training.freezing import apply_train_mode_freeze
from tests.support import tiny_backbone_config, tiny_config


def _tiny_cfg(*, vocab_size: int, repo: str) -> ModelConfig:
    return tiny_config(
        text_vocab_size=vocab_size,
        text_special_tokens=["<whisper>", "</whisper>"],
        text_tokenizer_repo=repo,
    )


def test_text_encoder_swap_preserves_acoustic_dit_and_fresh_multilingual_backbone():
    src_cfg = _tiny_cfg(vocab_size=64, repo="src/ja-bert")
    dst_cfg = _tiny_cfg(vocab_size=96, repo="dst/mmbert")

    src_model = TextToLatentRFDiT(
        src_cfg,
        pretrained_backbone_config=tiny_backbone_config(64).to_dict(),
        load_pretrained_backbone_weights=False,
    )
    dst_model = TextToLatentRFDiT(
        dst_cfg,
        pretrained_backbone_config=tiny_backbone_config(96).to_dict(),
        load_pretrained_backbone_weights=False,
    )
    with torch.no_grad():
        src_model.in_proj.weight.fill_(0.42)
        src_model.speaker_encoder.in_proj.weight.fill_(-0.33)
        dst_emb_key = sorted(dst_model.condition_token_embedding_keys())[0]
        dst_params = dict(dst_model.named_parameters())
        dst_params[dst_emb_key][:96].fill_(0.17)

    audit = initialize(
        dst_model,
        {"model": src_model.state_dict(), "model_config": dataclasses.asdict(src_cfg)},
        allow_text_encoder_swap=True,
        new_row_sources=[[1], [2, 3]],
    )
    assert torch.allclose(dst_model.in_proj.weight, torch.full_like(dst_model.in_proj.weight, 0.42))
    assert torch.allclose(
        dst_model.speaker_encoder.in_proj.weight,
        torch.full_like(dst_model.speaker_encoder.in_proj.weight, -0.33),
    )
    assert torch.allclose(dst_params[dst_emb_key][96], torch.full((24,), 0.17))
    assert all(k.startswith(TEXT_ENCODER_SWAP_PREFIXES) for k in audit["fresh"])
    assert all(k.startswith(TEXT_ENCODER_SWAP_PREFIXES) for k in audit["discarded"])


def test_freeze_dit_for_alignment_keeps_text_and_kv_trainable():
    cfg = _tiny_cfg(vocab_size=96, repo="dst/mmbert")
    model = TextToLatentRFDiT(
        cfg,
        pretrained_backbone_config=tiny_backbone_config(96).to_dict(),
        load_pretrained_backbone_weights=False,
    )
    tcfg = TrainConfig(train_mode="rf", freeze_dit_for_alignment=True)
    counts = apply_train_mode_freeze(model, tcfg)
    assert counts is not None and counts.trainable > 0 and counts.frozen > 0
    assert not model.in_proj.weight.requires_grad
    assert not model.speaker_encoder.in_proj.weight.requires_grad
    assert not model.prefix_encoder.in_proj.weight.requires_grad
    assert model.text_encoder.projector.weight.requires_grad
    assert model.blocks[0].attention.wk_text.weight.requires_grad
    assert not model.blocks[0].attention.wk_speaker.weight.requires_grad


def test_trilingual_configs_parse_cleanly():
    cfg_dir = Path(__file__).resolve().parent.parent / "configs" / "trilingual"
    names = sorted(p.name for p in cfg_dir.glob("*.yaml"))
    assert names == [
        "train_v5_small_trilingual_duration.yaml",
        "train_v5_small_trilingual_stage1_align.yaml",
        "train_v5_small_trilingual_stage2_joint.yaml",
    ]
    for name in names:
        raw = load_config_yaml(cfg_dir / name)
        assert raw["model"]["text_tokenizer_repo"] == "jhu-clsp/mmBERT-base"
        assert raw["model"]["text_vocab_size"] == 256000
