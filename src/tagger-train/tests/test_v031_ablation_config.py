"""Kiểm thử khóa chặt điều kiện Controlled Ablation cho configs/v0.3.1.yaml."""

from pathlib import Path

from tagger_train.config import PipelineConfig


def test_v031_matches_v03_data_and_v02_model_exactly() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    cfg_v02 = PipelineConfig.from_yaml(repo_root / "configs" / "v0.2.yaml")
    cfg_v03 = PipelineConfig.from_yaml(repo_root / "configs" / "v0.3.yaml")
    cfg_v031 = PipelineConfig.from_yaml(repo_root / "configs" / "v0.3.1.yaml")

    assert cfg_v031.version == "0.3.1"
    # Biến dữ liệu & tokenizer phải giống hệt 100% v0.3.0
    assert cfg_v031.processed_dir == cfg_v03.processed_dir
    assert cfg_v031.data == cfg_v03.data
    assert cfg_v031.tokenizer == cfg_v03.tokenizer
    # Biến model & training hyperparameters phải giống hệt 100% v0.2.0
    assert cfg_v031.model == cfg_v02.model
    assert cfg_v031.train == cfg_v02.train
