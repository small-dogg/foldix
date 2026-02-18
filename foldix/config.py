"""
Foldix configuration management.
Config stored at ~/.foldix/config.toml
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, asdict
from pathlib import Path


CONFIG_DIR = Path.home() / ".foldix"
CONFIG_PATH = CONFIG_DIR / "config.toml"


@dataclass
class FoldixConfig:
    # 군집화
    sensitivity: float = 0.5          # 높을수록 세밀하게 분류 (0.0 ~ 1.0)
    min_cluster_size: int = 2          # 최소 군집 크기
    algorithm: str = "dbscan"         # dbscan | kmeans | agglomerative

    # 임베딩
    semantic: bool = False             # sentence-transformers 사용 여부
    weight_filename: float = 0.6       # 파일명 가중치
    weight_extension: float = 0.3     # 확장자 가중치
    weight_date: float = 0.1          # 날짜 가중치

    # 파일 처리
    conflict: str = "rename"          # rename | skip
    exclude_extensions: list = field(default_factory=list)
    exclude_dirs: list = field(default_factory=lambda: [
        ".git", ".DS_Store", "__pycache__", "node_modules"
    ])


def load_config() -> FoldixConfig:
    """~/.foldix/config.toml 로드. 없으면 기본값 반환."""
    if not CONFIG_PATH.exists():
        return FoldixConfig()

    with open(CONFIG_PATH, "rb") as f:
        data = tomllib.load(f)

    fields = FoldixConfig.__dataclass_fields__
    return FoldixConfig(**{k: v for k, v in data.items() if k in fields})


def save_config(config: FoldixConfig) -> None:
    """설정을 ~/.foldix/config.toml 에 저장."""
    try:
        import tomli_w
    except ImportError:
        raise ImportError("tomli_w 패키지가 필요합니다: pip install tomli-w")

    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_PATH, "wb") as f:
        tomli_w.dump(asdict(config), f)


def init_config() -> FoldixConfig:
    """기본 설정 파일 생성."""
    config = FoldixConfig()
    save_config(config)
    return config