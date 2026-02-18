"""
Foldix scanner — 디렉터리 스캔 & 파일 메타데이터 수집
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass
class FileEntry:
    path: Path
    stem: str           # 파일명 (확장자 제외)
    suffix: str         # 확장자 (.jpg, .pdf ...)
    created_at: datetime
    modified_at: datetime
    size_bytes: int

    def __repr__(self) -> str:
        return f"FileEntry({self.stem}{self.suffix})"


def scan(
    directory: Path,
    exclude_dirs: list[str] | None = None,
    exclude_extensions: list[str] | None = None,
    recursive: bool = False,
) -> list[FileEntry]:
    """
    지정 디렉터리를 스캔해 FileEntry 목록 반환.

    Args:
        directory: 스캔할 루트 디렉터리
        exclude_dirs: 제외할 디렉터리명 목록
        exclude_extensions: 제외할 확장자 목록 (e.g. ['.tmp', '.log'])
        recursive: 하위 디렉터리 포함 여부

    Returns:
        FileEntry 목록
    """
    exclude_dirs = set(exclude_dirs or [".git", ".DS_Store", "__pycache__", "node_modules"])
    exclude_extensions = set(ext.lower() for ext in (exclude_extensions or []))

    entries: list[FileEntry] = []
    pattern = "**/*" if recursive else "*"

    for path in sorted(directory.glob(pattern)):
        # 파일만 처리
        if not path.is_file():
            continue

        # 제외 디렉터리 체크
        if any(part in exclude_dirs for part in path.parts):
            continue

        # 제외 확장자 체크
        if path.suffix.lower() in exclude_extensions:
            continue

        stat = path.stat()
        entries.append(FileEntry(
            path=path,
            stem=path.stem,
            suffix=path.suffix.lower(),
            created_at=datetime.fromtimestamp(stat.st_ctime),
            modified_at=datetime.fromtimestamp(stat.st_mtime),
            size_bytes=stat.st_size,
        ))

    return entries


def summarize(entries: list[FileEntry]) -> dict:
    """스캔 결과 요약 통계 반환."""
    from collections import Counter

    ext_counter = Counter(e.suffix for e in entries)
    total_size = sum(e.size_bytes for e in entries)

    return {
        "total_files": len(entries),
        "extensions": dict(ext_counter.most_common()),
        "total_size_bytes": total_size,
        "total_size_mb": round(total_size / 1024 / 1024, 2),
    }