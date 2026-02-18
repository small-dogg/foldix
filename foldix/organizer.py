"""
Foldix organizer — 군집 결과를 기반으로 실제 파일 이동 & 폴더 생성
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .clusterer import Cluster


@dataclass
class MoveResult:
    source: Path
    destination: Path
    success: bool
    error: str | None = None
    renamed: bool = False


def _resolve_conflict(dest: Path, conflict: str = "rename") -> Path:
    """파일 충돌 처리. rename이면 _1, _2 suffix 붙임."""
    if not dest.exists():
        return dest

    if conflict == "skip":
        return dest  # 호출부에서 exists() 체크해서 skip 처리

    # rename: _1, _2 ...
    stem = dest.stem
    suffix = dest.suffix
    parent = dest.parent
    counter = 1
    while True:
        new_dest = parent / f"{stem}_{counter}{suffix}"
        if not new_dest.exists():
            return new_dest
        counter += 1


def organize(
    clusters: list[Cluster],
    target_dir: Path,
    conflict: str = "rename",
    dry_run: bool = False,
) -> list[MoveResult]:
    """
    Cluster 목록을 기반으로 파일을 target_dir 하위 폴더로 이동.

    Args:
        clusters: clusterer가 반환한 Cluster 목록
        target_dir: 분류 결과를 저장할 루트 디렉터리
        conflict: rename | skip
        dry_run: True면 실제 이동 없이 결과만 반환

    Returns:
        MoveResult 목록
    """
    results: list[MoveResult] = []

    for c in clusters:
        folder = target_dir / c.label

        if not dry_run:
            folder.mkdir(parents=True, exist_ok=True)

        for entry in c.entries:
            dest = folder / entry.path.name
            renamed = False

            if dest.exists():
                if conflict == "skip":
                    results.append(MoveResult(
                        source=entry.path,
                        destination=dest,
                        success=False,
                        error="skipped (conflict)",
                    ))
                    continue
                else:
                    dest = _resolve_conflict(dest, conflict)
                    renamed = True

            if dry_run:
                results.append(MoveResult(
                    source=entry.path,
                    destination=dest,
                    success=True,
                    renamed=renamed,
                ))
                continue

            try:
                entry.path.rename(dest)
                results.append(MoveResult(
                    source=entry.path,
                    destination=dest,
                    success=True,
                    renamed=renamed,
                ))
            except Exception as e:
                results.append(MoveResult(
                    source=entry.path,
                    destination=dest,
                    success=False,
                    error=str(e),
                ))

    return results