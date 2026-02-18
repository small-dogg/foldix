"""
Foldix CLI — Typer 기반 커맨드라인 인터페이스
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table
from rich import print as rprint

from .config import load_config, init_config
from .scanner import scan, summarize
from .embedder import FileEmbedder
from .clusterer import cluster
from .organizer import organize

app = typer.Typer(
    name="foldix",
    help="Classify your chaos, automatically.",
    add_completion=False,
)
console = Console()


@app.command()
def run(
    directory: Path = typer.Argument(..., help="분류할 디렉터리 경로"),
    dry_run: bool = typer.Option(False, "--dry-run", "-n", help="실제 이동 없이 미리보기"),
    sensitivity: Optional[float] = typer.Option(None, "--sensitivity", "-s", min=0.0, max=1.0, help="분류 민감도 (0.0~1.0)"),
    semantic: bool = typer.Option(False, "--semantic", help="의미론적 임베딩 사용 (sentence-transformers 필요)"),
    ext: Optional[list[str]] = typer.Option(None, "--ext", help="처리할 확장자 (e.g. --ext .jpg --ext .pdf)"),
    algorithm: str = typer.Option("dbscan", "--algo", help="군집화 알고리즘: dbscan | kmeans | agglomerative"),
):
    """지정 디렉터리의 파일을 자동으로 분류합니다."""

    if not directory.exists() or not directory.is_dir():
        rprint(f"[red]❌ 디렉터리를 찾을 수 없습니다: {directory}[/red]")
        raise typer.Exit(1)

    config = load_config()
    if sensitivity is not None:
        config.sensitivity = sensitivity

    # 1. 스캔
    console.rule("[bold blue]🔍 Foldix[/bold blue]")
    rprint(f"[dim]Scanning {directory} ...[/dim]\n")

    exclude_ext = [e if e.startswith(".") else f".{e}" for e in (ext or [])]
    # ext가 지정된 경우: 지정된 것만 처리 (나머지는 제외)
    exclude_all_except = None
    if ext:
        exclude_all_except = set(e.lower() for e in exclude_ext)

    entries = scan(
        directory,
        exclude_dirs=config.exclude_dirs,
        exclude_extensions=config.exclude_extensions if not ext else [],
    )

    if ext:
        entries = [e for e in entries if e.suffix in exclude_all_except]

    if not entries:
        rprint("[yellow]⚠️  분류할 파일이 없습니다.[/yellow]")
        raise typer.Exit(0)

    stats = summarize(entries)
    rprint(f"  [bold]{stats['total_files']}개[/bold] 파일 발견 "
           f"([dim]{stats['total_size_mb']} MB[/dim])\n")

    # 2. 임베딩
    with console.status("[dim]벡터화 중...[/dim]"):
        embedder = FileEmbedder(
            weight_filename=config.weight_filename,
            weight_extension=config.weight_extension,
            weight_date=config.weight_date,
        )
        vectors = embedder.fit_transform(entries)

    # 3. 군집화
    with console.status("[dim]군집화 중...[/dim]"):
        clusters = cluster(
            entries,
            vectors,
            algorithm=config.algorithm if algorithm == "dbscan" else algorithm,
            sensitivity=config.sensitivity,
            min_cluster_size=config.min_cluster_size,
        )

    # 4. 결과 출력
    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("📁 폴더명", style="cyan")
    table.add_column("파일 수", justify="right")
    table.add_column("확장자")

    for c in clusters:
        table.add_row(
            c.label,
            str(len(c.entries)),
            "  ".join(c.extensions[:5]),
        )

    console.print(table)

    if dry_run:
        rprint("\n[yellow]🔍 Dry-run 모드: 실제 파일은 이동되지 않습니다.[/yellow]")
        organize(clusters, directory, conflict=config.conflict, dry_run=True)
        return

    # 5. 확인 후 실행
    rprint("")
    confirm = typer.confirm("진행하시겠습니까?")
    if not confirm:
        rprint("[dim]취소되었습니다.[/dim]")
        raise typer.Exit(0)

    results = organize(clusters, directory, conflict=config.conflict, dry_run=False)

    success = sum(1 for r in results if r.success)
    skipped = sum(1 for r in results if not r.success)
    renamed = sum(1 for r in results if r.renamed)

    rprint(f"\n[green]✅ 완료![/green] "
           f"{success}개 이동 / {renamed}개 이름 변경 / {skipped}개 스킵")


@app.command()
def scan_cmd(
    directory: Path = typer.Argument(..., help="스캔할 디렉터리 경로"),
):
    """디렉터리를 스캔해 파일 현황만 출력합니다."""
    if not directory.exists():
        rprint(f"[red]❌ 경로를 찾을 수 없습니다: {directory}[/red]")
        raise typer.Exit(1)

    config = load_config()
    entries = scan(directory, exclude_dirs=config.exclude_dirs)
    stats = summarize(entries)

    table = Table(title=f"📂 {directory}", show_header=True, header_style="bold")
    table.add_column("확장자")
    table.add_column("파일 수", justify="right")

    for ext, count in stats["extensions"].items():
        table.add_row(ext or "(없음)", str(count))

    console.print(table)
    rprint(f"\n총 [bold]{stats['total_files']}개[/bold] / [bold]{stats['total_size_mb']} MB[/bold]")


@app.command()
def init():
    """~/.foldix/config.toml 기본 설정 파일을 생성합니다."""
    try:
        cfg = init_config()
        rprint(f"[green]✅ 설정 파일 생성 완료:[/green] ~/.foldix/config.toml")
    except ImportError as e:
        rprint(f"[red]❌ {e}[/red]")
        raise typer.Exit(1)


# scan 커맨드를 'scan'으로 등록
app.command(name="scan")(scan_cmd)


if __name__ == "__main__":
    app()