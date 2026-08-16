"""Command-line interface.

Commands:
  ``run``    execute a suite, write a run artifact, optionally emit HTML
  ``diff``   compare two run artifacts and apply a CI gate
  ``list``   show registered scorers and providers

Exit codes are deliberate: ``0`` success, ``1`` a gate failed (a real regression), ``2``
a configuration or provider error. CI can therefore distinguish "your prompt got worse"
from "your suite is broken".
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from . import __version__
from .diff import DEFAULT_TOLERANCE, diff_runs, gate, load_run, save_run
from .errors import LLMEvalError
from .logging_setup import configure_logging
from .providers import available_providers
from .reporters import print_diff, print_run, write_diff_report, write_run_report
from .runner import run_suite_file
from .scorers import available_scorers
from .tracing import configure_tracing, shutdown_tracing

app = typer.Typer(
    name="llm-eval",
    help="Golden-dataset + LLM-as-judge evaluation harness with prompt regression diffing.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()
err_console = Console(stderr=True)

EXIT_OK = 0
EXIT_GATE_FAILED = 1
EXIT_CONFIG_ERROR = 2


def _fail(message: str) -> None:
    err_console.print(f"[red]error:[/red] {message}")
    raise typer.Exit(EXIT_CONFIG_ERROR)


@app.command()
def run(
    suite: Annotated[Path, typer.Argument(help="Path to the suite YAML file.")],
    out: Annotated[
        Path | None, typer.Option("--out", "-o", help="Write the run artifact JSON here.")
    ] = None,
    html: Annotated[
        Path | None, typer.Option("--html", help="Write a self-contained HTML report here.")
    ] = None,
    prompt: Annotated[
        Path | None,
        typer.Option("--prompt", help="Override the target's prompt file (for A/B runs)."),
    ] = None,
    version: Annotated[
        str | None, typer.Option("--version", "-V", help="Label this run's prompt version.")
    ] = None,
    limit: Annotated[
        int | None, typer.Option("--limit", "-n", help="Only run the first N cases.")
    ] = None,
    concurrency: Annotated[
        int, typer.Option("--concurrency", "-c", help="Cases evaluated in parallel.")
    ] = 4,
    judge_repeat: Annotated[
        int | None,
        typer.Option(
            "--judge-repeat",
            help="Sample each LLM judge N times and aggregate. Use to measure judge variance.",
        ),
    ] = None,
    trace: Annotated[
        str, typer.Option("--trace", help="Tracing mode: off, console, or langfuse.")
    ] = "off",
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Show failing cases.")] = False,
) -> None:
    """Run an eval suite."""
    configure_logging(verbose)
    configure_tracing(trace)
    try:
        result = run_suite_file(
            suite,
            limit=limit,
            concurrency=concurrency,
            judge_repeat=judge_repeat,
            prompt_override=prompt,
            version_override=version,
        )
    except LLMEvalError as exc:
        _fail(str(exc))
        return
    finally:
        shutdown_tracing()

    print_run(result, console, verbose=verbose)

    if out is not None:
        path = save_run(result, out)
        console.print(f"[dim]run artifact →[/dim] {path}")
    if html is not None:
        path = write_run_report(result, html)
        console.print(f"[dim]html report  →[/dim] {path}")


@app.command()
def diff(
    baseline: Annotated[Path, typer.Argument(help="Baseline run artifact JSON.")],
    candidate: Annotated[Path, typer.Argument(help="Candidate run artifact JSON.")],
    tolerance: Annotated[
        float,
        typer.Option(
            "--tolerance",
            "-t",
            help="Score movement below this is treated as noise, not a change.",
        ),
    ] = DEFAULT_TOLERANCE,
    max_mean_drop: Annotated[
        float,
        typer.Option("--max-mean-drop", help="Fail if the mean score drops by more than this."),
    ] = 0.0,
    max_regressions: Annotated[
        int | None,
        typer.Option("--max-regressions", help="Fail if more than this many cases regress."),
    ] = None,
    fail_on_any_regression: Annotated[
        bool,
        typer.Option("--fail-on-any-regression", help="Fail if any single case regresses."),
    ] = False,
    html: Annotated[
        Path | None, typer.Option("--html", help="Write a self-contained HTML diff report here.")
    ] = None,
    out: Annotated[
        Path | None, typer.Option("--out", "-o", help="Write the diff result JSON here.")
    ] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Show per-case detail.")] = False,
) -> None:
    """Compare two runs and fail the build on regressions."""
    configure_logging(verbose)
    try:
        base_run = load_run(baseline)
        cand_run = load_run(candidate)
        result = diff_runs(base_run, cand_run, tolerance=tolerance)
    except LLMEvalError as exc:
        _fail(str(exc))
        return

    print_diff(result, console, verbose=verbose)

    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        console.print(f"[dim]diff artifact →[/dim] {out}")
    if html is not None:
        path = write_diff_report(result, html)
        console.print(f"[dim]html report   →[/dim] {path}")

    ok, reasons = gate(
        result,
        max_mean_drop=max_mean_drop,
        max_regressions=max_regressions,
        fail_on_any_regression=fail_on_any_regression,
    )
    if ok:
        console.print("\n[green]gate passed[/green]")
        raise typer.Exit(EXIT_OK)
    console.print("\n[red]gate failed[/red]")
    for reason in reasons:
        console.print(f"  [red]·[/red] {reason}")
    raise typer.Exit(EXIT_GATE_FAILED)


@app.command(name="list")
def list_components() -> None:
    """List registered scorers and providers."""
    console.print("[bold]scorers[/bold]")
    for name in available_scorers():
        console.print(f"  {name}")
    console.print("\n[bold]providers[/bold]")
    for name in available_providers():
        console.print(f"  {name}")


@app.command()
def version() -> None:
    """Print the installed version."""
    console.print(f"llm-eval-harness {__version__}")


def main() -> None:
    """Console-script entry point."""
    try:
        app()
    except LLMEvalError as exc:  # safety net; commands normally handle their own errors
        err_console.print(f"[red]error:[/red] {exc}")
        sys.exit(EXIT_CONFIG_ERROR)


if __name__ == "__main__":
    main()
