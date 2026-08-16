"""Rich terminal reporting."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from ..models import DiffResult, RunResult, Verdict

_VERDICT_STYLE = {
    Verdict.PASS: "green",
    Verdict.FAIL: "red",
    Verdict.ERROR: "yellow",
}


def _wrap_header(name: str, width: int = 10) -> str:
    """Break a long scorer name across lines so the column header stays readable.

    Scorer names are conventionally ``snake_case``, so each underscore-separated word
    goes on its own line. A single word longer than ``width`` is hard-chunked, but only
    when the remainder is worth its own line - splitting "relevance" into "relevanc" +
    "e" is worse than simply letting it run.
    """
    if len(name) <= width:
        return name
    if "_" in name:
        return "\n".join(name.split("_"))
    # A lone over-long token: only chunk when every piece is substantial enough to read.
    if len(name) >= width * 2:
        return "\n".join(_chunks(name, width))
    half = (len(name) + 1) // 2
    return f"{name[:half]}\n{name[half:]}"


def _chunks(text: str, size: int) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)]


def _score_text(score: float) -> Text:
    if score >= 0.8:
        style = "green"
    elif score >= 0.5:
        style = "yellow"
    else:
        style = "red"
    return Text(f"{score:.2f}", style=style)


def _delta_text(delta: float, tolerance: float = 0.0) -> Text:
    if delta > tolerance:
        return Text(f"+{delta:.3f}", style="green")
    if delta < -tolerance:
        return Text(f"{delta:.3f}", style="red")
    return Text(f"{delta:+.3f}", style="dim")


def print_run(run: RunResult, console: Console | None = None, verbose: bool = False) -> None:
    """Render a run as a per-case table plus a summary panel."""
    console = console or Console()

    scorer_names = sorted({s.scorer for c in run.cases for s in c.scores})
    table = Table(title=f"{run.suite_name} — {run.target_name}@{run.target_version}")
    # The case id column is capped so that long ids cannot starve the scorer columns of
    # width, which is what forces rich to abbreviate their headers.
    table.add_column("case", style="cyan", no_wrap=True, max_width=22)
    table.add_column("score", justify="right", no_wrap=True)
    for name in scorer_names:
        # Scorer names are wrapped rather than truncated: rich would otherwise abbreviate
        # them to unreadable stubs ("fait…", "no_e…") once a suite has several scorers,
        # and forcing full width instead pushes later columns off-screen entirely.
        table.add_column(_wrap_header(name), justify="right", overflow="fold")
    table.add_column("ms", justify="right", style="dim")
    table.add_column("", width=2)

    for case in run.cases:
        scores = case.score_map()
        row: list[Text | str] = [case.case_id, _score_text(case.weighted_score)]
        for name in scorer_names:
            result = scores.get(name)
            if result is None:
                row.append(Text("-", style="dim"))
            else:
                row.append(Text(f"{result.score:.2f}", style=_VERDICT_STYLE[result.verdict]))
        row.append(f"{case.latency_ms:.0f}")
        if case.error:
            row.append(Text("!", style="yellow"))
        else:
            row.append(Text("✓" if case.passed else "✗", style="green" if case.passed else "red"))
        table.add_row(*row)

    console.print(table)

    summary = Text()
    summary.append("mean score  ", style="dim")
    summary.append(f"{run.mean_score:.3f}\n", style="bold")
    summary.append("pass rate   ", style="dim")
    summary.append(f"{run.pass_rate:.0%} ", style="bold")
    summary.append(
        f"({sum(1 for c in run.cases if c.passed)}/{len(run.cases)} cases)\n", style="dim"
    )
    summary.append("mean latency", style="dim")
    summary.append(f"  {run.mean_latency_ms:.0f} ms\n")
    summary.append("total cost  ", style="dim")
    summary.append(f"${run.total_cost_usd:.6f}")
    console.print(Panel(summary, title="summary", expand=False))

    if verbose:
        _print_failures(run, console)


def _print_failures(run: RunResult, console: Console) -> None:
    failures = [c for c in run.cases if not c.passed]
    if not failures:
        return
    console.print("\n[bold]failing cases[/bold]")
    for case in failures:
        console.print(f"\n[cyan]{case.case_id}[/cyan]  [dim]{case.input[:90]}[/dim]")
        if case.error:
            console.print(f"  [yellow]error:[/yellow] {case.error}")
            continue
        console.print(f"  [dim]output:[/dim] {case.output[:200]}")
        for score in case.scores:
            if score.verdict is Verdict.PASS:
                continue
            reason = score.reasoning or score.error or "no reason given"
            console.print(
                f"  [{_VERDICT_STYLE[score.verdict]}]{score.scorer}[/] "
                f"{score.score:.2f} — {reason[:220]}"
            )


def print_diff(result: DiffResult, console: Console | None = None, verbose: bool = False) -> None:
    """Render a diff: aggregate deltas, then every changed case."""
    console = console or Console()

    header = Text()
    header.append("baseline   ", style="dim")
    header.append(f"{result.baseline_label}  ", style="bold")
    header.append(f"mean {result.baseline_mean:.3f}  pass {result.baseline_pass_rate:.0%}\n")
    header.append("candidate  ", style="dim")
    header.append(f"{result.candidate_label}  ", style="bold")
    header.append(f"mean {result.candidate_mean:.3f}  pass {result.candidate_pass_rate:.0%}\n")
    header.append("delta      ", style="dim")
    header.append_text(_delta_text(result.mean_delta, result.tolerance))
    header.append(" mean   ")
    header.append_text(_delta_text(result.pass_rate_delta))
    header.append(" pass rate")
    console.print(Panel(header, title="prompt regression diff", expand=False))

    if result.scorer_deltas:
        scorer_table = Table(title="per-scorer aggregate delta")
        scorer_table.add_column("scorer", style="cyan")
        scorer_table.add_column("delta", justify="right")
        for name, delta in sorted(result.scorer_deltas.items(), key=lambda kv: kv[1]):
            scorer_table.add_row(name, _delta_text(delta, result.tolerance))
        console.print(scorer_table)

    changed = [c for c in result.cases if c.status != "unchanged"]
    if not changed:
        console.print(f"\n[green]no cases changed beyond tolerance ±{result.tolerance:.2f}[/green]")
        return

    table = Table(title=f"changed cases (tolerance ±{result.tolerance:.2f})")
    table.add_column("case", style="cyan", no_wrap=True)
    table.add_column("status")
    table.add_column("baseline", justify="right")
    table.add_column("candidate", justify="right")
    table.add_column("delta", justify="right")

    status_style = {
        "regressed": "red",
        "improved": "green",
        "added": "blue",
        "removed": "yellow",
    }
    order = {"regressed": 0, "removed": 1, "added": 2, "improved": 3}
    for case in sorted(changed, key=lambda c: (order.get(c.status, 9), c.delta)):
        table.add_row(
            case.case_id,
            Text(case.status, style=status_style.get(case.status, "dim")),
            "-" if case.baseline_score is None else f"{case.baseline_score:.2f}",
            "-" if case.candidate_score is None else f"{case.candidate_score:.2f}",
            _delta_text(case.delta, result.tolerance),
        )
    console.print(table)

    console.print(
        f"\n[red]{len(result.regressions)} regressed[/red]  "
        f"[green]{len(result.improvements)} improved[/green]  "
        f"[dim]{sum(1 for c in result.cases if c.status == 'unchanged')} unchanged[/dim]"
    )

    if verbose:
        for case in result.regressions:
            worst = sorted(case.scorer_deltas.items(), key=lambda kv: kv[1])[:3]
            detail = "  ".join(f"{n} {d:+.2f}" for n, d in worst if d < 0)
            if detail:
                console.print(f"  [red]{case.case_id}[/red]  {detail}")
