"""Self-contained static HTML reports.

No CDN, no external stylesheet, no web font, no JavaScript framework: the CSS is inlined
and the only script is a few lines of vanilla filtering. The output file is openable from
a ``file://`` URL, attachable to a PR, and archivable as a CI artifact that will still
render in five years.
"""

from __future__ import annotations

import html
import json
from datetime import datetime
from pathlib import Path

from ..models import CaseResult, DiffResult, RunResult

_CSS = """
:root {
  --bg: #ffffff; --fg: #14161a; --muted: #616a75; --line: #e3e6ea;
  --panel: #f7f8fa; --pass: #12784a; --fail: #c02626; --warn: #9a6209;
  --pass-bg: #e7f5ed; --fail-bg: #fdeaea; --warn-bg: #fdf3e3; --accent: #1f4fd8;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #14161a; --fg: #e8eaed; --muted: #9aa4b0; --line: #2b3038;
    --panel: #1c1f26; --pass: #4ecb8b; --fail: #ff7a7a; --warn: #e8b04b;
    --pass-bg: #16281f; --fail-bg: #2c1a1a; --warn-bg: #2a2317; --accent: #7ea2ff;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0; padding: 2rem 1.25rem 4rem; background: var(--bg); color: var(--fg);
  font: 15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}
.wrap { max-width: 1080px; margin: 0 auto; }
h1 { font-size: 1.45rem; margin: 0 0 .35rem; letter-spacing: -0.01em; }
h2 { font-size: 1.05rem; margin: 2.25rem 0 .75rem; letter-spacing: -0.01em; }
.sub { color: var(--muted); font-size: .875rem; margin-bottom: 1.75rem; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: .75rem; }
.card { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: .85rem 1rem; }
.card .label { color: var(--muted); font-size: .72rem; text-transform: uppercase; letter-spacing: .06em; }
.card .value { font-size: 1.5rem; font-weight: 600; margin-top: .15rem; font-variant-numeric: tabular-nums; }
table { width: 100%; border-collapse: collapse; font-size: .875rem; }
th, td { text-align: left; padding: .5rem .6rem; border-bottom: 1px solid var(--line); }
th { color: var(--muted); font-weight: 600; font-size: .74rem; text-transform: uppercase; letter-spacing: .05em; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
.scroll { overflow-x: auto; border: 1px solid var(--line); border-radius: 8px; }
.pass { color: var(--pass); } .fail { color: var(--fail); } .error { color: var(--warn); }
.pill { display: inline-block; padding: .08rem .45rem; border-radius: 999px; font-size: .74rem; font-weight: 600; }
.pill.pass { background: var(--pass-bg); } .pill.fail { background: var(--fail-bg); } .pill.error { background: var(--warn-bg); }
.pill.regressed { background: var(--fail-bg); color: var(--fail); }
.pill.improved { background: var(--pass-bg); color: var(--pass); }
.pill.unchanged { background: var(--panel); color: var(--muted); }
.pill.added, .pill.removed { background: var(--warn-bg); color: var(--warn); }
details { border: 1px solid var(--line); border-radius: 8px; margin-bottom: .5rem; background: var(--panel); }
details[open] { background: var(--bg); }
summary { cursor: pointer; padding: .6rem .85rem; display: flex; gap: .7rem; align-items: center; font-size: .875rem; }
summary::-webkit-details-marker { display: none; }
summary .cid { font-weight: 600; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
summary .q { color: var(--muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; flex: 1; }
.body { padding: 0 .85rem .85rem; border-top: 1px solid var(--line); }
.kv { margin: .8rem 0 0; }
.kv .k { color: var(--muted); font-size: .72rem; text-transform: uppercase; letter-spacing: .05em; margin-bottom: .2rem; }
pre {
  margin: 0; padding: .6rem .7rem; background: var(--panel); border: 1px solid var(--line);
  border-radius: 6px; overflow-x: auto; font: .8rem/1.5 ui-monospace, SFMono-Regular, Menlo, monospace;
  white-space: pre-wrap; word-break: break-word;
}
.reason { color: var(--muted); font-size: .82rem; }
.controls { display: flex; gap: .5rem; margin-bottom: .75rem; flex-wrap: wrap; }
button {
  font: inherit; font-size: .8rem; padding: .3rem .7rem; border-radius: 6px;
  border: 1px solid var(--line); background: var(--panel); color: var(--fg); cursor: pointer;
}
button[aria-pressed="true"] { border-color: var(--accent); color: var(--accent); font-weight: 600; }
footer { margin-top: 3rem; color: var(--muted); font-size: .78rem; border-top: 1px solid var(--line); padding-top: 1rem; }
.delta-pos { color: var(--pass); } .delta-neg { color: var(--fail); } .delta-zero { color: var(--muted); }
"""

_SCRIPT = """
(function () {
  var buttons = document.querySelectorAll('[data-filter]');
  var cases = document.querySelectorAll('[data-status]');
  buttons.forEach(function (btn) {
    btn.addEventListener('click', function () {
      var want = btn.getAttribute('data-filter');
      buttons.forEach(function (b) { b.setAttribute('aria-pressed', String(b === btn)); });
      cases.forEach(function (el) {
        var status = el.getAttribute('data-status');
        el.style.display = (want === 'all' || status === want) ? '' : 'none';
      });
    });
  });
})();
"""


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _delta_class(delta: float, tolerance: float = 0.0) -> str:
    if delta > tolerance:
        return "delta-pos"
    if delta < -tolerance:
        return "delta-neg"
    return "delta-zero"


def _page(title: str, body: str) -> str:
    return (
        "<!doctype html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{_esc(title)}</title><style>{_CSS}</style></head>"
        f'<body><div class="wrap">{body}</div><script>{_SCRIPT}</script></body></html>\n'
    )


def _card(label: str, value: str) -> str:
    return f'<div class="card"><div class="label">{_esc(label)}</div><div class="value">{value}</div></div>'


def _case_block(case: CaseResult) -> str:
    if case.error:
        status, pill = "error", '<span class="pill error">error</span>'
    elif case.passed:
        status, pill = "pass", '<span class="pill pass">pass</span>'
    else:
        status, pill = "fail", '<span class="pill fail">fail</span>'

    rows = []
    for score in case.scores:
        cls = {"pass": "pass", "fail": "fail", "error": "error"}[score.verdict.value]
        detail = score.reasoning or score.error or ""
        samples = ""
        if len(score.samples) > 1:
            spread = max(score.samples) - min(score.samples)
            joined = ", ".join(f"{s:.2f}" for s in score.samples)
            samples = (
                f'<div class="reason">n={len(score.samples)} spread={spread:.2f} → [{joined}]</div>'
            )
        rows.append(
            f"<tr><td>{_esc(score.scorer)}</td>"
            f'<td><span class="{cls}">{score.verdict.value}</span></td>'
            f'<td class="num">{score.score:.2f}</td>'
            f'<td class="reason">{_esc(detail)}{samples}</td></tr>'
        )
    scores_table = (
        '<div class="scroll"><table><thead><tr><th>scorer</th><th>verdict</th>'
        '<th class="num">score</th><th>detail</th></tr></thead><tbody>'
        + "".join(rows)
        + "</tbody></table></div>"
        if rows
        else '<p class="reason">no scorers ran</p>'
    )

    expected = ""
    if case.expected_output:
        expected = (
            f'<div class="kv"><div class="k">expected</div>'
            f"<pre>{_esc(case.expected_output)}</pre></div>"
        )
    error_block = (
        f'<div class="kv"><div class="k">error</div><pre class="fail">{_esc(case.error)}</pre></div>'
        if case.error
        else ""
    )

    return (
        f'<details data-status="{status}"><summary>'
        f'<span class="cid">{_esc(case.case_id)}</span>{pill}'
        f'<span class="q">{_esc(case.input)}</span>'
        f'<span class="num">{case.weighted_score:.2f}</span></summary>'
        f'<div class="body">'
        f'<div class="kv"><div class="k">output</div><pre>{_esc(case.output) or "&nbsp;"}</pre></div>'
        f"{expected}{error_block}"
        f'<div class="kv"><div class="k">scores</div>{scores_table}</div>'
        f'<div class="kv reason">latency {case.latency_ms:.0f} ms · '
        f"{case.usage.total_tokens} tokens · ${case.usage.cost_usd:.6f}</div>"
        f"</div></details>"
    )


def render_run_html(run: RunResult) -> str:
    """Build a full HTML report for a single run."""
    passed = sum(1 for c in run.cases if c.passed)
    cards = "".join(
        [
            _card("mean score", f"{run.mean_score:.3f}"),
            _card("pass rate", f"{run.pass_rate:.0%}"),
            _card("cases", f"{passed}/{len(run.cases)}"),
            _card("mean latency", f"{run.mean_latency_ms:.0f} ms"),
            _card("total cost", f"${run.total_cost_usd:.6f}"),
        ]
    )

    scorer_rows = "".join(
        f'<tr><td>{_esc(name)}</td><td class="num">{mean:.3f}</td></tr>'
        for name, mean in sorted(run.scorer_means().items())
    )
    scorer_table = (
        '<h2>per-scorer means</h2><div class="scroll"><table><thead><tr><th>scorer</th>'
        f'<th class="num">mean score</th></tr></thead><tbody>{scorer_rows}</tbody></table></div>'
        if scorer_rows
        else ""
    )

    controls = (
        '<div class="controls">'
        '<button data-filter="all" aria-pressed="true">all</button>'
        '<button data-filter="fail" aria-pressed="false">failing</button>'
        '<button data-filter="pass" aria-pressed="false">passing</button>'
        '<button data-filter="error" aria-pressed="false">errored</button>'
        "</div>"
    )
    cases = "".join(_case_block(c) for c in run.cases)

    body = (
        f"<h1>{_esc(run.suite_name)}</h1>"
        f'<div class="sub">{_esc(run.target_name)}@{_esc(run.target_version)} · '
        f"{_esc(run.provider)}/{_esc(run.model)} · run <code>{_esc(run.run_id)}</code> · "
        f"{_fmt_time(run.started_at)}</div>"
        f'<div class="cards">{cards}</div>'
        f"{scorer_table}"
        f"<h2>cases</h2>{controls}{cases}"
        f"<footer>Generated by llm-eval-harness · schema v{_esc(run.schema_version)}</footer>"
    )
    return _page(f"{run.suite_name} — eval report", body)


def render_diff_html(result: DiffResult) -> str:
    """Build a full HTML report for a run-to-run diff."""
    cards = "".join(
        [
            _card(
                "mean delta",
                f'<span class="{_delta_class(result.mean_delta, result.tolerance)}">'
                f"{result.mean_delta:+.3f}</span>",
            ),
            _card("baseline mean", f"{result.baseline_mean:.3f}"),
            _card("candidate mean", f"{result.candidate_mean:.3f}"),
            _card(
                "regressed",
                f'<span class="{"delta-neg" if result.regressions else "delta-zero"}">'
                f"{len(result.regressions)}</span>",
            ),
            _card(
                "improved",
                f'<span class="{"delta-pos" if result.improvements else "delta-zero"}">'
                f"{len(result.improvements)}</span>",
            ),
        ]
    )

    scorer_rows = "".join(
        f'<tr><td>{_esc(name)}</td><td class="num {_delta_class(delta, result.tolerance)}">'
        f"{delta:+.3f}</td></tr>"
        for name, delta in sorted(result.scorer_deltas.items(), key=lambda kv: kv[1])
    )
    scorer_table = (
        '<h2>per-scorer aggregate delta</h2><div class="scroll"><table><thead><tr>'
        '<th>scorer</th><th class="num">delta</th></tr></thead>'
        f"<tbody>{scorer_rows}</tbody></table></div>"
        if scorer_rows
        else ""
    )

    order = {"regressed": 0, "removed": 1, "added": 2, "improved": 3, "unchanged": 4}
    rows = []
    for case in sorted(result.cases, key=lambda c: (order.get(c.status, 9), c.delta)):
        base = "—" if case.baseline_score is None else f"{case.baseline_score:.2f}"
        cand = "—" if case.candidate_score is None else f"{case.candidate_score:.2f}"
        worst = sorted(case.scorer_deltas.items(), key=lambda kv: kv[1])[:2]
        detail = " · ".join(f"{_esc(n)} {d:+.2f}" for n, d in worst if abs(d) > 1e-9)
        rows.append(
            f'<tr data-status="{case.status}"><td><code>{_esc(case.case_id)}</code></td>'
            f'<td><span class="pill {case.status}">{case.status}</span></td>'
            f'<td class="num">{base}</td><td class="num">{cand}</td>'
            f'<td class="num {_delta_class(case.delta, result.tolerance)}">{case.delta:+.3f}</td>'
            f'<td class="reason">{detail}</td></tr>'
        )

    controls = (
        '<div class="controls">'
        '<button data-filter="all" aria-pressed="true">all</button>'
        '<button data-filter="regressed" aria-pressed="false">regressed</button>'
        '<button data-filter="improved" aria-pressed="false">improved</button>'
        '<button data-filter="unchanged" aria-pressed="false">unchanged</button>'
        "</div>"
    )

    body = (
        "<h1>prompt regression diff</h1>"
        f'<div class="sub">{_esc(result.baseline_label)} '
        f"<code>{_esc(result.baseline_run_id)}</code> → {_esc(result.candidate_label)} "
        f"<code>{_esc(result.candidate_run_id)}</code> · tolerance ±{result.tolerance:.2f}</div>"
        f'<div class="cards">{cards}</div>'
        f"{scorer_table}"
        f"<h2>cases</h2>{controls}"
        '<div class="scroll"><table><thead><tr><th>case</th><th>status</th>'
        '<th class="num">baseline</th><th class="num">candidate</th>'
        '<th class="num">delta</th><th>largest scorer moves</th></tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>"
        f"<footer>Generated by llm-eval-harness · schema v{_esc(result.schema_version)}</footer>"
    )
    return _page("prompt regression diff", body)


def _fmt_time(value: datetime) -> str:
    return _esc(value.strftime("%Y-%m-%d %H:%M:%S UTC"))


def write_run_report(run: RunResult, path: str | Path) -> Path:
    out = Path(path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_run_html(run), encoding="utf-8")
    return out


def write_diff_report(result: DiffResult, path: str | Path) -> Path:
    out = Path(path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_diff_html(result), encoding="utf-8")
    return out


def write_run_json(run: RunResult, path: str | Path) -> Path:
    out = Path(path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(run.model_dump(mode="json"), indent=2), encoding="utf-8")
    return out
