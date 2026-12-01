"""Four-panel text scheduling report from saved responses; no model calls."""

import json
from collections import defaultdict
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogLocator
import numpy as np
import pandas as pd
import seaborn as sns
from experiments.evaluation.schedule_equivalence import schedules_equivalent

FIELDS = ['status', 'event count', 'start date/time', 'end date/time',
          'timezone', 'location', 'reminders', 'recurrence']
COLORS = {'Google': '#4285F4', 'OpenAI': '#10A37F', 'Anthropic': '#D97757', 'Meta': '#8B5CF6'}
TEXT_FIELDS = {'location'}


def instant(value):
    if not isinstance(value, str):
        return value
    try:
        parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
        return parsed.astimezone(timezone.utc).isoformat() if parsed.tzinfo else value
    except ValueError:
        return value


def canonical(field, value):
    if field in TEXT_FIELDS:
        return ' '.join((value or '').casefold().split())
    if field == 'recurrence':
        return sorted('RRULE:' + ';'.join(sorted(rule[6:].split(';')))
                      if rule.startswith('RRULE:') else rule for rule in (value or []))
    if field == 'reminders' and value is not None:
        return {'useDefault': value.get('useDefault'), 'overrides': sorted(
            value.get('overrides', []), key=lambda item: (item.get('method', ''), item.get('minutes', -1)))}
    return value


def field_scores(record):
    """Return (field, score) opportunities. Omit optional fields absent on both sides.

    Equivalent expanded schedules receive credit regardless of grouping. Otherwise
    compare events in input order. Extra/missing events score zero for populated fields.
    Invalid model responses score zero, even
    when the answer key requests no events. Explanation wording is not scored.
    """
    wanted = record['expected']
    actual = (record.get('prediction') or {}).get('expected', {})
    valid = record.get('prediction') is not None
    rows = []

    def add(field, got, expected, always=False):
        if not always and got in (None, '', []) and expected in (None, '', []):
            return
        got, expected = canonical(field, got), canonical(field, expected)
        score = float(got == expected)
        if field in TEXT_FIELDS:
            score = SequenceMatcher(None, got, expected, autojunk=False).ratio()
        rows.append((field, score if valid else 0.0))

    add('status', actual.get('status'), wanted.get('status'), True)
    got_events, expected_events = actual.get('events', []), wanted.get('events', [])
    if valid and schedules_equivalent(got_events, expected_events):
        got_events = expected_events
    add('event count', len(got_events), len(expected_events), True)
    for index in range(max(len(got_events), len(expected_events))):
        got = got_events[index] if index < len(got_events) else {}
        expected = expected_events[index] if index < len(expected_events) else {}
        for side in ('start', 'end'):
            a, b = got.get(side, {}), expected.get(side, {})
            # Preserve all-day vs timed distinction, but normalize equivalent instants.
            add(f'{side} date/time', {k: instant(v) for k, v in a.items() if k != 'timeZone'} or None,
                {k: instant(v) for k, v in b.items() if k != 'timeZone'} or None)
        add('timezone', [got.get(s, {}).get('timeZone') for s in ('start', 'end')]
            if any(got.get(s, {}).get('timeZone') for s in ('start', 'end')) else None,
            [expected.get(s, {}).get('timeZone') for s in ('start', 'end')]
            if any(expected.get(s, {}).get('timeZone') for s in ('start', 'end')) else None)
        for field in ('location', 'reminders', 'recurrence'):
            add(field, got.get(field), expected.get(field))
    return rows


def create_dashboard(run):
    run = Path(run)
    records = [json.loads(line) for line in (run / 'results.jsonl').read_text().splitlines() if line.strip()]
    metadata = json.loads((Path(__file__).parents[1] / 'evaluation/model_metadata.json').read_text())
    by_model = defaultdict(list)
    for record in records:
        by_model[record['model']].append(record)
    field_rows, model_rows = [], []
    for model, samples in by_model.items():
        scores = defaultdict(list)
        case_scores = []
        exact_scores = []
        for record in samples:
            scored = field_scores(record)
            case_scores.append(sum(score for _, score in scored) / len(scored))
            exact_scores.append(all(score == 1 for _, score in scored))
            for field, score in scored:
                scores[field].append(score)
        name = metadata.get(model, {}).get('display_name', model)
        for field in FIELDS:
            values = scores[field]
            field_rows.append({'model': name, 'field': field, 'score_percent': 100 * np.mean(values) if values else None,
                               'opportunities': len(values)})
        times = [r['seconds'] for r in samples if r['seconds'] > 0]
        costs = [r['estimated_cost_usd'] for r in samples if isinstance(r.get('estimated_cost_usd'), (int, float))]
        valid_scores = [score for score, record in zip(case_scores, samples) if record.get('prediction') is not None]
        model_rows.append({'model_id': model, 'model': name, 'provider': metadata.get(model, {}).get('provider', 'Meta'),
            'requests': len(samples), 'accuracy_percent': 100 * np.mean(case_scores),
            'strict_json': any(r.get('strict_json', False) for r in samples),
            'valid_responses': len(valid_scores),
            'api_errors': sum(r.get('outcome') == 'error' and not r.get('completion') for r in samples),
            'format_or_validation_errors': sum(r.get('outcome') == 'error' and bool(r.get('completion')) for r in samples),
            'valid_response_accuracy_percent': 100 * np.mean(valid_scores) if valid_scores else None,
            'exact_match_percent': 100 * sum(exact_scores) / len(samples),
            'mean_request_seconds': np.mean(times) if times else None,
            'total_request_seconds': sum(times),
            'costed_requests': len(costs), 'total_cost_usd': sum(costs) if costs else None,
            'observed_usd_per_1000_requests': sum(costs) / len(samples) * 1000 if costs else None,
            # Do not extrapolate a complete-run cost from partial usage coverage.
            'usd_per_1000_requests': sum(costs) / len(samples) * 1000 if len(costs) == len(samples) else None})
    summary = pd.DataFrame(model_rows).sort_values('accuracy_percent', ascending=False, kind='stable')
    fields = pd.DataFrame(field_rows)
    output = run / 'plots'; output.mkdir(exist_ok=True)
    summary.to_csv(output / 'dashboard_summary.csv', index=False)
    fields.to_csv(output / 'field_accuracy.csv', index=False)
    sns.set_theme(style='ticks', font_scale=1)
    names = summary['model'].tolist()
    colors = [COLORS[p] for p in summary['provider']]
    fig, axes = plt.subplots(2, 2, figsize=(23, 14), gridspec_kw={'width_ratios': [1, 1.15]})
    ax = axes[0, 0]
    ax.barh(names, summary['accuracy_percent'], color=colors)
    for i, row in enumerate(summary.to_dict('records')):
        ax.text(row['accuracy_percent'] + 1, i, f"{row['accuracy_percent']:.1f}%  (exact scheduling match: {row['exact_match_percent']:.1f}%)", va='center', fontsize=9)
    ax.invert_yaxis(); ax.set(xlim=(0, 155), xticks=[0, 20, 40, 60, 80, 100], title='Overall accuracy', xlabel='Mean field score per prompt (%)')
    heat = fields.pivot(index='model', columns='field', values='score_percent').reindex(index=names, columns=FIELDS)
    sns.heatmap(heat, annot=True, fmt='.0f', vmin=0, vmax=100, cmap='RdYlGn', cbar=False,
                annot_kws={'fontsize': 10}, ax=axes[0, 1])
    axes[0, 1].set(title='Score per field (%) — text fields use similarity', xlabel='', ylabel='')
    axes[0, 1].set_facecolor('#eeeeee'); axes[0, 1].tick_params(axis='x', rotation=45)
    for label in axes[0, 1].get_xticklabels(): label.set_ha('right')
    ax = axes[1, 0]; rng = np.random.default_rng(42)
    for i, row in enumerate(summary.to_dict('records')):
        samples = by_model[row['model_id']]
        times = [r['seconds'] for r in samples if r['seconds'] > 0]
        ax.scatter(times, i + rng.uniform(-.25, .25, len(times)), color=COLORS[row['provider']], alpha=.35, s=18)
        if times: ax.scatter(np.mean(times), i, marker='D', facecolors='white', edgecolors='black', zorder=3, s=65)
    ax.set_yticks(range(len(names)), [f"{r['model']}\nmean {r['mean_request_seconds']:.2f} s" if pd.notna(r['mean_request_seconds']) else f"{r['model']}\nn/a" for r in summary.to_dict('records')])
    ax.invert_yaxis(); ax.set_xscale('log'); ax.set(title='Processing time', xlabel='seconds per prompt (each dot = one prompt, diamond = mean)')
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'))
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax = axes[1, 1]
    costs = summary['total_cost_usd']
    bars = ax.barh(names, costs.fillna(0), color=colors)
    for i, row in enumerate(summary.to_dict('records')):
        cost = row['total_cost_usd']
        incomplete = row['costed_requests'] != row['requests']
        if incomplete:
            bars[i].set_hatch('//')
        text = f'${cost:.2f}' if pd.notna(cost) else 'n/a (no token usage returned)'
        if incomplete and pd.notna(cost):
            text = f"≥{text}"
        ax.annotate(text, (cost if pd.notna(cost) else 0, i), xytext=(5, 0), textcoords='offset points', va='center', fontsize=9)
    ax.invert_yaxis()
    maximum_cost = costs.max() if costs.notna().any() else 0
    ax.set(xlim=(0, max(.01, maximum_cost * 1.35)), title='Estimated token cost',
           xlabel=f'US dollars to run all {len(next(iter(by_model.values())))} text prompts')
    ax.legend(handles=[Patch(facecolor='white', edgecolor='#555555', hatch='//',
                             label='Incomplete token usage')],
              loc='lower right', frameon=False, fontsize=9)
    fig.suptitle(f"Text-Prompts (n = {len(next(iter(by_model.values())))})", fontsize=18, y=.99)
    fig.legend(handles=[Patch(color=color, label=provider) for provider, color in COLORS.items()], loc='lower center', ncol=4, frameon=False)
    fig.tight_layout(rect=(0, .04, 1, .97), w_pad=3, h_pad=3)
    for extension in ('png', 'pdf'):
        fig.savefig(output / f'text_evaluation_dashboard.{extension}', dpi=180)
    plt.close(fig)
    (output / 'SCORING.md').write_text('''# Text evaluation scoring

- Overall accuracy: average of each prompt’s applicable field scores, then average across prompts.
- Exact scheduling match: all applicable plotted fields score 1 for that prompt. The original comparator results remain in the run's summary.csv.
- Titles (summary), descriptions, temporal windows, and clarification wording/presence are excluded from dashboard scoring. Status is still scored.
- Location: case/whitespace-normalized SequenceMatcher character similarity (not semantic accuracy).
- Structured fields: exact after timestamp normalization, recurrence component ordering, and reminder ordering.
- Optional fields absent on both sides are not scored; populated fields on missing/extra events score zero.
- Invalid JSON/schema/API failures score zero.
- Equivalent schedules are accepted by expanding their dates/times and comparing settings, regardless of RRULE spelling or event grouping. All-day spans compare covered days, retaining duplicate coverage. Otherwise field differences use input order.
- Finite schedules expand completely up to 2,000 slots. Unbounded schedules compare a shared five-year horizon and must be unbounded on both sides; this is not proof of equivalence forever. Unsupported/malformed rules never receive equivalence credit.
- Assumptions, tags, and context echoes are not ground-truth event fields and are excluded.
- Request seconds: wall time around the HTTP call, including network/gateway; not provider-only generation time.
- pipeline_seconds: prompt preparation + request + JSON parsing/schema validation, excluding comparison/reporting.
- Failed attempts retain their elapsed request time. No automatic retries are added by this evaluator.
- Costs use saved provider token counts and supplied flat prices. Hatched bars show a lower-bound estimate from known usage; unknown usage is not treated as free. The complete-coverage cost column stays blank when coverage is incomplete.
- Haiku uses a strict JSON Schema request plus a JSON-only instruction, as requested. Other models use the original prompt-only format.
''')
    return output / 'text_evaluation_dashboard.png'
