"""Aggregate experiment reports into Markdown and CSV comparison tables."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List

COLUMNS = [
    ('group', lambda name, r: name),
    ('backend', lambda name, r: r.get('backend') or ''),
    ('episodes', lambda name, r: r.get('episodes')),
    ('mean_steps', lambda name, r: _fmt(r.get('mean_steps'))),
    ('mean_achievements', lambda name, r: _fmt(r.get('mean_achievements'))),
    ('mean_crafter_score', lambda name, r: _fmt(r.get('mean_crafter_score'))),
    ('invalid_action_rate', lambda name, r: _fmt(r.get('invalid_action_rate'))),
    ('slope_achievements', lambda name, r: _fmt(r.get('cross_episode_slope_achievements'))),
    ('slope_steps', lambda name, r: _fmt(r.get('cross_episode_slope_steps'))),
    ('avg_memory_tokens', lambda name, r: _fmt(r.get('avg_memory_tokens'))),
    ('avg_memory_latency_ms', lambda name, r: _fmt(r.get('avg_memory_latency_ms'))),
    ('parse_errors_total', lambda name, r: r.get('parse_errors_total')),
    ('total_requests', lambda name, r: r.get('total_requests')),
    ('total_prompt_tokens', lambda name, r: r.get('total_prompt_tokens')),
    ('total_completion_tokens', lambda name, r: r.get('total_completion_tokens')),
]


def _fmt(value: Any) -> str:
    if isinstance(value, (int, float)):
        return f'{value:.4f}'
    return '' if value is None else str(value)


def write_report(named_reports: Dict[str, Dict[str, Any]], output_dir) -> Dict[str, str]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: List[List[Any]] = []
    for name, report in named_reports.items():
        rows.append([fn(name, report) for _col, fn in COLUMNS])

    csv_path = output_dir / 'comparison.csv'
    with open(csv_path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow([col for col, _ in COLUMNS])
        writer.writerows(rows)

    md_lines = [
        '# Memory architecture comparison',
        '',
        '| ' + ' | '.join(col for col, _ in COLUMNS) + ' |',
        '| ' + ' | '.join('---' for _ in COLUMNS) + ' |',
    ]
    for row in rows:
        md_lines.append('| ' + ' | '.join(str(cell) for cell in row) + ' |')
    md_lines.append('')
    md_path = output_dir / 'comparison.md'
    md_path.write_text('\n'.join(md_lines), encoding='utf-8')
    return {'csv': str(csv_path), 'markdown': str(md_path)}
