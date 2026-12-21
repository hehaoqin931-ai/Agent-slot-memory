import asyncio
from collections import Counter
import json

from langgraph_agent.inference import Generation
from langgraph_agent.slot_route_eval import (
    Survey, _patch_for_smoke, build_layouts, evaluate, report,
)


def test_composition_requires_two_separately_recorded_surveys():
    layout = list(build_layouts(12, 20261210))[-1]
    assert layout.kind == 'compose' and layout.decoys == 9
    surveys = {survey.id: survey for survey in layout.surveys}
    starts = []
    for goal, ids in layout.goals:
        first, second = (surveys[key] for key in ids)
        assert first.observations[0] == layout.current
        assert first.observations[-1] == second.observations[0]
        assert goal in second.observations[-1]
        assert not any(s.observations[0] == layout.current and goal in s.observations[-1]
                       for s in layout.surveys)
        starts.append(first.actions[0])
    assert starts[0] != starts[1]

    result = asyncio.run(evaluate(layout, None, 1800))
    for row in result['decisions']:
        if row['arm'] in ('slot', 'slot_no_phase'):
            assert row['delivered_gold_route']
            assert row['phase_search']['phase_used'] == (row['arm'] == 'slot')
            assert sum(record['survey'] in row['gold_surveys'] for record in row['records']) == 2
        for item in row['records']:
            start = item['from_step']
            assert item['actions'] == list(surveys[item['survey']].actions[start:start + len(item['actions'])])


def test_writer_once_per_survey_with_two_goals_and_shared_actor_protocol():
    layout = next(build_layouts(1, 20261210))
    calls = Counter()
    writer_goals = set()

    async def send(purpose, messages, options):
        calls[purpose] += 1
        if purpose == 'writer':
            payload = json.loads(messages[-1]['content'][0]['text'])
            writer_goals.add(payload['goal'])
            # Prefix evidence only. Drop a single span to exercise summary-only retrieval.
            texts = tuple(row['text'] for row in payload['observations'])
            actions = tuple(row['action'] for row in payload['actions'])
            source = Survey('fixture', texts, actions)
            patch = _patch_for_smoke(source)
            if any(goal in texts[-1] for goal, _ in layout.goals):
                patch['facts'].pop()
            return Generation(json.dumps(patch))
        assert 'Current observation: ' + layout.current in messages[-1]['content']
        assert 'gold_action' not in messages[-1]['content']
        return Generation('{"action":"take middle"}', prompt_tokens=60)

    result = asyncio.run(evaluate(layout, send, 1800))
    assert calls == {'writer': len(layout.surveys), 'actor': 8}
    assert len(writer_goals) == 1
    assert all(not row['writer_has_both_endpoints'] for row in result['decisions'])
    for row in result['decisions']:
        assert row['delivered_gold_route'] == (row['arm'] == 'oracle')
    assert report([result], 11)['arms']['slot']['queries'] == 2
