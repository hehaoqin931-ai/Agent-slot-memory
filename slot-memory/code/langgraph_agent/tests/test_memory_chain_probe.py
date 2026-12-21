import asyncio
import json
import re

from langgraph_agent.inference import Generation
from langgraph_agent.memory_chain_probe import _rule_patch, _windows, build_probes, run_case


def test_probe_separates_trace_recall_from_route_composition():
    observed, composed = list(build_probes(1))[1:3]
    for case, expected in ((observed, True), (composed, False)):
        rows = asyncio.run(run_case(case, None, budget=12288, local=True))
        records = {row['arm']: row['delivered'] for row in rows}
        assert records['rule_slot']['written'] == len(case.witnesses)
        assert records['rule_slot']['required_route_present'] is expected
        assert records['oracle_read']['required_route_present']
        assert not records['window']['required_route_present']
        assert records['rule_slot']['returned_routes'] == records['rule_slot']['receipt_supported_routes']


def test_shared_llm_writer_and_real_prompt_packing_have_separate_scores():
    case = next(build_probes(1))
    spans = iter(_windows(case.step))
    calls = []

    async def send(purpose, messages, options):
        calls.append(purpose)
        if purpose == 'writer':
            return Generation(json.dumps(_rule_patch(case, *next(spans))))
        prompt = messages[-1]['content']
        value = re.search(r'Locker Kestrel records access code (\w+)', prompt)
        return Generation(json.dumps({'action': f'submit {value[1]}' if value else 'submit ivory'}))

    rows = asyncio.run(run_case(case, send, budget=12288, local=False))
    records = {row['arm']: row for row in rows}
    assert calls.count('writer') == len(list(_windows(case.step)))
    assert records['llm_slot']['correct']
    assert records['llm_slot']['delivered']['delivered_witnesses'] == 1
    assert records['oracle_read']['correct'] and not records['window']['correct']
    assert records['oracle_swapped']['followed_swapped_evidence']
    assert records['raw_slot']['delivered']['raw_match_witnesses'] == 1
    assert records['raw_slot']['delivered']['written'] == 0
    smaller = asyncio.run(run_case(case, None, budget=30, local=True))
    rule = next(row for row in smaller if row['arm'] == 'rule_slot')
    assert rule['before_packing']['delivered_witnesses'] == 1
    assert rule['delivered']['delivered_witnesses'] == 0
