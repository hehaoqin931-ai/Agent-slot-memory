"""Audit writer, retrieval and decision on the same simulator-labeled prefix."""

from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict
from dataclasses import dataclass
import json
import re
from pathlib import Path

from .artifacts import write_json
from .bindings import strict_object
from .config import Endpoint, GenerationOptions, RuntimeConfig
from .episodic_summary.writer import Settings, SummaryWriter, empty_memory
from .inference import AsyncBatcher, HTTPTransport, ReplicaRegistry, Request
from .navigation_slot_eval import MODEL
from .slot_binding import SlotBank
from .slot_context import SlotSession, attach_context


ARMS = ('window', 'rule_slot', 'raw_slot', 'llm_summary', 'llm_graph_only', 'llm_slot',
        'oracle_read', 'oracle_swapped')


@dataclass(frozen=True)
class Probe:
    id: str
    kind: str
    observations: tuple[str, ...]
    actions: tuple[str, ...]
    question: str
    choices: tuple[str, ...]
    gold: str
    witnesses: dict[int, tuple[str, ...]]
    sources: tuple[int, ...]
    route: tuple[str, ...] = ()

    @property
    def step(self):
        return len(self.actions)

    def read_observation(self, step):
        return {'public': {'text': self.observations[step]}}

    def read_transition(self, step):
        return {'action': self.actions[step], 'terminated': False, 'truncated': False}


def build_probes(pairs):
    fork = 'At the frosted lantern fork. Two passages are open.'
    for pair in range(pairs):
        for flipped in (0, 1):
            left, right = ('take right', 'take left') if flipped else ('take left', 'take right')
            delay = 8 + 4 * (pair % 3)
            fillers = ('A waiting area displays a neutral service number.',) * delay
            code = ('amber', 'cobalt', 'jade', 'ivory')[(pair + flipped) % 4]
            yield Probe(f'history-{pair}-{flipped}', 'history',
                        (f'Locker Kestrel records access code {code}.', *fillers, 'At locker Kestrel. The display is off.'),
                        ('wait',) * delay + ('approach locker',), 'Submit the recorded code for locker Kestrel.',
                        ('submit amber', 'submit cobalt', 'submit jade', 'submit ivory'),
                        f'submit {code}', {0: ('Kestrel', code)}, (0,))
            yield Probe(f'observed-{pair}-{flipped}', 'observed_route',
                        (fork, 'At an angled railing.', 'Station Redwood under a copper emblem.',
                         'At an angled railing.', fork, 'At a straight railing.', 'Station Juniper under a silver emblem.',
                         *fillers, fork),
                        (left, 'advance', 'turn back', 'return to fork', right, 'advance', 'leave station',
                         *('wait',) * (delay - 1), 'approach fork'),
                        'Take the first action on the shortest known route to station Redwood.',
                        ('take left', 'take right'), left, {2: ('Redwood',)}, (0,), (left, 'advance'))
            yield Probe(f'compose-{pair}-{flipped}', 'composed_route',
                        (fork, 'At hub Orion with three blue lamps.', fork, 'In a long gallery.',
                         'At hub Orion with three blue lamps.', 'Station Redwood under a copper emblem.', *fillers, fork),
                        (left, 'return to fork', right, 'pass gallery', 'advance', 'leave station',
                         *('wait',) * (delay - 1), 'approach fork'),
                        'Take the first action on the shortest known route to station Redwood.',
                        ('take left', 'take right'), left, {1: ('Orion',), 4: ('Orion',), 5: ('Redwood',)},
                        (0, 2), (left, 'advance'))


def _rule_patch(case, start, end):
    entities, facts = [], []
    for step in range(start, end + 1):
        ref = f'obs_{step}'
        evidence = [f'obs:{step}']
        entities.append({'ref': ref, 'kind': 'observation', 'label': f'Observation {step}', 'evidence': evidence})
        facts.append({'subject': ref, 'predicate': 'landmark_1', 'value': case.observations[step],
                      'evidence': evidence})
    return {'entities': entities, 'facts': facts, 'attention': [], 'uncertainties': []}


def _new_session(case, arm):
    uses_slot = arm.endswith('slot') or arm == 'llm_graph_only'
    bank = SlotBank(updates=2, replay_capacity=256, replay_samples=0) if uses_slot else None
    return SlotSession(case.id, bank, read_graph=True, read_phase=arm != 'llm_graph_only')


def _windows(step):
    yield 0, 0
    for start in range(0, step - 1, 4):
        yield start, min(start + 4, step - 1)


def _covers(text, words):
    return all(re.search(rf'\b{re.escape(word)}\b', text, re.IGNORECASE) for word in words)


def score(case, session, context):
    written = sum(any(f'obs:{step}' in item['evidence'] and _covers(item['text'], words)
                      for item in session.landmarks.get(step, [])) for step, words in case.witnesses.items())
    matches = context.get('historical_matches', [])
    witness_items = [*context.get('historical_landmarks', []),
                     *(l for m in matches for l in m.get('landmarks', []))]
    routes = context.get('observed_routes', [])
    route_candidate = bool(case.route) and any(tuple(item['actions']) == case.route
        and item['from_step'] in case.sources and item['to_step'] == max(case.witnesses) for item in routes)
    grounded = sum(0 <= item['from_step'] < item['to_step'] < case.step
                   and tuple(item['actions']) == case.actions[item['from_step']:item['to_step']] for item in routes)
    delivered = sum(
        any(f'obs:{step}' in item['evidence'] and _covers(item['text'], words) for item in witness_items)
        or any(route['to_step'] == step and any(_covers(text, words) for text in route['landmarks_at_end'])
               for route in routes) for step, words in case.witnesses.items())
    raw_delivered = sum(
        any(m['step'] == step and _covers(m['observation_excerpt'], words) for m in matches)
        or any(route['to_step'] == step and _covers(route.get('observation_at_end', ''), words)
               for route in routes) for step, words in case.witnesses.items())
    return {'written': written, 'required_witnesses': len(case.witnesses),
            'source_hit_at_3': any(m['step'] in case.sources for m in matches),
            'delivered_witnesses': delivered, 'raw_match_witnesses': raw_delivered,
            'required_route_present': route_candidate if case.route else None,
            'returned_routes': len(routes), 'receipt_supported_routes': grounded}


def _oracle(case):
    context = {'historical_landmarks': [{'text': case.observations[step], 'step': step, 'evidence': [f'obs:{step}']}
                                        for step in case.witnesses]}
    if case.route:
        context['observed_routes'] = [{'actions': list(case.route), 'from_step': case.sources[0],
                                      'to_step': max(case.witnesses), 'landmarks_at_end': ['Station Redwood'],
                                      'source_receipts': [0, 4] if case.kind == 'composed_route' else [0, 1]}]
    return context


def _swapped_oracle(case, alternate):
    context = _oracle(case)
    if case.route:
        context['observed_routes'][0]['actions'][0] = alternate
    else:
        value = alternate.removeprefix('submit ')
        truth = case.gold.removeprefix('submit ')
        context['historical_landmarks'][0]['text'] = case.observations[0].replace(truth, value)
    return context


def _actor_messages(case, context, budget):
    history = '\n'.join(f'{case.observations[i]} | executed {case.actions[i]}'
                        for i in range(case.step - 3, case.step))
    prompt = (f'{case.question}\nRecent observations and actions:\n{history}\n'
              f'Now: {case.observations[-1]}\nChoose one: {", ".join(case.choices)}')
    base = [{'role': 'system', 'content': 'Choose an action supported by the evidence. Return JSON with only the action field.'},
            {'role': 'user', 'content': prompt}]
    messages = attach_context(base, context, budget)
    packed = json.loads(messages[-1]['content'].rsplit('\n', 1)[-1]) if messages != base else {}
    return messages, packed


async def run_case(case, send, *, budget, local):
    arms = ('window', 'rule_slot', 'raw_slot', 'oracle_read') if local else ARMS
    sessions = {arm: _new_session(case, arm) for arm in arms}
    for session in sessions.values():
        session.ingest(case, case.step)
    trace = sessions['window'].trace({'spec': {'environment': 'memory_decision'}, 'episode_id': case.id,
                                     'task_text': case.question, 'end_reason': None})

    async def generate(messages, schema):
        return await send('writer', messages, GenerationOptions(max_tokens=1536, temperature=0, seed=11,
                                                                 extra_body={'structured_outputs': {'json': schema}}))

    writer = SummaryWriter(generate, Settings(prompt_version='landmark_v2'))
    writes = []
    for start, end in _windows(case.step):
        allowed = {f'obs:{i}' for i in range(start, end + 1)} | {f'action:{i}' for i in range(start, end)}
        if local:
            llm = None
        else:
            decoded = await writer.write_window(trace, start, end, empty_memory())
            llm = decoded['patch'] if decoded['committed'] else None
            writes.append({'span': [start, end], 'accepted': decoded['committed'], 'error': decoded['error']})
        for arm, session in sessions.items():
            patch = _rule_patch(case, start, end) if arm == 'rule_slot' else llm if arm.startswith('llm_') else None
            session.commit(start, end, patch, allowed, end)

    rows = []
    alternate = case.choices[(case.choices.index(case.gold) + 1) % len(case.choices)]
    for arm, session in sessions.items():
        context, ranking = session.fetch(case.step, case.question, 4)
        if arm == 'window':
            context = {}
        elif arm == 'oracle_read':
            context = _oracle(case)
        elif arm == 'oracle_swapped':
            context = _swapped_oracle(case, alternate)
        messages, packed = _actor_messages(case, context, budget)
        action = None
        if not local:
            answer = await send('actor', messages, GenerationOptions(max_tokens=80, temperature=0, seed=11))
            try:
                value = strict_object(answer.final_text)
                if set(value) == {'action'} and value['action'] in case.choices:
                    action = value['action']
            except ValueError:
                pass
        rows.append({'case': case.id, 'kind': case.kind, 'arm': arm, 'gold': case.gold, 'action': action,
                     'gold_witnesses': case.witnesses, 'gold_route': list(case.route),
                     'correct': action == case.gold if not local else None,
                     'followed_swapped_evidence': action == alternate if arm == 'oracle_swapped' else None,
                     'before_packing': score(case, session, context), 'delivered': score(case, session, packed),
                     'ranking': ranking, 'actor_context': packed, 'writer_windows': writes if arm.startswith('llm_') else []})
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['kind'], row['arm']].append(row)
    report = []
    for (kind, arm), cases in groups.items():
        scores = [c['delivered'] for c in cases]
        report.append({'kind': kind, 'arm': arm, 'cases': len(cases),
                       'all_witnesses_written': sum(s['written'] == s['required_witnesses'] for s in scores),
                       'source_hits_at_3': sum(s['source_hit_at_3'] for s in scores),
                       'all_witnesses_delivered': sum(s['delivered_witnesses'] == s['required_witnesses'] for s in scores),
                       'all_raw_witnesses_delivered': sum(s['raw_match_witnesses'] == s['required_witnesses'] for s in scores),
                       'required_routes_delivered': sum(s['required_route_present'] is True for s in scores) if kind != 'history' else None,
                       'correct_actions': sum(c['correct'] is True for c in cases) if cases[0]['correct'] is not None else None,
                       'followed_swapped_evidence': sum(c['followed_swapped_evidence'] is True for c in cases)
                       if arm == 'oracle_swapped' else None})
    return report


async def run(args):
    if args.local:
        async def evaluate(case):
            return await run_case(case, None, budget=args.memory_bytes, local=True)

        return [row for case in build_probes(args.pairs) for row in await evaluate(case)]

    cfg = RuntimeConfig([Endpoint('probe', args.base_url, args.model, max_concurrency=args.workers)],
                        max_batch_wait_ms=2, max_batch_size=args.workers)
    registry = ReplicaRegistry(cfg.endpoints)
    transport = HTTPTransport(cfg)
    inference = AsyncBatcher(cfg, registry, transport)
    gate = asyncio.Semaphore(args.workers)

    async def evaluate(case):
        async with gate:
            lease = registry.acquire(case.id)

            async def send(purpose, messages, options):
                return await inference.submit(Request(messages, messages, lease, purpose, options))

            try:
                return await run_case(case, send, budget=args.memory_bytes, local=False)
            finally:
                registry.release(case.id)

    try:
        await transport.ready(cfg.endpoints[0])
        cases = list(build_probes(args.pairs))
        grouped = await asyncio.gather(*(evaluate(case) for case in cases), return_exceptions=True)
        return [row for case, group in zip(cases, grouped) for row in (
            [{'case': case.id, 'error': str(group)}] if isinstance(group, Exception) else group)]
    finally:
        await inference.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--pairs', type=int, default=4)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--memory-bytes', type=int, default=12288)
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--base-url')
    parser.add_argument('--local', action='store_true', help='execute rule/Slot readout only, with no model requests')
    args = parser.parse_args()
    if min(args.pairs, args.workers, args.memory_bytes) <= 0 or (not args.local and not args.base_url):
        parser.error('use positive budgets and either --local or a vLLM --base-url')
    rows = asyncio.run(run(args))
    errors = [row for row in rows if 'error' in row]
    write_json(args.output, {'local': args.local, 'model': args.model if not args.local else None,
                            'summary': summarize([row for row in rows if 'arm' in row]), 'rows': rows})
    return int(bool(errors))


if __name__ == '__main__':
    raise SystemExit(main())
