"""Paired first-action decisions from a shared LLM-written route memory."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
from statistics import mean

from .artifacts import write_json
from .bindings import strict_object
from .config import Endpoint, GenerationOptions, RuntimeConfig
from .episodic_summary.contracts import Observation, Receipt, Trace
from .episodic_summary.writer import Settings, SummaryWriter, empty_memory
from .inference import AsyncBatcher, Generation, HTTPTransport, ReplicaRegistry, Request
from .navigation_slot_eval import MODEL
from .slot_binding import SlotBank
from .slot_context import SlotSession, attach_context


ARMS = ('text_bm25', 'slot_no_phase', 'slot', 'oracle')
CHOICES = ('take left', 'take middle', 'take right')
MISSING = 'No landmark recorded.'
WORDS = re.compile(r'[a-z0-9]+')
LABEL = re.compile(r'\bK[0-9]{4}\b', re.IGNORECASE)
WRITE_TASK = 'Record directly observed landmarks for future navigation in this building.'


@dataclass(frozen=True)
class Survey:
    id: str
    observations: tuple[str, ...]
    actions: tuple[str, ...]


@dataclass(frozen=True)
class Layout:
    id: str
    current: str
    start_label: str
    surveys: tuple[Survey, ...]
    goals: tuple[tuple[str, tuple[str, ...]], ...]  # station label and ordered survey ids
    decoys: int
    kind: str


def build_layouts(count, seed):
    rng = random.Random(seed)
    for index in range(count):
        compose = (index // 6) % 2 == 1
        depth = (3 if compose else 2) + index % 3
        decoys = (3, 9)[(index // 3) % 2]
        ids = iter(rng.sample(range(1000, 9999), 7 + 2 * decoys))
        labels = iter(rng.sample(range(10000, 99999), 2 * (3 + decoys)))

        def label():
            return f'K{next(ids)}'

        start = label()
        stations = [label() for _ in range(3)]
        order = rng.sample(CHOICES, len(CHOICES))

        def observation(hub):
            return f'The junction plaque reads {hub}. Three passages are open.'

        def survey(hub, end, moves):
            corridor = f'The hallway has marker R{rng.randrange(1000, 9999)} on the wall.'
            scenes = (observation(hub),) + (corridor,) * (len(moves) - 1) + (end,)
            return Survey(f's{next(labels)}', scenes, moves)

        def path(hub, station, first):
            end = f'The arrival sign reads station {station}.'
            moves = (first,) + ('continue ahead',) * (depth - 1)
            if compose:
                transfer = label()
                split = 1 + (depth % 2)
                return (survey(hub, observation(transfer), moves[:split]), survey(transfer, end, moves[split:]))
            return (survey(hub, end, moves),)

        main = [path(start, target, order[i]) for i, target in enumerate(stations)]
        distractions = [path(label(), stations[i % 3], rng.choice(CHOICES)) for i in range(decoys)]
        selected = rng.sample(range(3), 2)
        goals = tuple((stations[i], tuple(s.id for s in main[i])) for i in selected)
        surveys = [survey for path in main + distractions for survey in path]
        all_surveys = tuple(rng.sample(surveys, len(surveys)))
        yield Layout(f'map-{index:03d}', observation(start), start, all_surveys, goals, decoys,
                     'compose' if compose else 'observed')


@dataclass(frozen=True)
class SummarySurvey:
    id: str
    observations: tuple[str, ...]
    actions: tuple[str, ...]

    def read_observation(self, index):
        return {'public': {'text': self.observations[index]}}

    def read_transition(self, index):
        return {'action': self.actions[index], 'terminated': False, 'truncated': False}


def _patch_for_smoke(survey):
    entities, facts = [], []
    for i, text in enumerate(survey.observations):
        evidence = [f'obs:{i}']
        subject = f'obs_{i}'
        entities.append({'ref': subject, 'kind': 'observation', 'label': f'Observation {i}', 'evidence': evidence})
        facts.append({'subject': subject, 'predicate': 'landmark_1', 'value': text, 'evidence': evidence})
    return {'entities': entities, 'facts': facts, 'attention': [], 'uncertainties': []}


async def summarize_survey(survey, send):
    # The existing navigation writer accepts text observations as well as RGB.
    trace = Trace(episode_id=survey.id, domain='miniworld', goal=WRITE_TASK,
                  observations=[Observation(index=i, text=o) for i, o in enumerate(survey.observations)],
                  actions=[Receipt(action=a) for a in survey.actions], complete=True)
    attempts = []

    async def generate(messages, schema):
        if send is None:
            return Generation(json.dumps(_patch_for_smoke(survey)))
        try:
            return await send('writer', messages, GenerationOptions(max_tokens=1024, temperature=0, seed=11,
                              extra_body={'structured_outputs': {'json': schema}}))
        except Exception as exc:
            attempts.append(f'{type(exc).__name__}: {exc}')
            raise

    writer = SummaryWriter(generate, Settings(prompt_version='landmark_v2'))
    end = len(survey.actions)
    result = await writer.write_window(trace, 0, end, empty_memory())
    # Reuse the production evidence checks, including the step-anchor requirements.
    session = SlotSession(survey.id, None, read_graph=False, read_phase=False)
    session.observations, session.actions = trace.observations, trace.actions
    session.commit(0, end, result.get('patch') if result['committed'] else None, result['allowed'], end)
    observations = tuple(' '.join(cue['text'] for cue in session.landmarks.get(i, [])) or MISSING
                         for i in range(end + 1))
    status = {'survey': survey.id, 'accepted': result['committed'], 'error': result['error'],
              'transport_errors': attempts}
    return SummarySurvey(survey.id, observations, survey.actions), status


def record(survey, start, end):
    return {'survey': survey.id, 'from_step': start,
            'actions': list(survey.actions[start:end]), 'landmarks': list(survey.observations[start:end + 1])}


def _words(text):
    return WORDS.findall(text.lower())


class TextIndex:
    """BM25 over the same summaries and receipts, with overlapping text spans."""

    def __init__(self, surveys):
        self.documents = []
        for survey in surveys:
            for i in range(len(survey.actions)):
                ends = {i + 1, min(i + 4, len(survey.actions))}
                self.documents.extend(record(survey, i, end) for end in sorted(ends))
        self.occurrences = [Counter(_words(' '.join(doc['landmarks'] + doc['actions'])))
                            for doc in self.documents]
        self.lengths = [sum(occ.values()) for occ in self.occurrences]
        self.avg_length = mean(self.lengths)
        self.freq = Counter(token for occ in self.occurrences for token in occ)

    def fetch(self, observation, goal):
        query = set(_words(f'{observation} {goal}'))
        n = len(self.documents)
        total = []
        for i, (occ, length) in enumerate(zip(self.occurrences, self.lengths)):
            numerator = 1.2 * (0.25 + 0.75 * length / self.avg_length)
            score = sum(math.log1p((n - self.freq[token] + 0.5) / (self.freq[token] + 0.5))
                        * occ[token] * 2.2 / (occ[token] + numerator) for token in query if occ[token])
            total.append((score, i))
        covered = set()
        ranked = []
        for score, i in sorted(total, key=lambda item: (-item[0], item[1])):
            if score <= 0:
                break
            candidate = self.documents[i]
            ids = receipt_ids([candidate])
            if ids - covered:
                covered.update(ids)
                ranked.append(candidate)
        return ranked


def train_slots(bank, memory):
    for survey in memory:
        session = SlotSession(survey.id, bank, read_graph=True, read_phase=True)
        end = len(survey.actions)
        session.ingest(survey, end)
        session.commit(0, end, None, set(), end)


class ObservedTopology:
    """Join only unambiguous public landmark ids and keep real edge provenance."""

    def __init__(self, bank):
        self.keys = {}
        for address, node in bank.nodes.items():
            labels = {match.upper() for match in LABEL.findall(node.text)}
            self.keys[address] = next(iter(labels)) if len(labels) == 1 else address
        self.edges = defaultdict(list)
        for edge in bank.outgoing.values():
            self.edges[self.keys[edge.source]].append(edge)

    def shortest(self, start, target):
        queue = deque([(start, [])])
        seen = {start}
        while queue:
            node, path = queue.popleft()
            if node == target:
                return path
            for edge in self.edges[node]:
                dest = self.keys[edge.target]
                if dest not in seen:
                    seen.add(dest)
                    queue.append((dest, [*path, edge]))
        return []


def read_slots(bank, graph, memory, observation, goal_label, *, phase):
    probe = SummarySurvey('query', (observation,), ())
    session = SlotSession(probe.id, bank, read_graph=True, read_phase=phase)
    session.ingest(probe, 0)
    matches, ranking = session._rank(0)
    anchors = dict.fromkeys(graph.keys[(item['episode_id'], item['step'])] for item in matches)
    routes = []
    for anchor in anchors:
        spans = []
        for edge in graph.shortest(anchor, goal_label):
            episode, step = edge.source
            if spans and spans[-1][0] == episode and spans[-1][2] == step:
                spans[-1] = (episode, spans[-1][1], step + 1)
            else:
                spans.append((episode, step, step + 1))
        routes.extend(record(memory[episode], start, end) for episode, start, end in spans)
    return routes, ranking


def actor_prompt(observation, goal, records, budget):
    messages = [{'role': 'system', 'content': 'Select the first action from your current junction on a previously '
                 'surveyed route to the requested station. Survey records are from this same building. Actions '
                 'and landmarks in each record are ordered. Return exactly one JSON object with an action string.'},
                {'role': 'user', 'content': f'Current observation: {observation}\nGoal: {goal}\n'
                 f'Choose one of: {", ".join(CHOICES)}.'}]
    packed = attach_context(messages, {'survey_records': records}, budget)
    evidence = json.loads(packed[-1]['content'].rsplit('\n', 1)[-1]) if packed != messages else {}
    return packed, evidence.get('survey_records', [])


def receipt_ids(records):
    return {(row['survey'], i) for row in records
            for i in range(row['from_step'], row['from_step'] + len(row['actions']))}


def mentions(text, label):
    return label.lower() in _words(text)


def delivered_route(records, route, start_label, goal_label):
    if len(route) == 1:
        return delivered_survey(records, route[0], start_label, goal_label)
    first, second = route
    transfer = LABEL.search(first.observations[-1]).group()
    return delivered_survey(records, first, start_label, transfer) and delivered_survey(
        records, second, transfer, goal_label)


def delivered_survey(records, survey, start_label, goal_label):
    relevant = [row for row in records if row['survey'] == survey.id]
    start_seen = any(row['from_step'] == 0 and mentions(row['landmarks'][0], start_label) for row in relevant)
    end_seen = any(row['from_step'] + len(row['actions']) == len(survey.actions)
                   and mentions(row['landmarks'][-1], goal_label) for row in relevant)
    required = {(survey.id, i) for i in range(len(survey.actions))}
    return start_seen and end_seen and required <= receipt_ids(relevant)


def _decide(answer):
    try:
        obj = strict_object(answer)
        if set(obj) == {'action'} and obj['action'] in CHOICES:
            return obj['action']
    except ValueError:
        pass
    return None


async def evaluate(layout, send, budget):
    summarized = await asyncio.gather(*(summarize_survey(survey, send) for survey in layout.surveys))
    memory = {survey.id: survey for survey, _ in summarized}
    original = {survey.id: survey for survey in layout.surveys}
    writer_status = [status for _, status in summarized]
    if any(row['transport_errors'] and not row['accepted'] for row in writer_status):
        raise RuntimeError(f'{layout.id}: writer transport failure in {writer_status}')
    text = TextIndex(memory.values())
    bank = SlotBank(updates=2, replay_capacity=256, replay_samples=0)
    await asyncio.to_thread(train_slots, bank, memory.values())
    graph = ObservedTopology(bank)
    rows = []
    for goal_label, gold_ids in layout.goals:
        gold = [original[gold_id] for gold_id in gold_ids]
        gold_action = gold[0].actions[0]
        goal = f'Reach station {goal_label}.'
        available = [record(memory[gold_id], 0, len(memory[gold_id].actions)) for gold_id in gold_ids]
        written = delivered_route(available, gold, layout.start_label, goal_label)
        for arm in ARMS:
            ranking = None
            if arm == 'oracle':
                records = [record(piece, 0, len(piece.actions)) for piece in gold]
            elif arm == 'text_bm25':
                records = text.fetch(layout.current, goal)
            else:
                records, ranking = read_slots(bank, graph, memory, layout.current, goal_label, phase=arm == 'slot')
            messages, packed = actor_prompt(layout.current, goal, records, budget)
            action, generation = None, None
            if send is not None:
                reply = await send('actor', messages, GenerationOptions(max_tokens=64, temperature=0, seed=11))
                action = _decide(reply.final_text)
                generation = asdict(reply)
            rows.append({'layout': layout.id, 'kind': layout.kind, 'decoys': layout.decoys, 'goal': goal_label,
                         'gold_surveys': gold_ids, 'gold_action': gold_action,
                         'depth': sum(len(piece.actions) for piece in gold),
                         'arm': arm, 'answer': action, 'correct': None if send is None else action == gold_action,
                         'writer_has_both_endpoints': written,
                         'retrieved_gold_route': delivered_route(records, gold, layout.start_label, goal_label),
                         'delivered_gold_route': delivered_route(packed, gold, layout.start_label, goal_label),
                         'receipt_count': len(receipt_ids(packed)),
                         'evidence_bytes': len(json.dumps(packed, ensure_ascii=False).encode()),
                         'records': packed, 'phase_search': ranking,
                         'generation': generation})
    return {'layout': layout.id, 'writer': writer_status, 'summary_store': [asdict(x) for x in memory.values()],
            'decisions': rows}


def _arm_summary(rows):
    paired = defaultdict(list)
    for row in rows:
        paired[row['layout']].append(row)
    decided = [r for r in rows if r['correct'] is not None]
    writer_hits = [r for r in rows if r['writer_has_both_endpoints']]
    delivered = [r for r in decided if r['delivered_gold_route']]
    return {'queries': len(rows), 'layouts': len(paired), 'writer_retained_endpoints': sum(
        r['writer_has_both_endpoints'] for r in rows), 'routes_delivered': sum(r['delivered_gold_route'] for r in rows),
        'routes_before_packing': sum(r['retrieved_gold_route'] for r in rows),
        'correct_first_actions': sum(r['correct'] for r in decided) if decided else None,
        'format_failures': sum(r['answer'] is None for r in decided) if decided else None,
        'mean_evidence_bytes': mean(r['evidence_bytes'] for r in rows) if rows else None,
        'mean_actor_prompt_tokens': mean(r['generation']['prompt_tokens'] for r in decided) if decided else None,
        'routes_delivered_when_writer_complete': sum(r['delivered_gold_route'] for r in writer_hits),
        'correct_given_delivered_route': sum(r['correct'] for r in delivered) if decided else None,
        'both_goals_correct': sum(all(r['correct'] for r in pair) for pair in paired.values()) if decided else None}


def _paired_effect(measured, test, reference, seed):
    effects = defaultdict(list)
    for layout, goal, arm in measured:
        if arm == test:
            effects[layout].append(int(measured[layout, goal, arm]) - int(measured[layout, goal, reference]))
    if not effects:
        return None
    values = [mean(v) for v in effects.values()]
    rng = random.Random(seed)
    distrib = sorted(mean(rng.choices(values, k=len(values))) for _ in range(2000))
    return {'layouts': len(values), 'delta_pp': 100 * mean(values),
            'layout_bootstrap_ci_pp': [100 * distrib[50], 100 * distrib[1949]]}


def report(results, seed):
    rows = [row for item in results for row in item.get('decisions', [])]
    errors = [{'layout': item['layout'], 'error': item['error']} for item in results if 'error' in item]
    groups = {arm: _arm_summary([r for r in rows if r['arm'] == arm]) for arm in ARMS}
    strata = {(r['kind'], r['decoys']) for r in rows}
    by_stratum = {f'{kind}_{n}_decoys': {arm: _arm_summary([r for r in rows if r['arm'] == arm
                  and r['decoys'] == n and r['kind'] == kind]) for arm in ARMS} for kind, n in sorted(strata)}
    measured = {(r['layout'], r['goal'], r['arm']): r['correct'] for r in rows
                if r['kind'] == 'compose' and r['correct'] is not None}
    effects = {f'{test}_vs_{reference}': _paired_effect(measured, test, reference, seed) if not errors else None
               for test, reference in (('slot', 'text_bm25'), ('slot_no_phase', 'text_bm25'),
                                       ('slot', 'slot_no_phase'))}
    return {'arms': groups, 'by_stratum': by_stratum, 'paired_compose_effects': effects, 'infra_errors': errors}


async def run(args, layouts):
    if args.local:
        return [await evaluate(layout, None, args.memory_bytes) for layout in layouts], None
    cfg = RuntimeConfig([Endpoint('route', args.base_url, args.model, max_concurrency=args.workers)],
                        max_batch_wait_ms=2, max_batch_size=min(args.workers, 32), request_timeout_s=180)
    registry = ReplicaRegistry(cfg.endpoints)
    transport = HTTPTransport(cfg)
    batcher = AsyncBatcher(cfg, registry, transport)
    active = asyncio.Semaphore(args.workers)

    async def one(layout):
        async with active:
            lease = registry.acquire(layout.id)

            async def send(purpose, messages, options):
                return await batcher.submit(Request(messages, messages, lease, purpose, options))

            try:
                return await evaluate(layout, send, args.memory_bytes)
            except Exception as exc:
                return {'layout': layout.id, 'error': f'{type(exc).__name__}: {exc}'}
            finally:
                registry.release(layout.id)

    try:
        await transport.ready(cfg.endpoints[0])
        return await asyncio.gather(*(one(layout) for layout in layouts)), batcher.metrics
    finally:
        await batcher.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--layouts', type=int, default=96)
    parser.add_argument('--seed', type=int, default=20261210)
    parser.add_argument('--memory-bytes', type=int, default=1800)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--base-url', default='http://127.0.0.1:8000/v1')
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--local', action='store_true', help='run a rule writer and real readers without an Actor')
    args = parser.parse_args()
    if min(args.layouts, args.workers, args.memory_bytes) < 1:
        parser.error('layout count, worker count and memory budget must be positive')
    if (args.output / 'report.json').exists():
        parser.error('use a fresh output directory')
    layouts = list(build_layouts(args.layouts, args.seed))
    encoded = json.dumps([asdict(layout) for layout in layouts], sort_keys=True).encode()
    write_json(args.output / 'manifest.json', json.loads(encoded))
    results, inference = asyncio.run(run(args, layouts))
    write_json(args.output / 'cases.json', results)
    summary = report(results, args.seed)
    write_json(args.output / 'report.json', {**summary, 'manifest_sha256': hashlib.sha256(encoded).hexdigest(),
                                          'seed': args.seed, 'model': args.model if not args.local else None,
                                          'local': args.local, 'memory_bytes': args.memory_bytes,
                                          'inference': inference})
    print(json.dumps(summary))
    return int(bool(summary['infra_errors']))


if __name__ == '__main__':
    raise SystemExit(main())
