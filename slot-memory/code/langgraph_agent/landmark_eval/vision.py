"""Optional frozen VLM. Cache by model and public request only, never by label."""
import hashlib
import json

from vlm_miniworld_lora_ppo.junction_env import PALETTE, SHAPES
from ..stitched_v2.public import digest
from ..stitched_v2.report import atomic
from .world import at, pose_path
from .score import annotations
from .actor_probe import actor_prompt, decode, margin
from .recognition import CODES as VOCAB_CODES, FULL, CROP, crop, hybrid, parse_code, recognize, text_prompt

CODES = {c+'_'+s for c, _ in PALETTE for s in SHAPES} | {'none'}
WRITER = (
    "Identify the floor marker in your CURRENT room at the bottom of this image. "
    "Ignore distant floors and wall signs. Respond with just color_shape or none if unmarked. "
    "Colors: " + ', '.join(c for c, _ in PALETTE) + ". Shapes: " + ', '.join(SHAPES) + "."
)
ACTOR = (
    "You are at a T junction in a maze. Reach SUN. Choose exactly LEFT or RIGHT. "
    "Each past action turns then advances one room. BACK turns around then advances. "
    "Each scan lists openings clockwise (front, right, back, left), 1 means open. "
    "The tag SUN or MOON is reported only in past visits. Different rooms may share markers. "
    "Use the memory if available. Return only LEFT or RIGHT."
)


class Vision:
    def __init__(self, env, session, cache, identity, *, writer='vlm', constrained=False,
                 actor_input='rgb', readout='direct', templates=None, bias=0.0):
        self.env, self.session, self.cache, self.identity = env, session, cache, identity
        self.frames, self.writes, self.reads = {}, {}, {}
        self.writer, self.constrained = writer, constrained
        self.bias = bias
        self.actor_input, self.readout, self.templates = actor_input, readout, templates

    def image(self, cell, h):
        if (cell, h) not in self.frames:
            self.frames[cell, h] = at(self.env, cell, h)
        return self.frames[cell, h]

    def ask(self, prompt, frames, choices=None, scores=False):
        hashes = [hashlib.sha256(f.tobytes()).hexdigest() for f in frames]
        opts = {}
        if choices:
            if self.identity[2] == 'sglang':
                opts['regex'] = '('+'|'.join(choices)+')'
            else:
                opts['structured_outputs'] = {'choice': list(choices)}
        if scores:
            opts.update(logprobs=True, top_logprobs=2)
        request = dict(identity=self.identity, prompt=prompt, frames=hashes,
                       options=opts, max_tokens=1 if scores else 64)
        key = digest(request)
        path = self.cache / (key+'.json')
        if path.exists():
            event = json.loads(path.read_text())
            if digest({k: event[k] for k in request}) != key:
                raise ValueError('cache identity mismatch')
        else:
            content = [{'type': 'image'} for _ in frames]+[{'type': 'text', 'text': prompt}]
            raw = self.session.actor(dict(messages=[dict(role='user', content=content)], frames=frames,
                                          diagnostics=True, extra_body=opts, max_tokens=request['max_tokens']))
            if scores:
                margin(raw, choices)
            event = dict(request, response=raw)
            atomic(path, json.dumps(event))
        return event['response'], key

    def audit(self, cell, h, truth):
        item = self.writes[cell, h]
        item.update(truth=truth, correct=item['cue'] == truth)

    def write(self, cell, h, truth=None, *, description=None):
        if (cell, h) not in self.writes:
            if self.writer == 'pixel':
                rgb = self.image(cell, h)
                code, diag = recognize(rgb, self.templates)
                item = dict(key=hashlib.sha256(rgb.tobytes()).hexdigest(), cue=code, **diag)
            else:
                if self.writer == 'text':
                    if not description:
                        raise ValueError('missing public text observation')
                    prompt, frames = text_prompt(description), []
                else:
                    prompt = {'vlm': WRITER, 'crop': CROP, 'full': FULL, 'verified': CROP, 'hybrid': CROP}[self.writer]
                    frame = self.image(cell, h)
                    frames = [crop(frame) if self.writer in ('crop', 'verified', 'hybrid') else frame]
                raw, key = self.ask(prompt, frames, VOCAB_CODES if self.constrained else None)
                s = raw['text'].strip().lower()
                strict = s in CODES
                code = s if strict else ('unknown' if self.writer == 'vlm' else parse_code(s))
                item = dict(key=key, cue=code, raw=raw.get('raw_text', raw['text']), strict=strict,
                            finish=raw.get('finish_reason'), normalized=not strict and code in CODES)
                if self.writer == 'hybrid':
                    mixed = hybrid(frame, s)
                    item.update(llm_cue=code, corrected=code != mixed, cue=mixed)
                if self.writer == 'verified':
                    cv, diag = recognize(frame, self.templates)
                    item.update(llm_cue=code, pixel_cue=cv, pixel_stats=diag,
                                corrected=cv not in ('none', 'unknown') and cv != code)
                    if item['corrected']:
                        item['cue'] = cv
            item['valid'] = item['cue'] in CODES
            self.writes[cell, h] = item
        if truth is not None:  # compatibility with the original single-frame probe
            self.audit(cell, h, truth)
        return self.writes[cell, h]['cue']

    def decide(self, prefix, query, memory):
        images = [] if self.actor_input == 'text' else [self.image(c, h) for c, h in pose_path(prefix)]
        if self.readout == 'balanced':
            records = [self.ask(actor_prompt(query, memory, reverse), images, ('A','B'), True)
                       for reverse in (False, True)]
            a, b = [margin(r) for r, _ in records]
            keys = [k for _, k in records]
            key = digest(keys)
            self.reads[key] = dict(ab=a, ba=b, score=(a-b)/2, requests=keys,
                                   mapping_consistent=a*b < 0)
            return decode(a, b), key
        prompt = ACTOR+'\nMemory: '+memory+'\nRecent views (marker, openings, incoming move): '+json.dumps(query)
        if self.readout == 'scores':
            choices = ('LEFT', 'RIGHT')
            raw, key = self.ask(prompt, images, choices, True)
            raw_score = margin(raw, choices)
            self.reads[key] = dict(raw_score=raw_score, bias=self.bias, score=raw_score-self.bias)
            return decode(raw_score, self.bias), key
        raw, key = self.ask(prompt, images)
        answer = raw['text'].strip()
        return (answer if answer in ('LEFT', 'RIGHT') else ''), key


def text_memory(traces, query, tags, other, rag=False):
    lines, flat = [], 0
    for trace in traces:
        episode = []
        for v in trace:
            label = 'SUN' if flat in tags else 'MOON' if flat in other else '-'
            episode.append([*v, label])
            flat += 1
        lines.append(episode)
    if rag:
        # Rank episodes by frozen public observation embeddings, including goal evidence.
        from .memory import feature, histories
        import torch
        from torch.nn.functional import cosine_similarity
        def score(i):
            episode = torch.stack([feature(t) for t in histories(traces[i])])
            sim = cosine_similarity(episode, feature(query).unsqueeze(0)).max()
            return float(sim)+int(any(v[3] == 'SUN' for v in lines[i]))
        lines = [lines[i] for i in sorted(range(len(lines)), key=score, reverse=True)[:4]]
    return 'Episodes [marker, openings, incoming move, tag]: '+json.dumps(lines, separators=(',', ':'))


def actor_rows(vision, demos, traces, queries, pairs, predictions, arms):
    _, labels = annotations(demos)
    for row in predictions:
        i, v = row['pair'], row['version']
        q = pairs[i]
        side = q.label_order ^ v
        targets = [labels[p[-1]] for p in (q.left, q.right)]
        for arm in arms:
            if arm in ('text', 'rag'):
                memory = text_memory(traces, queries[i], targets[side], targets[1-side], arm == 'rag')
            elif arm == 'none':
                memory = 'Unavailable'
            else:
                advice = {'oracle': row['answer'], 'wrong': ('RIGHT' if row['answer'] == 'LEFT' else 'LEFT')}
                memory = 'Suggested first branch: '+(advice.get(arm, row['action']) or 'unavailable')
            action, key = vision.decide(q.prefix, queries[i], memory)
            yield dict(arm=arm, pair=i, version=v, key=key, answer=row['answer'], action=action,
                       correct=int(action == row['answer']), invalid=not action, **vision.reads.get(key, {}))
