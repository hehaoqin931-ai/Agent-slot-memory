"""Delayed key/value decisions with matched visible-cue controls."""

import random

from .config import Episode


VALUES = ('amber', 'cobalt', 'jade', 'ivory')
KEYS = ('kestrel', 'marten', 'osprey', 'stoat', 'heron', 'weasel', 'lynx', 'badger')
TASK = 'Use the recorded value for the requested cabinet. When asked, submit exactly one listed command.'


def build_episodes(streams, repetitions, seed, max_delay=32):
    specs = []
    rng = random.Random(seed)
    for ordinal in range(repetitions):
        for stream in range(streams):
            delay = (8, 16, max_delay)[(ordinal + stream) % 3]
            trial_seed = rng.randrange(2**31)
            for visible in (False, True):
                condition = 'visible' if visible else 'hidden'
                specs.append(Episode(f'decision-{stream:02d}-{ordinal:03d}-{condition}', 'memory_decision',
                                     task=TASK, seed=trial_seed, max_steps=delay + 1,
                                     memory_stream=f'{condition}-{stream:02d}',
                                     options={'delay': delay, 'visible_cue': visible}))
    return specs


class MemoryDecisionAdapter:
    def reset(self, spec):
        rng = random.Random(spec['seed'])
        self.key, *distractors = rng.sample(KEYS, len(KEYS))
        self.value = rng.choice(VALUES)
        self.records = [f'Cabinet {key} records value {rng.choice(VALUES)}.' for key in distractors]
        self.cue = f'Cabinet {self.key} records value {self.value}.'
        self.step_index = 0
        self.delay = spec['options']['delay']
        self.visible_cue = spec['options']['visible_cue']
        return self._packet(self.cue, forced=True, task=spec['task'])

    def step(self, action):
        if self.step_index == self.delay:
            correct = action == f'submit {self.value}'
            return self._packet('The decision was recorded.', done=True, success=correct)
        if action != 'continue':
            raise RuntimeError('the demonstration only accepts continue')
        self.step_index += 1
        if self.step_index == self.delay:
            question = f'Which value was recorded for cabinet {self.key}?'
            text = f'{self.cue} {question}' if self.visible_cue else question
            return self._packet(text, admissible=[f'submit {value}' for value in VALUES])
        return self._packet(self.records[(self.step_index - 1) % len(self.records)], forced=True)

    @staticmethod
    def _packet(text, *, forced=False, done=False, success=False, **public):
        public['text'] = text
        if forced:
            public['forced_action'] = 'continue'
            public['admissible'] = ['continue']
        return {'public': public, 'audit': {'success': success},
                'reward': float(success), 'terminated': done, 'truncated': False}

    def close(self):
        pass
