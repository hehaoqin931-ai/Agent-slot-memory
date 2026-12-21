"""Evaluate returning to the origin after an executed outbound demonstration."""

from copy import deepcopy
import math


class ReturnNavigation:
    def __init__(self, domain, adapter):
        self.domain = domain
        self.adapter = adapter

    def reset(self, spec):
        self.spec = spec
        packet = self.adapter.reset(spec)
        options = spec['options']
        if self.domain == 'minigrid':
            from vlm_minigrid.environment import shortest_actions
            codes = shortest_actions(self.adapter.env, tuple(options['goal'])) or []
            self.outbound = [('LEFT', 'RIGHT', 'FORWARD')[code] for code in codes]
        else:
            self.outbound = room_actions(self.adapter.env.unwrapped.geometry, options)
        if not self.outbound:
            raise RuntimeError('return task requires a reachable, nontrivial demonstration')
        self.index = 0
        self.return_steps = 0
        packet['public']['forced_action'] = self.outbound[0]
        return packet

    def step(self, action):
        packet = self.adapter.step(action)
        if self.index < len(self.outbound):
            if action != self.outbound[self.index]:
                raise RuntimeError('demonstration action does not match the protocol')
            self.index += 1
            if self.index < len(self.outbound):
                if packet['terminated'] or packet['truncated']:
                    raise RuntimeError('demonstration ended before the planned turnaround')
                packet['public']['forced_action'] = self.outbound[self.index]
                return packet
            if not packet['audit'].get('success'):
                raise RuntimeError('demonstration did not reach the turnaround landmark')
            heading = (self.adapter.env.agent_dir if self.domain == 'minigrid'
                       else round(packet['audit']['heading'] / (math.pi / 2)) * (math.pi / 2))
            back = deepcopy(self.spec)
            options = back['options']
            options['start'], options['goal'] = options['goal'], options['start']
            options['heading'] = heading
            packet = self.adapter.reset(back)
            packet['public'].pop('task', None)
            packet['public']['feedback'] = {'result': 'demonstration reached the turnaround'}
        else:
            self.return_steps += 1
            cap = self.spec['options'].get('return_decision_limit')
            if cap and self.return_steps >= cap and not packet['terminated']:
                packet['truncated'] = True
        packet['public']['navigation_phase'] = 'return'
        return packet

    def close(self):
        self.adapter.close()


def room_actions(geometry, options):
    from vlm_miniworld_lora_ppo.junction_env import next_cell

    heading = round(options['heading'] / (math.pi / 2)) % 4
    path = geometry.bfs_path(tuple(options['start']), tuple(options['goal']))
    actions = []
    for cell, target in zip(path, path[1:]):
        direction = next(i for i in range(4) if next_cell(cell, i * math.pi / 2) == target)
        turns = (direction - heading) % 4
        actions.extend(['LEFT'] * turns if turns <= 2 else ['RIGHT'])
        actions.append('FORWARD')
        heading = direction
    return actions
