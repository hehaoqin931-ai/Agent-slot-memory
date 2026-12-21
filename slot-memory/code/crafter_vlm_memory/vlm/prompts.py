"""Prompt templates and the unified memory-injection formatter."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from ..core.schemas import (
    CRAFTER_ACTIONS,
    VITAL_STATS,
    MemoryCategory,
    MemoryItem,
)

SYSTEM_PROMPT = f"""You are an autonomous survival agent playing Crafter (a 2D grid-based survival and crafting game).
Your goal is to survive as long as possible (keep health, food, drink, energy > 0) and unlock as many achievements as possible (collect wood/stone/coal/iron, build crafting table/furnace, craft pickaxes/swords).

Valid actions (choose EXACTLY ONE):
{list(CRAFTER_ACTIONS)}

CRITICAL RULES:
1. You MUST check the <RETRIEVED_MEMORY> before choosing an action.
2. Do NOT repeat an action that memory says recently failed or is blocked.
3. Before any "make_*" or "place_*" action, verify prerequisites against your Inventory and <RETRIEVED_MEMORY>.
4. Output ONLY a valid JSON object matching the required schema."""

USER_PROMPT_TEMPLATE = """### 1. Current Observation (Ground-Truth HUD)
- Episode: {episode_id} | Step: {step_id}
- Position: {player_pos} | Facing: {facing}
- Vital Stats: Health={health}/9, Food={food}/9, Drink={drink}/9, Energy={energy}/9
- Inventory: {inventory_str}
- Unlocked Achievements ({num_ach}/22): {achievements_str}
- Previous Subgoal: {prev_subgoal}
- HUD Summary:
{hud_summary}

### 2. <RETRIEVED_MEMORY>
{formatted_prompt_block}
</RETRIEVED_MEMORY>

### 3. Decision Task
Choose the single best action using the attached game screen, HUD and <RETRIEVED_MEMORY>.
Reply with ONLY one compact single-line JSON object (no markdown, no prose) with EXACTLY these keys:
{{"memory_check":"<=8 words or None","precondition_check":"<=8 words","current_subgoal":"<=8 words","reasoning":"<=12 words","action_name":"exact_action_from_valid_list"}}"""

SECTION_ORDER = [
    (MemoryCategory.FAILURE_LESSON, '[AVOID / LESSONS]'),
    (MemoryCategory.CRAFTING_RULE, '[CRAFTING RULES]'),
    (MemoryCategory.SPATIAL_RESOURCE, '[SPATIAL / RESOURCES]'),
    (MemoryCategory.GOAL_STATE, '[RECENT HISTORY]'),
]

EMPTY_MEMORY_TEXT = '(No retrieved memory.)'


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, int(math.ceil(len(text) / 4.0)))


def format_memory_block(
    items: List[MemoryItem],
    recent_lines: Optional[List[str]] = None,
    max_memory_tokens: int = 600,
) -> Tuple[str, List[MemoryItem], int]:
    """Render memory items into the shared <RETRIEVED_MEMORY> block.

    Ordering is fixed: [AVOID / LESSONS] -> [CRAFTING RULES] ->
    [SPATIAL / RESOURCES] -> [RECENT HISTORY]. Items keep their backend
    priority within each section, and the total estimated tokens never
    exceeds ``max_memory_tokens``.
    """
    max_memory_tokens = max(1, int(max_memory_tokens))
    sections: List[Tuple[str, List[Tuple[str, Optional[MemoryItem]]]]] = []
    for category, header in SECTION_ORDER:
        entries: List[Tuple[str, Optional[MemoryItem]]] = []
        for item in items:
            if item.superseded:
                continue
            if item.category == category:
                entries.append((f'- ({item.memory_id}) {item.content}', item))
        if category == MemoryCategory.GOAL_STATE and recent_lines:
            for line in recent_lines:
                entries.append((f'- Recent: {line}', None))
        if entries:
            sections.append((header, entries))

    kept_items: List[MemoryItem] = []
    lines: List[str] = []
    used_tokens = 0
    for header, entries in sections:
        header_tokens = estimate_tokens(header + '\n')
        section_lines: List[str] = []
        section_used = 0
        section_kept: List[MemoryItem] = []
        for line, item in entries:
            line_tokens = estimate_tokens(line + '\n')
            if used_tokens + header_tokens + section_used + line_tokens > max_memory_tokens:
                continue
            section_lines.append(line)
            section_used += line_tokens
            if item is not None:
                section_kept.append(item)
        if section_lines:
            lines.append(header)
            lines.extend(section_lines)
            used_tokens += header_tokens + section_used
            kept_items.extend(section_kept)
    if not lines:
        return '', [], 0
    block = '\n'.join(lines)
    token_estimate = estimate_tokens(block)
    # Character estimate can be marginally higher after joining; trim safely.
    while token_estimate > max_memory_tokens and lines:
        lines.pop()
        while lines and lines[-1].startswith('['):
            lines.pop()
        block = '\n'.join(lines)
        token_estimate = estimate_tokens(block)
        kept_items = [it for it in kept_items if f'({it.memory_id})' in block]
    return block, kept_items, token_estimate


def render_user_prompt(obs, recall_result, prev_subgoal: str) -> str:
    inventory_str = (
        ', '.join(f'{k}={v}' for k, v in sorted(obs.inventory.items())) or 'empty'
    )
    unlocked = sorted(
        f'{name}={count}' for name, count in obs.achievements.items() if count > 0
    )
    achievements_str = ', '.join(unlocked) if unlocked else 'none'
    stats = {key: int(obs.stats.get(key, 0) or 0) for key in VITAL_STATS}
    block = (recall_result.formatted_prompt_block or '').strip() or EMPTY_MEMORY_TEXT
    return USER_PROMPT_TEMPLATE.format(
        episode_id=obs.episode_id,
        step_id=obs.step_id,
        player_pos=tuple(obs.player_pos),
        facing=tuple(obs.facing),
        health=stats['health'],
        food=stats['food'],
        drink=stats['drink'],
        energy=stats['energy'],
        inventory_str=inventory_str,
        num_ach=len(unlocked),
        achievements_str=achievements_str,
        prev_subgoal=prev_subgoal or 'None',
        hud_summary=obs.hud_summary or '(omitted)',
        formatted_prompt_block=block,
    )


def build_decision_messages(obs, recall_result, prev_subgoal: str) -> List[Dict[str, Any]]:
    user_text = render_user_prompt(obs, recall_result, prev_subgoal)
    content: List[Dict[str, Any]] = [{'type': 'text', 'text': user_text}]
    if obs.image_b64:
        content.append({
            'type': 'image_url',
            'image_url': {'url': f'data:image/png;base64,{obs.image_b64}'},
        })
    return [
        {'role': 'system', 'content': SYSTEM_PROMPT},
        {'role': 'user', 'content': content},
    ]
