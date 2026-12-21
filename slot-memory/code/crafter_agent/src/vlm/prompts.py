"""Crafter actor prompts from the framework and reference plans."""

PASSIVE_SYSTEM = 'You are an autonomous survival agent playing Crafter (a 2D grid-based survival and crafting game).\nYour goal is to survive as long as possible (keep health, food, drink, energy > 0) and unlock as many achievements as possible (collect wood/stone/coal/iron, build crafting table/furnace, craft pickaxes/swords).\n\nValid actions (choose EXACTLY ONE):\n["noop", "move_left", "move_right", "move_up", "move_down", "do", "sleep", "place_stone", "place_table", "place_furnace", "place_plant", "make_wood_pickaxe", "make_stone_pickaxe", "make_iron_pickaxe", "make_wood_sword", "make_stone_sword", "make_iron_sword"]\n\nCRITICAL RULES:\n1. You MUST check the <RETRIEVED_MEMORY> before choosing an action.\n2. Do NOT repeat an action that memory says recently failed or is blocked.\n3. Before any "make_*" or "place_*" action, verify prerequisites against your Inventory and <RETRIEVED_MEMORY>.\n4. Output ONLY a valid JSON object matching the required schema.'

PASSIVE_USER = '### 1. Current Observation (Ground-Truth HUD)\n- Episode: {episode_id} | Step: {step_id}\n- Position: {player_pos} | Facing: {facing}\n- Vital Stats: Health={health}/9, Food={food}/9, Drink={drink}/9, Energy={energy}/9\n- Inventory: {inventory_str}\n- Unlocked Achievements ({num_ach}/22): {achievements_str}\n- Previous Subgoal: {prev_subgoal}\n\n### 2. <RETRIEVED_MEMORY>\n{formatted_prompt_block}\n</RETRIEVED_MEMORY>\n\n### 3. Decision Task\nAnalyze the attached game screen together with the HUD and <RETRIEVED_MEMORY>.\nReturn a JSON object with EXACTLY these keys:\n{{\n  "memory_check": "Cite specific facts/lessons from <RETRIEVED_MEMORY> relevant to this step (or state \'None applicable\').",\n  "precondition_check": "Verify if your planned action\'s path/materials/tools are satisfied.",\n  "current_subgoal": "Concise active subgoal (e.g., \'Collect 2 wood to place crafting table\').",\n  "reasoning": "Brief 1-2 sentence rationale combining visual observation and memory.",\n  "action_name": "exact_action_from_valid_list"\n}}'


def messages_for(obs, memory, subgoal, options, schema, *, warning=False, tools="",
                 task="", crafter=True):
    import json
    from ..core.schemas import CRAFTER_ACTIONS, InvocationMode

    actions = obs.legal_actions
    mode = options.mode
    compact = mode == InvocationMode.NONTHINKING_INJECT
    react = mode == InvocationMode.REACT_TOOL_CALL
    warning_text = ("\n[SYSTEM WARNING: Last 3 actions had NO EFFECT. You MUST change direction or action.]"
                    if warning else "")
    if crafter and not compact and not react:
        system = PASSIVE_SYSTEM
        inventory = {key: value for key, value in obs.inventory.items() if value}
        achievements = [key for key, value in obs.achievements.items() if value]
        stats = {key: obs.stats.get(key, "?") for key in ("health", "food", "drink", "energy")}
        user = PASSIVE_USER.format(
            episode_id=obs.episode_id, step_id=obs.step_id, player_pos=obs.player_pos,
            facing=obs.facing, inventory_str=inventory, num_ach=len(achievements),
            achievements_str=achievements, prev_subgoal=subgoal + warning_text, **stats,
            formatted_prompt_block=memory,
        )
    else:
        role = "an autonomous survival agent playing Crafter" if crafter else "an agent acting in the given environment"
        legal = json.dumps(actions) if actions is not None else "Use a single command valid for the current environment."
        system = f"You are {role}.\nValid actions: {legal}"
        if react:
            system += ("\nUse only read-only Slot tools when the current observation is insufficient. "
                       "Call one tool at a time and avoid repeating queries. "
                       "Select an environment action when ready.\n" + tools)
        elif compact:
            system += ("\nThinking mode is disabled. Output a single line of JSON. "
                       "Check [WARN], [OUTCOMES], [RULES] and [PHASE_LOC]. "
                       "[OBS] is observed, [INF] is phase prediction, [UNCERTAIN] is insufficient evidence. "
                       "Avoid repeating blocked or ineffective actions under unchanged conditions.")
        else:
            system += "\nCheck retrieved evidence against the current observation before acting."
        system += "\nReturn only the declared response format.\n" + json.dumps(schema, separators=(",", ":"))
        tag = "MEMORY_INDEX_HEADER" if react else "RETRIEVED_MEMORY"
        user = (f"{task}\n{obs.hud_summary}\n{obs.public_text}\nPrevious subgoal: {subgoal}{warning_text}"
                f"\n<{tag}>\n{memory}\n</{tag}>\nDecide the next action now.")
    content = user
    if obs.image_b64:
        content = [{"type": "text", "text": user}, {"type": "image_url", "image_url": {
            "url": "data:image/png;base64," + obs.image_b64}}]
    return [{"role": "system", "content": system}, {"role": "user", "content": content}]
