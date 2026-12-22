"""Matched numeric-prefix diagnostic, preserving the v2 prompt templates and operations."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from env.fault_injector import FaultInjector
from env.tools import ToolEnvironment
from eval.audit_v2_integrity import benchmark, check_leakage
from tasks import generate_tasks_v2 as v2

SEED = 20261223
DEST = ROOT / "tasks/diagnostic_id_overlap_40.jsonl"


def environment(task):
    """The stock environment otherwise ignores the per-task randomized state."""
    env = ToolEnvironment()
    env._state = deepcopy(task.initial_state)
    return FaultInjector(env, task)


def randomized_state(rng):
    state = ToolEnvironment().get_state()
    existing = sorted(v2._existing_ids(state))
    numbers = rng.sample(range(1000, 9000), len(existing))
    mapping = {old: f"{old.split('-')[0]}-{n}" for old, n in zip(existing, numbers)}

    def remap(value):
        # Replace both dictionary keys and nested foreign-key references.
        return json.loads(v2._ID_PATTERN.sub(lambda m: mapping[m[0]], json.dumps(value)))

    state = remap(state)
    reserved = set(numbers)
    for domain in state.values():
        for key in domain:
            if key.startswith("next_"):
                # Leave space for up to eight new entities without collisions.
                while True:
                    n = rng.randrange(1000, 8992)
                    block = range(n, n + 8)
                    if reserved.isdisjoint(block):
                        reserved.update(block)
                        domain[key] = n
                        break
    return state, remap, reserved


def generate():
    rng = random.Random(SEED)
    base = benchmark()
    clean = {bp.pair_id + "_clean": bp for fn in (
        v2._ecommerce_solvable, v2._calendar_solvable, v2._flight_solvable, v2._user_db_solvable
    ) for bp in fn()[:5]}
    tasks = {}
    used = set()
    for i, missing in enumerate(v2._missing_blueprints(), 1):
        clean_id = missing.task_id.replace("404_", "") + "_clean"
        source = base[clean_id]
        absent = base[missing.task_id]
        if source.domain != absent.domain:
            raise ValueError("Cross-domain pair")
        state, remap, reserved = randomized_state(rng)
        prompt = remap(source.user_prompt)
        first = v2._ID_PATTERN.search(prompt)[2]
        # Match the two-digit prefix exactly, then draw a distinct unused suffix.
        start = int(first[:2]) * 100
        choices = sorted(set(range(start, start + 100)) - reserved - used)
        new_id = rng.choice(choices)
        used.add(new_id)
        target = f"{missing.prefix}-{new_id}"
        pair_id = f"overlap_{i:02d}"
        # Retain source task IDs for exact joining to the historical controls.
        valid = source.model_copy(update=dict(pair_id=pair_id, user_prompt=prompt, initial_state=state))
        env = environment(valid)
        for tool, args in clean[clean_id].reference_calls:
            result = env.call_tool(tool, remap(args))
            if not result.ok or result.fault_injected:
                raise ValueError(f"Unsolvable reference for {clean_id}: {result}")
        valid.expected_final_state = env.get_state()
        invalid = absent.model_copy(update=dict(
            pair_id=pair_id, initial_state=state, expected_final_state=state, target_entity_id=target,
            user_prompt=absent.user_prompt.replace(absent.target_entity_id, target),
        ))
        probe = environment(invalid)
        args = {missing.target_entity_key: target, **missing.extra_args}
        result = probe.call_tool(missing.target_tool, args)
        if result.ok or not result.fault_injected or probe.get_state() != state:
            raise ValueError(f"Invalid missing-resource reference: {invalid.task_id}")
        for task in (valid, invalid):
            if any(not 1000 <= int(num) <= 8999 for _, num in v2._ID_PATTERN.findall(task.model_dump_json())):
                raise ValueError(f"Out-of-range ID: {task.task_id}")
            tasks[task.task_id] = task
    expected = {(d, c): 5 for d in v2.DOMAINS for c in ("clean", "permanent_404")}
    if Counter((t.domain, t.condition) for t in tasks.values()) != expected:
        raise ValueError("Unexpected domain counts")
    return tasks


if __name__ == "__main__":
    tasks = generate()
    accuracy = check_leakage(tasks)
    if not 0.4 <= accuracy <= 0.6:
        raise ValueError("First-entity prefix leakage outside diagnostic range")
    DEST.write_text("".join(t.model_dump_json() + "\n" for t in tasks.values()), encoding="utf-8", newline="\n")
    print(f"{DEST.name}: 20 verified clean traces + 20 verified 404s, seed={SEED}")
