"""Phase 2 smoke-tests for UILayoutEnv graders."""

from ui_env import UILayoutEnv, UIAction

PASS = "\u2705"
FAIL = "\u274c"


def assert_close(actual: float, expected: float, tol: float = 0.01,
                 label: str = "") -> None:
    ok = abs(actual - expected) < tol
    tag = PASS if ok else FAIL
    print(f"  {tag} {label}: {actual:.4f} (expected ~{expected:.4f})")
    assert ok, f"{label}: {actual} != {expected}"


# ─────────────────────────── Easy — CTA Fix ──────────────────────────────────
print("\n=== EASY — CTA Fix ===")
env = UILayoutEnv()
obs = env.reset(seed=42, task_difficulty="easy")
print(f"  Elements: {len(obs.elements)}")
btn = obs.elements[0]
print(f"  checkout_btn @ ({btn['x']},{btn['y']})  size={btn['width']}x{btn['height']}")
assert btn["id"] == "checkout_btn", "Expected checkout_btn"
assert btn["x"] < 200 and btn["y"] < 200, "CTA should start top-left"

# Initial reward (far from target)
r0, d0 = obs.reward, obs.done
print(f"  Initial reward={r0}, done={d0}")
assert not d0, "Should not be done initially"
assert r0 < 0.5, "Should have low reward when far from target"

# Move close to target
obs2 = env.step(UIAction(command="MOVE(checkout_btn, 800, 800)"))
print(f"  After MOVE(800,800): reward={obs2.reward}, done={obs2.done}")
assert obs2.done is True, "Should be done when at target"
assert obs2.reward == 1.0, "Should get perfect score at target"

# Move to nearby (within 50px snap)
env.reset(seed=42, task_difficulty="easy")
obs3 = env.step(UIAction(command="MOVE(checkout_btn, 810, 790)"))
print(f"  After MOVE(810,790): reward={obs3.reward}, done={obs3.done}")
assert obs3.done is True, "Within snap distance should be done"

# Move to far corner
env.reset(seed=42, task_difficulty="easy")
obs4 = env.step(UIAction(command="MOVE(checkout_btn, 0, 0)"))
print(f"  After MOVE(0,0): reward={obs4.reward:.4f}, done={obs4.done}")
assert not obs4.done

print(f"  {PASS} Easy grader OK")


# ─────────────────────────── Medium — Z-Pattern ─────────────────────────────
print("\n=== MEDIUM — Z-Pattern ===")
env = UILayoutEnv()
obs = env.reset(seed=42, task_difficulty="medium")
print(f"  Elements: {[e['id'] for e in obs.elements]}")
assert len(obs.elements) == 4
ids = {e["id"] for e in obs.elements}
assert ids == {"logo", "hero_text", "product_image", "buy_button"}

# Move all four to correct quadrants
env.step(UIAction(command="MOVE(logo, 100, 100)"))            # TL
env.step(UIAction(command="MOVE(hero_text, 600, 100)"))       # TR
env.step(UIAction(command="MOVE(product_image, 100, 600)"))   # BL
obs5 = env.step(UIAction(command="MOVE(buy_button, 600, 600)"))  # BR

print(f"  All correct: reward={obs5.reward}, done={obs5.done}")
assert obs5.reward == 1.0, "Should be 1.0 with all four correct"
assert obs5.done is True

# Test partial score (only 2 correct)
env.reset(seed=42, task_difficulty="medium")
env.step(UIAction(command="MOVE(logo, 100, 100)"))            # TL ✓
obs6 = env.step(UIAction(command="MOVE(hero_text, 100, 100)"))  # TL ✗ (should be TR)
print(f"  2 in wrong quadrant: reward={obs6.reward}")
# logo is correct (0.25), hero_text wrong (0), others depend on initial positions
assert 0.0 <= obs6.reward <= 1.0

print(f"  {PASS} Medium grader OK")


# ─────────────────────────── Hard — Semantic Sorting ────────────────────────
print("\n=== HARD — Semantic Sorting ===")
env = UILayoutEnv()
obs = env.reset(seed=42, task_difficulty="hard")
print(f"  Elements: {len(obs.elements)}")
assert len(obs.elements) == 10

# Show initial layout
elements = obs.elements
for e in sorted(elements, key=lambda e: e["y"]):
    print(f"    y={e['y']:4d}  importance={e['semantic_importance']:.2f}  id={e['id']}")

initial_reward = obs.reward
print(f"  Initial reward: {initial_reward}")

# Sort by semantic_importance descending, assign y values accordingly
sorted_by_imp = sorted(elements, key=lambda e: e["semantic_importance"], reverse=True)
for i, el in enumerate(sorted_by_imp):
    target_y = i * 90  # spread them out vertically, highest importance at top
    env.step(UIAction(command=f"MOVE({el['id']}, {el['x']}, {target_y})"))

reward_final, done_final = env.calculate_reward()
print(f"  After sorting: reward={reward_final:.4f}, done={done_final}")
assert reward_final == 1.0, f"Expected 1.0 but got {reward_final}"
assert done_final is True

print(f"  {PASS} Hard grader OK")


# ─────────────────────────── Async ──────────────────────────────────────────
print("\n=== ASYNC ===")
import asyncio

async def test_async():
    env = UILayoutEnv()
    obs = await env.reset_async(seed=7, task_difficulty="easy")
    assert obs.elements[0]["id"] == "checkout_btn"
    obs2 = await env.step_async(UIAction(command="MOVE(checkout_btn, 800, 800)"))
    assert obs2.done is True
    print(f"  {PASS} Async easy grader OK")

asyncio.run(test_async())


# ─────────────────────────── Done ───────────────────────────────────────────
print(f"\n{'='*50}")
print(f"  {PASS}  ALL PHASE 2 TESTS PASSED")
print(f"{'='*50}")
