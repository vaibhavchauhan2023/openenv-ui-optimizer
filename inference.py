import asyncio
import os
import textwrap
import json
from typing import List, Optional

from openai import OpenAI

# Import your custom environment and action type
from ui_env import UILayoutEnv, UIAction

API_KEY = os.getenv("HF_TOKEN") or os.getenv("API_KEY", "dummy_key")
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
LOCAL_IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME")

# We will test the "easy" task first
TASK_NAME = os.getenv("MY_ENV_TASK", "easy")
BENCHMARK = os.getenv("MY_ENV_BENCHMARK", "ui_layout_optimizer")

MAX_STEPS = 10
TEMPERATURE = 0.2
MAX_TOKENS = 150
SUCCESS_SCORE_THRESHOLD = 0.9  # normalized score in [0, 1]

SYSTEM_PROMPT = textwrap.dedent(
    """
    You are an expert AI UI Designer interacting with a 2D layout environment (1000x1000 canvas).
    You will receive a JSON list of UI elements with their current x, y coordinates and dimensions.
    
    Your goal depends on the task:
    - easy: Move the 'checkout_btn' to x=800, y=800.
    - medium: Arrange elements into a Z-pattern.
    - hard: Sort elements vertically by semantic_importance.
    
    You can only take ONE of these actions per turn:
    - MOVE(id, x, y)
    - SWAP(id1, id2)
    - RESIZE(id, width, height)
    
    Reply with EXACTLY ONE action string. No quotes, no markdown, no explanation. Just the command.
    Example: MOVE(checkout_btn, 800, 800)
    """
).strip()


def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}", flush=True)


def build_user_prompt(step: int, state_elements: list, last_reward: float) -> str:
    elements_json = json.dumps(state_elements, indent=2)
    return textwrap.dedent(
        f"""
        Step: {step}
        Current Layout State:
        {elements_json}
        
        Last reward: {last_reward:.2f}
        
        What is your next layout command?
        """
    ).strip()


def get_model_message(client: OpenAI, step: int, state_elements: list, last_reward: float) -> str:
    user_prompt = build_user_prompt(step, state_elements, last_reward)
    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            stream=False,
        )
        text = (completion.choices[0].message.content or "").strip()
        return text if text else "MOVE(none, 0, 0)"
    except Exception as exc:
        print(f"[DEBUG] Model request failed: {exc}", flush=True)
        return "MOVE(none, 0, 0)"


async def main() -> None:
    # Initialize the OpenAI client (used to talk to HuggingFace models)
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    # Initialize our custom environment locally
    env = UILayoutEnv()

    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False

    log_start(task=TASK_NAME, env=BENCHMARK, model=MODEL_NAME)

    try:
        # Pass the task difficulty to the reset function
        result = await env.reset_async(task_difficulty=TASK_NAME)
        last_elements = result.elements
        last_reward = 0.0

        for step in range(1, MAX_STEPS + 1):
            if result.done:
                break

            # Ask the LLM what to do
            action_str = get_model_message(client, step, last_elements, last_reward)

            # Pass the action to the environment
            result = await env.step_async(UIAction(command=action_str))
            
            reward = result.reward or 0.0
            done = result.done
            error = None

            rewards.append(reward)
            steps_taken = step
            last_elements = result.elements
            last_reward = reward

            log_step(step=step, action=action_str, reward=reward, done=done, error=error)

            if done:
                break

        # Hackathon scoring logic: take the highest reward achieved during the episode
        score = max(rewards) if rewards else 0.0
        success = score >= SUCCESS_SCORE_THRESHOLD

    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)


if __name__ == "__main__":
    asyncio.run(main())