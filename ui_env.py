"""
Adaptive UI Layout Optimizer — Core RL Environment
====================================================

A pure-Python state-machine that simulates a 2D web-page layout on a
1000×1000 virtual canvas.  An RL agent observes a set of ``UIElement``
objects and may **MOVE**, **SWAP**, or **RESIZE** them via text commands.

Design constraints
------------------
* ≤ 8 GB RAM  — all state is lightweight dataclasses / Pydantic models.
* Fast iteration — no I/O, no rendering; pure numeric mutations.

Phase 2 adds three deterministic task / grader pairs:

* **Easy  — CTA Fix**:  Move ``checkout_btn`` close to (800, 800).
* **Medium — Z-Pattern**: Place four named elements into their correct
  quadrants of the canvas.
* **Hard — Semantic Sorting**: Arrange elements top-to-bottom so that
  ``semantic_importance`` is non-increasing (no inversions).
"""

from __future__ import annotations

import math
import random
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from pydantic import Field

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import Action, Observation, State


# ── Element Types ────────────────────────────────────────────────────────────

VALID_ELEMENT_TYPES: List[str] = ["button", "text", "image", "navbar"]

CANVAS_WIDTH: int = 1000
CANVAS_HEIGHT: int = 1000


# ── Data Models ──────────────────────────────────────────────────────────────


@dataclass
class UIElement:
    """A single UI element on the virtual 2D canvas.

    Attributes:
        id:                   Unique identifier (UUID-style string).
        element_type:         One of ``button``, ``text``, ``image``, ``navbar``.
        x:                    Horizontal position (0–1000).
        y:                    Vertical position (0–1000).
        width:                Element width in pixels.
        height:               Element height in pixels.
        semantic_importance:  How important this element is to a user (0.0–1.0).
    """

    id: str
    element_type: str
    x: int
    y: int
    width: int
    height: int
    semantic_importance: float

    # ── helpers ──────────────────────────────────────────────────────────

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a plain dictionary (useful for Observation payloads)."""
        return {
            "id": self.id,
            "element_type": self.element_type,
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "semantic_importance": self.semantic_importance,
        }

    @staticmethod
    def random(rng: random.Random | None = None) -> "UIElement":
        """Generate a single randomised ``UIElement``.

        Args:
            rng: Optional seeded ``random.Random`` instance for reproducibility.
        """
        r = rng or random.Random()
        etype = r.choice(VALID_ELEMENT_TYPES)
        width = r.randint(50, 300)
        height = r.randint(30, 200)
        return UIElement(
            id=uuid.uuid4().hex[:12],
            element_type=etype,
            x=r.randint(0, CANVAS_WIDTH - width),
            y=r.randint(0, CANVAS_HEIGHT - height),
            width=width,
            height=height,
            semantic_importance=round(r.random(), 2),
        )


# ── Pydantic Types for OpenEnv Protocol ──────────────────────────────────────


class UIAction(Action):
    """An action expressed as a free-form text command.

    Supported commands
    ------------------
    * ``MOVE(id, x, y)``          — relocate an element.
    * ``SWAP(id1, id2)``          — swap the positions of two elements.
    * ``RESIZE(id, width, height)`` — change element dimensions.
    """

    command: str = Field(
        ..., description="Text command, e.g. 'MOVE(abc123, 100, 200)'"
    )


class UIObservation(Observation):
    """Observation returned after every ``step`` or ``reset``.

    Fields ``done`` and ``reward`` are inherited from
    :class:`openenv.core.env_server.types.Observation`.
    """

    elements: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Current UI elements as serialised dictionaries.",
    )


class UIState(State):
    """Internal state snapshot of the environment."""

    elements: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Current UI elements as serialised dictionaries.",
    )
    task_difficulty: str = Field(
        default="easy",
        description="Difficulty tier used when the episode was initialised.",
    )


# ── Action Parser ────────────────────────────────────────────────────────────

# Pre-compiled regex patterns for fast parsing.
_RE_MOVE = re.compile(
    r"^MOVE\(\s*(\S+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\)$", re.IGNORECASE
)
_RE_SWAP = re.compile(
    r"^SWAP\(\s*(\S+)\s*,\s*(\S+)\s*\)$", re.IGNORECASE
)
_RE_RESIZE = re.compile(
    r"^RESIZE\(\s*(\S+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)$", re.IGNORECASE
)


@dataclass
class ParsedAction:
    """Internal representation of a successfully parsed text command."""

    kind: str                        # "move" | "swap" | "resize"
    target_id: str = ""
    second_id: str = ""              # only used by SWAP
    x: int = 0
    y: int = 0
    width: int = 0
    height: int = 0


def parse_action(raw: str) -> ParsedAction:
    """Translate a raw text command into a :class:`ParsedAction`.

    Raises:
        ValueError: If the command string does not match any known pattern.
    """
    raw = raw.strip()

    m = _RE_MOVE.match(raw)
    if m:
        return ParsedAction(kind="move", target_id=m.group(1),
                            x=int(m.group(2)), y=int(m.group(3)))

    m = _RE_SWAP.match(raw)
    if m:
        return ParsedAction(kind="swap", target_id=m.group(1),
                            second_id=m.group(2))

    m = _RE_RESIZE.match(raw)
    if m:
        return ParsedAction(kind="resize", target_id=m.group(1),
                            width=int(m.group(2)), height=int(m.group(3)))

    raise ValueError(
        f"Unrecognised action: {raw!r}.  "
        "Expected MOVE(id,x,y) | SWAP(id1,id2) | RESIZE(id,w,h)."
    )


# ── Grading Constants ────────────────────────────────────────────────────────

# Easy — CTA Fix
_CTA_TARGET_X: int = 800
_CTA_TARGET_Y: int = 800
_CTA_SNAP_DISTANCE: float = 50.0
_MAX_CANVAS_DISTANCE: float = math.hypot(CANVAS_WIDTH, CANVAS_HEIGHT)  # ≈ 1414.2

# Medium — Z-Pattern element definitions
_ZPATTERN_ELEMENTS: List[Dict[str, Any]] = [
    {"id": "logo",          "element_type": "image",  "width": 120, "height": 60},
    {"id": "hero_text",     "element_type": "text",   "width": 300, "height": 80},
    {"id": "product_image", "element_type": "image",  "width": 250, "height": 250},
    {"id": "buy_button",    "element_type": "button", "width": 160, "height": 50},
]

# Medium — target quadrants  (x_pred, y_pred)  →  callable checks
_ZPATTERN_TARGETS: Dict[str, tuple] = {
    "logo":          (lambda x, y: x < 500 and y < 500),
    "hero_text":     (lambda x, y: x >= 500 and y < 500),
    "product_image": (lambda x, y: x < 500 and y >= 500),
    "buy_button":    (lambda x, y: x >= 500 and y >= 500),
}


# ── The Environment ──────────────────────────────────────────────────────────


class UILayoutEnv(Environment[UIAction, UIObservation, UIState]):
    """Adaptive UI Layout Optimizer — RL environment.

    The agent sees a collection of :class:`UIElement` objects and manipulates
    their positions / sizes via text commands.

    Three deterministic graders score the layout after every step:

    * **easy**   — *CTA Fix*: Euclidean distance of ``checkout_btn`` to
      (800, 800).  Solved when distance < 50 px.
    * **medium** — *Z-Pattern*: 0.25 points per element in the correct
      quadrant.  Solved at 1.0.
    * **hard**   — *Semantic Sorting*: penalise inversions in the
      ``semantic_importance`` ordering (by ascending *y*).
      Solved when there are zero inversions.

    Parameters
    ----------
    transform : optional
        An OpenEnv ``Transform`` to post-process observations.
    rubric : optional
        An OpenEnv ``Rubric`` for reward computation.
    """

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._elements: List[UIElement] = []
        self._step_count: int = 0
        self._task_difficulty: str = "easy"
        self._episode_id: Optional[str] = None

    # ── helpers ──────────────────────────────────────────────────────────

    def _lookup(self, element_id: str) -> UIElement:
        """Return the element with the given *id*, or raise ``ValueError``."""
        for el in self._elements:
            if el.id == element_id:
                return el
        raise ValueError(
            f"No element with id={element_id!r}.  "
            f"Known ids: {[e.id for e in self._elements]}"
        )

    def _clamp_position(self, el: UIElement) -> None:
        """Ensure the element stays within the canvas boundaries."""
        el.x = max(0, min(el.x, CANVAS_WIDTH - el.width))
        el.y = max(0, min(el.y, CANVAS_HEIGHT - el.height))

    def _build_observation(self, reward: float = 0.0,
                           done: bool = False) -> UIObservation:
        """Snapshot the current state into a :class:`UIObservation`."""
        obs = UIObservation(
            elements=[e.to_dict() for e in self._elements],
            reward=reward,
            done=done,
        )
        return self._apply_transform(obs)

    # ── grading ──────────────────────────────────────────────────────────

    def calculate_reward(self) -> tuple[float, bool]:
        """Score the current layout based on ``self._task_difficulty``.

        Returns:
            A ``(reward, done)`` tuple.  *reward* is clamped to [0.0, 1.0].
        """
        if self._task_difficulty == "easy":
            return self._grade_easy()
        elif self._task_difficulty == "medium":
            return self._grade_medium()
        elif self._task_difficulty == "hard":
            return self._grade_hard()
        # Fallback for unknown difficulties.
        return 0.0, False

    # ·· Easy — CTA Fix ··················································

    def _grade_easy(self) -> tuple[float, bool]:
        """Move *checkout_btn* as close as possible to (800, 800)."""
        try:
            btn = self._lookup("checkout_btn")
        except ValueError:
            return 0.0, False

        distance = math.hypot(btn.x - _CTA_TARGET_X, btn.y - _CTA_TARGET_Y)

        if distance < _CTA_SNAP_DISTANCE:
            return 1.0, True

        reward = 1.0 - (distance / _MAX_CANVAS_DISTANCE)
        return max(0.0, min(reward, 1.0)), False

    # ·· Medium — Z-Pattern ··············································

    def _grade_medium(self) -> tuple[float, bool]:
        """0.25 points for each of four elements in its target quadrant."""
        score = 0.0
        for eid, predicate in _ZPATTERN_TARGETS.items():
            try:
                el = self._lookup(eid)
            except ValueError:
                continue
            if predicate(el.x, el.y):
                score += 0.25

        score = max(0.0, min(score, 1.0))
        done = score == 1.0
        return score, done

    # ·· Hard — Semantic Sorting ·········································

    def _grade_hard(self) -> tuple[float, bool]:
        """Penalise inversions in semantic_importance when sorted by *y*."""
        n = len(self._elements)
        if n <= 1:
            return 1.0, True

        # Sort elements by ascending y coordinate.
        sorted_els = sorted(self._elements, key=lambda e: e.y)

        # Count inversions: for every pair (i < j) in the y-sorted list,
        # it is an inversion if the element higher on the page (lower y)
        # has *lower* semantic_importance than one below it.
        inversions = 0
        for i in range(n):
            for j in range(i + 1, n):
                if sorted_els[j].semantic_importance > sorted_els[i].semantic_importance:
                    inversions += 1

        max_inversions = n * (n - 1) / 2
        reward = 1.0 - (inversions / max_inversions)
        reward = max(0.0, min(reward, 1.0))
        done = reward == 1.0
        return reward, done

    # ── OpenEnv interface — sync implementations ─────────────────────────

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        task_difficulty: str = "easy",
        **kwargs: Any,
    ) -> UIObservation:
        """Reset the environment with task-specific element layouts.

        Args:
            seed:            Random seed for reproducibility.
            episode_id:      Optional episode identifier.
            task_difficulty:  One of ``"easy"``, ``"medium"``, or ``"hard"``.

        Returns:
            The initial :class:`UIObservation`.
        """
        self._reset_rubric()

        self._task_difficulty = task_difficulty
        self._episode_id = episode_id or uuid.uuid4().hex
        self._step_count = 0

        rng = random.Random(seed)

        if task_difficulty == "easy":
            self._elements = self._generate_easy(rng)
        elif task_difficulty == "medium":
            self._elements = self._generate_medium(rng)
        elif task_difficulty == "hard":
            self._elements = self._generate_hard(rng)
        else:
            # Fallback: 5 fully random elements.
            self._elements = [UIElement.random(rng) for _ in range(5)]

        return self._build_observation()

    # ── task-specific generators ─────────────────────────────────────────

    @staticmethod
    def _generate_easy(rng: random.Random) -> List[UIElement]:
        """Easy — CTA Fix: single ``checkout_btn`` spawned top-left."""
        width = rng.randint(100, 180)
        height = rng.randint(40, 70)
        return [
            UIElement(
                id="checkout_btn",
                element_type="button",
                x=rng.randint(0, 200 - width),
                y=rng.randint(0, 200 - height),
                width=width,
                height=height,
                semantic_importance=1.0,
            )
        ]

    @staticmethod
    def _generate_medium(rng: random.Random) -> List[UIElement]:
        """Medium — Z-Pattern: four named elements at random positions."""
        elements: List[UIElement] = []
        for defn in _ZPATTERN_ELEMENTS:
            elements.append(
                UIElement(
                    id=defn["id"],
                    element_type=defn["element_type"],
                    x=rng.randint(0, CANVAS_WIDTH - defn["width"]),
                    y=rng.randint(0, CANVAS_HEIGHT - defn["height"]),
                    width=defn["width"],
                    height=defn["height"],
                    semantic_importance=round(rng.random(), 2),
                )
            )
        return elements

    @staticmethod
    def _generate_hard(rng: random.Random) -> List[UIElement]:
        """Hard — Semantic Sorting: 10 elements with explicit importance."""
        elements: List[UIElement] = []
        for _ in range(10):
            el = UIElement.random(rng)
            # Override importance and y with controlled random values.
            el.semantic_importance = round(rng.uniform(0.1, 1.0), 2)
            el.y = rng.randint(0, CANVAS_HEIGHT - el.height)
            elements.append(el)
        return elements

    def step(
        self,
        action: UIAction,
        timeout_s: Optional[float] = None,
        **kwargs: Any,
    ) -> UIObservation:
        """Parse the text command and mutate element state.

        Args:
            action:    A :class:`UIAction` containing the text command.
            timeout_s: Unused (kept for interface compatibility).

        Returns:
            A :class:`UIObservation` with the updated layout, reward, and
            done flag.
        """
        self._step_count += 1

        try:
            parsed = parse_action(action.command)
        except ValueError:
            # Invalid command — return current state unchanged, zero reward.
            return self._build_observation(reward=0.0, done=False)

        # ── Apply the mutation ───────────────────────────────────────────
        if parsed.kind == "move":
            el = self._lookup(parsed.target_id)
            el.x = parsed.x
            el.y = parsed.y
            self._clamp_position(el)

        elif parsed.kind == "swap":
            el_a = self._lookup(parsed.target_id)
            el_b = self._lookup(parsed.second_id)
            el_a.x, el_b.x = el_b.x, el_a.x
            el_a.y, el_b.y = el_b.y, el_a.y

        elif parsed.kind == "resize":
            el = self._lookup(parsed.target_id)
            el.width = max(1, parsed.width)
            el.height = max(1, parsed.height)
            self._clamp_position(el)

        # Compute reward from the task-specific grader.
        reward, done = self.calculate_reward()

        return self._build_observation(reward=reward, done=done)

    @property
    def state(self) -> UIState:
        """Return the full internal state (useful for checkpointing / debug)."""
        return UIState(
            episode_id=self._episode_id,
            step_count=self._step_count,
            elements=[e.to_dict() for e in self._elements],
            task_difficulty=self._task_difficulty,
        )

    # ── Async wrappers (OpenEnv expects these) ───────────────────────────

    async def reset_async(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        task_difficulty: str = "easy",
        **kwargs: Any,
    ) -> UIObservation:
        """Async wrapper around :meth:`reset`."""
        return self.reset(
            seed=seed,
            episode_id=episode_id,
            task_difficulty=task_difficulty,
            **kwargs,
        )

    async def step_async(
        self,
        action: UIAction,
        timeout_s: Optional[float] = None,
        **kwargs: Any,
    ) -> UIObservation:
        """Async wrapper around :meth:`step`."""
        return self.step(action, timeout_s=timeout_s, **kwargs)

    # ── Metadata ─────────────────────────────────────────────────────────

    def get_metadata(self):  # type: ignore[override]
        from openenv.core.env_server.types import EnvironmentMetadata

        return EnvironmentMetadata(
            name="UILayoutEnv",
            description=(
                "Adaptive UI Layout Optimizer — a 2D layout simulation where "
                "an RL agent repositions, swaps, and resizes UI elements on a "
                "1000×1000 canvas."
            ),
            version="0.1.0",
        )
