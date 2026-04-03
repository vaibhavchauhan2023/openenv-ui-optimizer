# Adaptive UI Layout Optimizer

## Environment Description
This is an OpenEnv reinforcement learning environment that simulates a 2D web page layout. It acts as a sandbox for AI agents to practice spatial reasoning, grouping, and hierarchy optimization without the overhead of rendering a full browser. 

The environment features three deterministic tasks:
* **Easy (The CTA Fix):** The agent must move a misplaced checkout button to a target "success zone" using Euclidean distance grading.
* **Medium (Z-Pattern):** The agent must organize four distinct elements into a standard visual "Z" reading pattern across four quadrants.
* **Hard (Semantic Sorting):** The agent must rearrange a vertical dashboard of 10 elements so that items with higher `semantic_importance` are placed closer to the top of the page, with zero inversions.

## Observation Space (State)
The environment returns a lightweight JSON array of `UIElement` objects. Each object contains:
* `id` (string): Unique identifier.
* `element_type` (string): 'button', 'text', 'image', or 'navbar'.
* `x`, `y` (int): Pixel coordinates on the 1000x1000 canvas.
* `width`, `height` (int): Pixel dimensions.
* `semantic_importance` (float): Value from 0.0 to 1.0 dictating user importance.

## Action Space
The agent interacts with the environment via text-based commands parsed by a regex engine:
* `MOVE(id, x, y)`: Updates the coordinates of a specific element.
* `SWAP(id1, id2)`: Swaps the coordinates of two distinct elements.
* `RESIZE(id, width, height)`: Changes the dimensions of an element.

## Setup & Validation
This environment is built to OpenEnv specifications and wrapped in a FastAPI server for multi-mode deployment.

**Local Testing:**
```bash
docker build -t ui-optimizer .
docker run -p 7860:7860 ui-optimizer