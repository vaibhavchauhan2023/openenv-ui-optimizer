import os
import uvicorn
from fastapi import FastAPI
from ui_env import UILayoutEnv

# Initialize our environment and the FastAPI server
env = UILayoutEnv()
app = FastAPI(title="UI Optimizer Env Server")

@app.post("/reset")
async def reset_endpoint():
    """The automated Phase 1 validator pings this to ensure the server is alive."""
    obs = await env.reset_async()
    return {"status": "success", "observation": obs.dict() if hasattr(obs, 'dict') else obs}

def main():
    # Hugging Face Spaces defaults to port 7860
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run("server.app:app", host="0.0.0.0", port=port)

if __name__ == "__main__":
    main()