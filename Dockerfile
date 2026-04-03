# Use the official Python 3.10 slim image
FROM python:3.10-slim

# Set the working directory
WORKDIR /home/user/app

# 1. Install 'uv' (We are still 'root' here, so this is allowed)
RUN pip install --no-cache-dir uv

# 2. Copy config files
COPY pyproject.toml uv.lock ./

# 3. Install dependencies system-wide (Root has permission to do this)
RUN uv pip install --system -r pyproject.toml
RUN pip install --no-cache-dir openai

# 4. NOW create the restricted non-root user required by Hugging Face Spaces
RUN useradd -m -u 1000 user

# 5. Give the new user ownership of our working directory
RUN chown -R user:user /home/user/app

# 6. Switch to the restricted user for security
USER user
ENV PATH="/home/user/.local/bin:$PATH"

# 7. Copy the rest of your application code
COPY --chown=user . .

# 8. Expose the port Hugging Face expects
EXPOSE 7860

# 9. Start the FastAPI server
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "7860"]