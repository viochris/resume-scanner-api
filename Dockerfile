# 1. Use a lightweight official Python base image
FROM python:3.9-slim

# 2. Set the working directory inside the container
WORKDIR /app

# 3. Copy requirements.txt first (to leverage Docker layer caching for faster builds)
COPY requirements.txt .

# 4. Install dependencies
# --no-cache-dir is used to keep the image size small
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# 5. Copy all application code (api.py, function.py, etc.) into the container
COPY . .

# 6. Adjust Permissions (CRITICAL FOR HUGGING FACE SPACES)
# Hugging Face runs containers with user ID 1000 (non-root).
# We must grant write access (777) to the /app directory so the app can:
# - Download NLTK models at startup
# - Download SentenceTransformer models at startup
# - Create temporary files if needed
RUN chmod -R 777 /app

# 7. Command to start the server
# - "api:app" refers to the 'api.py' file and the 'app' variable inside it.
# - "--port 7860" IS MANDATORY for Hugging Face Spaces.
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "7860"]