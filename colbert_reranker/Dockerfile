FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Resolve torch and its friends from the CPU wheel index. pylate pulls in the
# CUDA build otherwise -- several GB of nvidia wheels this service never uses,
# since it reranks a few dozen candidates per request on CPU.
ENV PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY . .
ENV HF_HOME=/root/.cache/huggingface
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8200"]
