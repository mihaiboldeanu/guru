FROM python:3.11-slim

# Install uv
RUN pip install --no-cache-dir uv

WORKDIR /app

# Copy project config first (better layer caching)
COPY pyproject.toml uv.lock* ./

# Install dependencies (creates .venv)
RUN uv sync --frozen --no-cache

# Copy source
COPY src/ src/
COPY static/ static/
COPY run.py ./

# Create data directory for brain storage
RUN mkdir -p /data/brain

ENV PORT=8000
ENV MODEL_NAME=guru-v1
ENV BRAIN_DB_PATH=/data/brain

EXPOSE 8000

CMD ["uv", "run", "python", "run.py"]
