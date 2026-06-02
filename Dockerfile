FROM python:3.12-slim

WORKDIR /app

# System deps
RUN apt-get update && apt-get install -y \
    git curl bash \
    && rm -rf /var/lib/apt/lists/*

# Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# App
COPY *.py .

# Volumes
VOLUME ["/data", "/workspace"]

ENV PYTHONUNBUFFERED=1
ENV DB_PATH=/data/sprinkler_mas.db
ENV CONFIG_PATH=/data/config.json
ENV WORKSPACE=/workspace

CMD ["python", "bot.py"]
