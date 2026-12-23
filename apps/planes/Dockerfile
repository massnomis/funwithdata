FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PLANES_HOST=0.0.0.0 \
    PLANES_PORT=8750

# zoneinfo needs the timezone database, which the slim image does not ship.
RUN apt-get update \
    && apt-get install -y --no-install-recommends tzdata \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . .

EXPOSE 8750
CMD ["python", "server.py"]
