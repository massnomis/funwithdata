FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HUB_HOST=0.0.0.0 \
    HUB_PORT=8790

# zoneinfo needs the timezone database, which the slim image does not ship.
RUN apt-get update \
    && apt-get install -y --no-install-recommends tzdata \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY serve.py index.html sites.json sites.private.example.json ./
# sites.private.json is intentionally not copied. Mount it, or set nothing and serve the public list.

EXPOSE 8790
CMD ["python", "serve.py"]
