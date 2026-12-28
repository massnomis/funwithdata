# Bus map prototype. Build and run with Redis as the cache:
#   docker build -t bus-map .
#   docker network create bus-net
#   docker run -d --name bus-redis --network bus-net redis:7-alpine
#   docker run --rm --name bus-map --network bus-net -e REDIS_URL=redis://bus-redis:6379/0 -p 8080:8080 bus-map
# Without REDIS_URL the app uses memory caches instead.
# Street geometry: mount the buses app's GTFS shapes store and point
# GTFS_SHAPES_DIR at it, e.g. -v ~/funwithdata/apps/buses/data/gtfs:/gtfs:ro
# -e GTFS_SHAPES_DIR=/gtfs. Without it geometry is labelled missing.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOST=0.0.0.0 PORT=8080

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY server.py cache.py street_shapes.py ./
COPY public ./public

RUN useradd --system --uid 10001 --no-create-home app
USER app

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=4).status == 200 else 1)"

CMD ["python", "server.py"]
