FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
# Runtime data lives outside the code, in a volume the app user owns.
ENV SUPERMARKETS_CACHE_DIR=/data/cache
COPY requirements.txt .
RUN pip install -r requirements.txt \
    && useradd --create-home --uid 10001 app

# Runs as an unprivileged user; cache and static files are written to folders it owns.
COPY --chown=app:app . .
RUN mkdir -p /data/cache /app/static && chown -R app:app /data/cache /app/static
VOLUME ["/data/cache"]
USER app

# The API token comes from the OSM_API_TOKEN environment variable, never from the image.
EXPOSE 8501
# enableCORS=true means only this app's own pages may open a session (false allows any site).
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--server.enableCORS=true", "--server.enableXsrfProtection=true"]
