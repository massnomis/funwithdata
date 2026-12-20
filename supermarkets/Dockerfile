FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt \
    && useradd --create-home --uid 10001 app

# Runs as an unprivileged user; the app writes its cache under /app/cache.
COPY --chown=app:app . .
USER app

# The API token comes from the OSM_API_TOKEN environment variable, never from the image.
EXPOSE 8501
# enableCORS defaults to on when the process binds 0.0.0.0, which would answer any site.
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--server.enableCORS=false", "--server.enableXsrfProtection=true"]
