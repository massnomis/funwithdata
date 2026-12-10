FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PLANES_HOST=0.0.0.0 \
    PLANES_PORT=8750 \
    WORLD_AIRCRAFT_FILE=/app/data/world_aircraft.json

WORKDIR /app
# Standard library only: nothing to install.
COPY . .

# The landing log, the registry and the OpenSky snapshot live in /app/data.
# Mount a volume there to keep them across restarts.
EXPOSE 8750
CMD ["python", "server.py"]
