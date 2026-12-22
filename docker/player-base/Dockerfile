# Shared runtime for every LLM-written player (DESIGN.md D3, D4, D11).
# Players are a single standard-library player.py, bind-mounted read-only at
# /player/player.py by the game master. Nothing else is installed.
FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /player
USER 65534:65534
EXPOSE 8000
CMD ["python", "player.py"]
