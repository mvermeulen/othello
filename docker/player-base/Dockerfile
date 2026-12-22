# Shared runtime for every LLM-written player (DESIGN.md D3, D4, D11).
# Players are a single standard-library player.py, bind-mounted read-only at
# /player/player.py by the game master. Nothing else is installed.
# Python 3.14, the same minor version as the generation checker (the host's Python),
# so a player's self-test speed matches its tournament speed (DESIGN.md D22).
FROM python:3.14-slim@sha256:f184ac0582d6fbb935f7398493e0e2dc0a378afb0ee0ce9fe9cf42529e419f76

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /player
USER 65534:65534
EXPOSE 8000
CMD ["python", "player.py"]
