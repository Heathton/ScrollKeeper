FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Tracks are resampled for speech-to-text with soxr: fail the build, not a session, without it.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg git libopus0 \
    && rm -rf /var/lib/apt/lists/* \
    && ffmpeg -hide_banner -buildconf | grep -q -- --enable-libsoxr

WORKDIR /app

# Exactly the locked versions, so a rebuild can't pick up new ones (#39). README.md says how to
# refresh the lock.
COPY requirements.lock ./
RUN pip install --no-cache-dir --require-hashes --only-binary :all: -r requirements.lock

COPY pyproject.toml README.md ./
COPY src ./src
# Adds the bot and discord-ext-voice-recv (from its pinned commit). --no-index keeps PyPI out of
# it: if pyproject.toml needs something the lock doesn't have, the build fails.
RUN pip install --no-cache-dir --no-index --no-build-isolation .

EXPOSE 8080

CMD ["scrollkeeper"]
