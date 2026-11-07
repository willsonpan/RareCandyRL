# Showdown parity environment: Node 22, a Python venv with pytest, and the pinned Pokemon Showdown build.
# Build and run through scripts/parity_docker.sh (the repository is mounted read-only at /work at run time;
# nothing from it is copied into the image except setup.sh).
#
#   docker build -t rarecandy-parity:pinned tests/showdown_differential
#   docker build --build-arg SHOWDOWN_COMMIT=<sha> -t rarecandy-parity:<sha> tests/showdown_differential
FROM node:22-bookworm-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-venv curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# Python only through a virtual environment
RUN python3 -m venv /opt/venv \
 && /opt/venv/bin/pip install --no-cache-dir pytest==8.3.5
ENV PATH=/opt/venv/bin:$PATH

# Empty unless --build-arg is given; setup.sh then uses its own pinned default.
ARG SHOWDOWN_COMMIT=
COPY setup.sh /opt/parity/setup.sh
# No package install scripts run (setup.sh fetches esbuild's platform binary explicitly when they are blocked).
RUN npm_config_ignore_scripts=true SHOWDOWN_COMMIT="$SHOWDOWN_COMMIT" SHOWDOWN_DEST=/opt/pokemon-showdown \
    bash /opt/parity/setup.sh \
 && chmod -R a+rX /opt/pokemon-showdown

ENV SHOWDOWN_DIR=/opt/pokemon-showdown \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp
WORKDIR /work
