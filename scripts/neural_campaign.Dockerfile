# Linux CPU image for the supervised neural comparison (configs/neural_comparison.json).
# Build context: a directory holding review.bundle, a git bundle of the pinned review branch.
# The locked `deep` extra pulls Linux CUDA wheels even for CPU use: about 3.2 GB to download.
FROM ghcr.io/astral-sh/uv:0.11.16 AS uv
FROM python:3.12-slim
ARG COMMIT
ARG BRANCH=review/neural-and-interval-closeout
COPY --from=uv /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends git libgomp1 && rm -rf /var/lib/apt/lists/*
COPY review.bundle /tmp/review.bundle
RUN git clone --branch "$BRANCH" /tmp/review.bundle /opt/gridcast && rm /tmp/review.bundle
WORKDIR /opt/gridcast
RUN test -n "$COMMIT" && test "$(git rev-parse HEAD)" = "$COMMIT" && test -z "$(git status --porcelain)" \
    && uv sync --frozen --python 3.12 --extra deep && test -z "$(git status --porcelain)"
ENV GRIDCAST_JOBS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 \
    NUMEXPR_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="" PYTHONPATH=src PYTHONUNBUFFERED=1
