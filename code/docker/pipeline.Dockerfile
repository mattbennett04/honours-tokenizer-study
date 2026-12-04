# The data science pipeline in one image: scraping, cleaning, tokenizer training, language model training
# and every evaluation, run through the Makefile. Built from the repository root (see docker-compose.yml).
#
# The repository is mounted at /app when the container runs, so the corpus, trained tokenizers,
# checkpoints and result files are read from and written to the same folders as a local run. The
# image only fixes the environment: Python 3.10, the pinned packages in requirements.txt and torch.
#
#   docker compose run --rm pipeline help                  list the targets
#   docker compose run --rm pipeline tokenizer-eval        any Makefile target
#   docker compose run --rm pipeline-gpu check-gpu         the CUDA build, on a machine with an NVIDIA GPU

FROM python:3.10-slim

# make runs the pipeline; git is used by the corpus checks
RUN apt-get update \
 && apt-get install -y --no-install-recommends make git \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# torch is kept out of requirements.txt on purpose, because the CPU and GPU builds come from different
# package indexes. The CPU build is the default; the pipeline-gpu service in docker-compose.yml passes
# the CUDA 12.8 index instead, which the RTX 5090 (Blackwell) needs.
ARG TORCH_VERSION=2.12.0
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir torch==${TORCH_VERSION} --index-url ${TORCH_INDEX_URL}

COPY . .

# no display in the container, and print each log line as it happens
ENV MPLBACKEND=Agg \
    PYTHONUNBUFFERED=1

ENTRYPOINT ["make"]
CMD ["help"]
