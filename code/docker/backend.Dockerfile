# GUI back end: FastAPI on top of the pipeline code, so the GUI can list, run and evaluate it.
# Built from the repository root (see docker-compose.yml). Trained tokenizers, checkpoints and the
# corpus are mounted as volumes instead of copied in, so the image stays small and uses the same
# files as the report.

FROM python:3.10-slim

WORKDIR /app

# Only the packages the GUI back end and the jobs it starts actually import: the tokenizer libraries,
# numpy and tiktoken. The scraping and dataset packages in requirements.txt (datasets, pyarrow, pandas,
# tree-sitter grammars) are several hundred MB and only used by the offline pipeline, so they are left
# out. The versions are read from requirements.txt, so both stay pinned to the same releases.
COPY requirements.txt reqs/pipeline.txt
COPY gui/backend/requirements.txt reqs/backend.txt
RUN grep -E '^(numpy|regex|sentencepiece|tokenizers|tiktoken)==' reqs/pipeline.txt > reqs/gui.txt \
 && pip install --no-cache-dir -r reqs/gui.txt -r reqs/backend.txt

# torch is kept out of requirements.txt on purpose (the GPU pod needs a CUDA build). The container
# only runs small GUI jobs and serves the trained models, so the CPU build is enough.
RUN pip install --no-cache-dir torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu

COPY . .

EXPOSE 8000
CMD ["uvicorn", "main:app", "--app-dir", "gui/backend", "--host", "0.0.0.0", "--port", "8000"]
