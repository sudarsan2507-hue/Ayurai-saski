FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake curl libsndfile1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app

# CPU-only torch keeps the image small
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
 && CMAKE_ARGS="-DGGML_NATIVE=OFF" pip install --no-cache-dir llama-cpp-python==0.3.38

COPY saksi saksi
COPY web web
COPY bench bench
COPY data/demo_cases.json data/codes.yaml data/corpus/gloss_core.py data/
COPY scripts scripts
RUN mkdir -p data/corpus && mv data/gloss_core.py data/corpus/ \
 && bash scripts/fetch_assets.sh   # models + GRETIL corpus fetched at build, never committed

# No real patient data in the image; cases live in memory only.
ENV SAKSI_LAZY=0 OMP_NUM_THREADS=4
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s CMD curl -fs localhost:8000/api/health || exit 1
CMD ["uvicorn", "saksi.api:app", "--host", "0.0.0.0", "--port", "8000"]
