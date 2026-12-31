# DeepLens CPU image. Build:  docker build -t deeplens .   Run:  docker run -p 8000:8000 -v "$PWD/data:/app/data" -v "$PWD/models:/app/models" deeplens
# NOTE: written for deployment but not built in the development sandbox (no Docker daemon there).
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 DEEPLENS_HOST=0.0.0.0 DEEPLENS_PORT=8000
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"
CMD ["python", "run.py"]
