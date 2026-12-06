FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/models RAG_DATA_DIR=/data
WORKDIR /app
COPY requirements.txt requirements-api.txt ./
RUN pip install -r requirements.txt -r requirements-api.txt
COPY rag ./rag
COPY dashboard ./dashboard
COPY scripts ./scripts
COPY docs ./docs
EXPOSE 8000 8501
CMD ["uvicorn", "rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
