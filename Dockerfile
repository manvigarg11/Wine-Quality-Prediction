FROM node:22-alpine AS frontend
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 WINEIQ_DB=/app/data/history.sqlite3 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
WORKDIR /app
COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt
COPY backend/ backend/
COPY winequality-red.csv .
RUN python -m backend.train
COPY --from=frontend /app/frontend/dist frontend/dist
RUN useradd --create-home --uid 10001 wineiq && mkdir /app/data && chown wineiq:wineiq /app/data
USER wineiq
EXPOSE 8000
CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000"]
