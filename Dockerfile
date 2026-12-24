FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 AML_DATA_DIR=/data
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[web,otel]" && useradd --create-home app && mkdir -p /data && chown app /data
USER app
EXPOSE 8000
CMD ["aml", "serve", "--host", "0.0.0.0", "--port", "8000"]
