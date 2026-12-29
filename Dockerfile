FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 AML_DATA_DIR=/data AML_HOST=127.0.0.1
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[web,otel]" && useradd --create-home app && mkdir -p /data && chown app /data
USER app
EXPOSE 8000
# Binds to loopback inside the container by default. To publish the port, set AML_HOST=0.0.0.0 (docker-compose.yml does)
# AND provide AML_API_KEY / AML_APPROVAL_KEY; the API refuses every protected call without a key.
CMD ["sh", "-c", "exec aml serve --host \"$AML_HOST\" --port 8000"]
