# The web page (secondread/web). See docs/HOSTING.md.
FROM python:3.12-slim
RUN pip install --no-cache-dir uv==0.11.32
WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY secondread ./secondread
RUN uv sync --locked --no-dev --no-editable --no-cache --python /usr/local/bin/python3 \
    && useradd --create-home app
USER app
ENV HOST=0.0.0.0 PORT=8080
CMD ["/app/.venv/bin/python", "-m", "secondread.web"]
