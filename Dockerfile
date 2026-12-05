# One image for every part of the application that runs our own code: the
# command that runs a case, the mock server and the playground. Which one a
# container runs is chosen where it is started; see compose.yaml.

FROM python:3.12-slim-bookworm

# uv installs the dependencies from the lock file, exactly as CI does.
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Dependencies first, in a layer of their own: it is rebuilt only when the
# lock file changes, not on every code change. The playground's dependencies
# are included so that one image can run it too.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --group ui --no-install-project

COPY README.md ./
COPY src ./src
COPY playground/app.py ./playground/app.py
COPY playground/samples ./playground/samples
RUN uv sync --locked --no-dev --group ui

# The application runs as an ordinary user, not as root.
RUN useradd --create-home app
USER app

# With no other instruction a container runs the command line, so
#   docker run IMAGE run playground/samples/application.txt
# runs that document through the pipeline.
ENTRYPOINT ["python", "-m", "agentic_underwriting.cli"]
CMD ["--help"]
