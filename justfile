# Default recipe: run all checks
default: check

# Sync environment and dependencies (including optional pax extra)
sync:
    uv sync --extra pax

# Launch Pax with Gemini 4 Neon (Google Cloud SA) + Ollama env + project plugin (.pax/settings.json)
pax *args:
    #!/usr/bin/env bash
    set -euo pipefail
    if [ -z "${GOOGLE_APPLICATION_CREDENTIALS:-}" ]; then
        if [ -f "google-sa.json" ]; then
            export GOOGLE_APPLICATION_CREDENTIALS="$(pwd)/google-sa.json"
        elif [ -f "google_sa.json" ]; then
            export GOOGLE_APPLICATION_CREDENTIALS="$(pwd)/google_sa.json"
        fi
    fi
    export GOOGLE_CLOUD_LOCATION="${GOOGLE_CLOUD_LOCATION:-global}"
    export OLLAMA_BASE_URL="${OLLAMA_BASE_URL:-http://localhost:11434/v1}"
    exec uv run pax -m google-cloud:gemini-4-neon {{args}}

# Format code with ruff
fmt:
    uv run ruff format .

# Lint code with ruff
lint:
    uv run ruff check .

# Auto-fix lint issues with ruff
fix:
    uv run ruff check --fix .

# Type check with ty
typecheck:
    uv run ty check

# Run test suite
test *args:
    uv run pytest -v {{args}}

# Run full verification suite (format check, lint, typecheck, tests)
check:
    uv run ruff format --check .
    uv run ruff check .
    uv run ty check
    uv run pytest -v
