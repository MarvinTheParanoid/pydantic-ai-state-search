# Default recipe: run all checks
default: check

# Sync environment and dependencies (including optional pax extra)
sync:
    uv sync --extra pax

# Launch Pax from this repo's environment (loads .pax/settings.json)
pax *args:
    uv run pax {{args}}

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
