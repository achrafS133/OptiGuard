# Contributing to OptiGuard AI

Thank you for improving OptiGuard. A few conventions keep the repo maintainable.

## Setup

```bash
pip install -e ".[dev]"
pre-commit install
```

## Code style

- **Formatter:** Black (line length 100)
- **Linter:** Ruff (`E`, `F`, `I`, `N`, `W`)
- **Types:** MyPy encouraged for new modules under `src/`

Run before opening a PR:

```bash
ruff check src tests
black src tests
pytest tests
```

## Commits

Use [Conventional Commits](https://www.conventionalcommits.org/): `feat:`, `fix:`, `docs:`, `chore:`, `test:`, `refactor:`.

## Pull requests

- Keep changes focused; link related issues when applicable.
- Update `CHANGELOG.md` under **Unreleased** for user-visible changes.
- Do not commit datasets, checkpoints, secrets, or `.env` files.

## Medical / regulatory

Do not claim regulatory clearance in docs or commit messages. Flag experimental features clearly.
