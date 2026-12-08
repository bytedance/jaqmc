# Example contribution

This package demonstrates how JaQMC contributions are structured in the
monorepo workspace.

## Commands

Install `jaqmc-contrib-example` from the workspace root and run its commands:

```bash
uv sync --package jaqmc-contrib-example
source .venv/bin/activate
jaqmc example-contrib info
jaqmc example-contrib version
```

Both commands inspect package metadata without importing heavy JaQMC runtime modules at CLI startup.

## Layout

| Path | Purpose |
|------|---------|
| `src/jaqmc_contrib_example/cli.py` | Click group registered via `jaqmc.apps` |
| `tests/` | Package-local pytest suite |
| `docs/` | Package docs collected into the main site |

See also the repository guide at <project:../../adding-contributions.md>.
