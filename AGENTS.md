# AGENTS.md — The MLX Field Guide

A structured learning resource (markdown only) on generative-AI concepts, the MLX
framework and how Apple's ML ecosystem compares to CUDA. Three pillars:
`01-foundations/` (numbered pages that build on each other), `02-ecosystem/`,
`03-contributing/`, plus `glossary.md`. Reader: a developer who works with MLX but has no
prior ML background.

## Accuracy rules

- **Verify every MLX / mlx-lm claim by running it or reading the source**, against the
  **latest release**, not whatever is installed: check PyPI
  (`curl -s https://pypi.org/pypi/mlx/json`, same for `mlx-lm`), run with
  `uv run --with mlx==<version> --with mlx-lm==<version> ...`, and cite the version on the
  page. Behaviour changes between minor versions.
- When reading library source to back a claim, check out the **released tag** matching that
  version (`git checkout v<version>`), not `main`: unreleased features must not be
  described as available.
- Put measured numbers in the page, and fix contradictions with other pages in the same
  change.
- mlx-forge, mlx-arsenal, smeltr and the `-mlx` ports are community tools
  (github.com/dgrauet), not ml-explore projects: describe them as such.

## Structure and links

- A new Foundations page takes the next number, is added to the README's learning path and
  to the pillar README, and links new terms to `glossary.md` anchors
  (`[term](../glossary.md#slug)`, anchor defined as `<a id="slug"></a>`).
- Run `python3 scripts/validate_docs.py` before committing: broken relative links, missing
  glossary anchors, nested links, glossary links inside code blocks. It is meant as a
  pre-commit hook.
- `docs/` holds ADRs only; specs and plans stay outside the repo.

## Workflow

Branch + PR, Conventional Commits (`docs(foundations): add <topic> (<n>) page`), squash
merge. Avoid stacked PRs: merging the base with `--delete-branch` closes the child.
