# galactic_tidal_constraints: agent instructions

Rules for AI agents working in this repo.

## What this branch is
`modern` is a from-scratch rewrite of this project (formerly galaxyJSPAM: SPAM
galaxy-collision simulations, scoring and optimization) as an installable, reproducible package.

- `working_research` holds the old code and is still used for research until `modern` reaches parity.
  It can be read for reference, but new code is defined as it's written rather than ported file by file.
- Any science change committed to `working_research` after this branch was created must be ported here too.

## Rules
- Ask before `git push`, deleting files, or any force/reset operation.
- Never commit data or large outputs. Data lives outside the repo (`../data/` in the workspace).
- Keep commits small, with one change each, and explain why in the message.
- Add a dependency only when code needs it.
- SPAM's Fortran lives in the JSPAM fork (`mbogden/JSPAM`, branch `simr-branch`), not here. Change it
  there and push, then update the pinned commit in `pyproject.toml` and `uv.lock`.
- Run tests and code inside the project's image (Docker locally, Apptainer on clusters), as the
  README's Install and Tests sections show. Not natively or in WSL.
- When adding code, remake `examples/notebooks/next_step.ipynb` (gitignored, never committed) to show
  just that step's new features: worked examples and the data structures they return. Append lasting
  features to the tour notebooks. Execute it in the image, saving the outputs in the notebook, for the user to review.
  For changes with no user-facing code (docs, refactors), skip it.
- Follow the decisions in `PLAN.md`. Don't add tools or structure that aren't listed there without asking.
