# Instructions for Codex

The project rules live in `CLAUDE.md` in this directory. Read it first and follow it: layout, semantics vs JAX, naming,
types, the workflow for changes, how to test, and numerical conventions all apply to you unchanged. Do not copy its
contents here, so the two files cannot drift apart.

Where `CLAUDE.md` is written for Claude, read it as follows:

- Commit trailer: `CLAUDE.md` asks for a `Co-Authored-By: Claude` trailer. Do not claim to be Claude. End your commits
  with a `Co-Authored-By` trailer that names the model you are, or leave the trailer out if you do not know it.
- Commit identity, English-only text, one issue per commit, "Stop after every commit" (report and wait for the user's
  reply before the next change), "Do not push" and "never rewrite published history" apply to you exactly as written.
  Change the version only when the user asks for a release (see "Change the version only for a release" in
  `CLAUDE.md`).
- Run the checks from `CLAUDE.md` before you report a change as done: `uv run --extra test --with ty ty check` and,
  after `(cd tests/web && pnpm install)`, `uv run --extra test pytest -q`, which runs the tests in Pyodide (about a
  minute).
