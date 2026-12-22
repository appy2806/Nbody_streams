## graphify

This project has a graphify knowledge graph at graphify-out/.

Rules:
- Before answering architecture or codebase questions, read graphify-out/GRAPH_REPORT.md for god nodes and community structure
- If graphify-out/wiki/index.md exists, navigate it instead of reading raw files
- For cross-module "how does X relate to Y" questions, prefer `graphify query "<question>"`, `graphify path "<A>" "<B>"`, or `graphify explain "<concept>"` over grep — these traverse the graph's EXTRACTED + INFERRED edges instead of scanning files
- After modifying code files in this session, run `graphify update .` to keep the graph current (AST-only, no API cost)

## Timestepping decisions (do not reopen without new evidence)

- Keep one fixed global dt. An adaptive global dt was built, swept and removed in
  December 2026 (tag `archive/adaptive-dt`): x1.00-1.07 fewer force evaluations, because the
  satellite's core sets the step all the time. Do not re-add it.
- Per-particle block timesteps need a tree that is reused between rebuilds and walked for
  active particles only (as in GIZMO's GPU tree). `tree_gpu` rebuilds and walks everything
  every call, so do not propose block steps without that tree rewrite.
- Evidence and numbers: docs/main.md, "Timestepping: considered and not pursued".
