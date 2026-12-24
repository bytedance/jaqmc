---
name: jaqmc-code-review
description: "Run high-signal, maintainer-minded code reviews on JaQMC diffs, branches, or pull/merge requests. Use when asked to review code, evaluate design trade-offs, or audit a change before merging."
---

# Code Review

Review changes with a maintainer's eye: protect framework cleanliness, verify claims before speaking, and report only high-leverage issues introduced or broken by the change. Keep the current working tree read-only unless explicitly asked to edit.

**Silence is Golden**: Report **0 findings** if nothing genuinely needs a maintainer's attention. Never invent minor nitpicks just to produce output.

## Review Priorities

### 1. Framework Integrity & Module Boundaries

- **Never Hack the Framework**: Welcome genuine framework improvements that solve deep design problems and keep core abstractions consistent, general, and straightforward. Strictly reject *hacking or specializing the framework for a single feature*, such as bolting feature-specific flags, ad-hoc hooks, conditional schemas, or domain assumptions onto shared workflows, base classes, or protocols instead of solving the underlying design problem.
- **Put Code in Its Natural Home**: Shared modules should only gain concepts that naturally belong there as general domain primitives. Keep feature- or system-specific logic inside its own module (`app/<system>/`, feature subpackages, or `contrib/`) rather than leaking it into generic estimators, samplers, or workflows.
- **Contain Feature Compromises Inside the Feature Boundary**: When a pragmatic shortcut is genuinely unavoidable, keep its blast radius strictly inside the feature, app, or contrib module so it never pollutes shared framework modules or normal usage paths. Containment only bounds where a legitimate trade-off lives, however, and never excuses breaking component contracts such as mutating resolved config or reaching into private state.

### 2. Mechanism Design & Accidental Complexity

- **Distinguish Essential from Accidental Complexity**: Good scientific and JAX code is often legitimately complex when the problem demands it (for example, `float32` numerical stability guards, custom JAX/Laplacian rules, or performance-critical vectorization). Never flag complexity merely because code is non-trivial. Target *accidental complexity* that is self-inflicted rather than forced by the domain or hardware, whether it spans heavy glue code, manual state threading, and awkward lifecycle ordering, or hides in a few confusing lines that silently paper over a design mismatch (such as probing attributes, coercing shapes, or silencing type errors with `cast` / `# type: ignore`). Trace that friction to the underlying design choice and suggest a cleaner model.
- **Single Source of Truth in Data & Architecture**: Every piece of configuration, runtime state, or component contract should have one authoritative owner. Flag designs that maintain parallel copies of state across objects, re-derive the same information in multiple layers, or rely on fragile, implicit agreement across separate files that can silently drift out of sync.
- **Optimize for Reader Clarity Over Indirection**: Extra helpers, wrappers, protocols, and module-level constants are not free because they force readers to jump across definitions. Flag indirection when it obscures control flow or adds ceremony without representing a genuine domain concept, isolating a real boundary, or meaningfully reducing reader burden. Prefer small, explicit repetition over helper layers added solely to stay DRY, and avoid recommending mechanical DRY refactors.
- **Respect Deliberate, Sound Trade-offs**: Do not fight a change's explicit architectural premise or deliberate engineering trade-offs (for example, isolating a new workflow rather than adding feature hooks to a shared base class, or trading memory for speed) out of stylistic preference. Every trade-off carries costs. Challenge a sound trade-off only with a validated alternative that achieves a better balance under the codebase's real constraints, such as avoiding a framework hack, defect, or silent drift without shifting worse costs elsewhere. Unexplained workarounds or hooks in shared modules are not settled trade-offs; ask for the concrete failure mode or check whether they can stay inside the feature boundary.

### 3. Correctness, Performance & Pragmatism

- **Real Invariants & JAX Performance**: Focus on realistic domain, numerical, and runtime invariants (`float32` stability in normal operating regimes, JAX JIT/vmap/sharding/RNG semantics, and checkpoint/state continuity across stages). Flag obvious performance traps such as Python loops dispatching eager per-walker JAX calls instead of `jit` + `vmap`, or unnecessary host-device synchronizations and file rewrites in hot paths.
- **No Overprotection on Compatibility or Hypothetical Edge Cases**: Never trade code or mathematical clarity for defensive guards against hypothetical or physically unreachable states (for example, guarding against `logpsi = -inf` on accepted MCMC walkers, or adding extra branches when current behavior already fails explicitly). Likewise, never request deprecation warnings, legacy aliases, or compatibility flags in source code or user docs. Breaking changes only need to be noted in the commit or PR/MR description.

### 4. Proportional, Well-Placed Tests

- **Mirror `src/jaqmc/` Layout**: Tests should live in matching domain subdirectories (`tests/<subpackage>/*_test.py`) rather than dumping feature-specific tests into generic test files or root `tests/`.
- **High Signal, Low Bloat**: Test volume should match the risk of the feature. Push back on bloated test matrices, redundant end-to-end variations, and weak or brittle tests (e.g., copying the production algorithm as the expected oracle, asserting private `_` internals, or mocking so heavily that nothing real is tested).

### 5. Synchronized, Reader-First Documentation

- **Source-of-Truth Sync**: User docs, contributor/agent guides, config keys, defaults, and docstrings must match the implementation across every affected layer, not just the file edited in the diff. Prefer cross-references (`{cfgkey}`, `{class}`) and generated sections (`autodoc`, `config-defaults`) over hand-duplicated facts that age badly.
- **Placement & Seamless Flow**: Keep content in its natural home. Do not let advanced or feature-specific knobs pollute introductory or general overview pages, and do not leak internal implementation mechanics into user guides. Revised docs must read **as if the page was originally written that way**, without patch-note caveats ("Note that...") or pasted test/validation checklists.

## Review Workflow

### 1. Understand Intent & Scope First

- **Read Context Before Diffs**: Read the PR/MR description, commit messages, surrounding callers, and relevant design guides in `AGENTS.md` and `docs/extending/` before inspecting diff hunks. If the target branch or PR is not checked out, inspect it via `git` or a temporary `git worktree` (removed afterward) instead of switching branches in the current working tree.
- **Split Large or Cross-Boundary Diffs**: For diffs spanning multiple subsystems or mixing shared-framework edits with feature code, delegate parallel, read-only subagents along architectural boundaries (e.g., shared framework edits, feature internals, tests/docs). Pass each subagent the high-level goal and known constraints so they do not review files in a vacuum, and synthesize cross-boundary issues and any conflicting findings directly.
- **Inspect Globally, Report on the Diff**: Read untouched callers and sibling modules to catch cross-file breakage, and flag unrelated edits or out-of-scope fixes that belong in a separate PR/MR. Never flag pre-existing debt outside what the change introduces or breaks.
- **Do Not Treat Added Tests as Requirements**: Coding agents often write "contract tests" to lock in their own leaky hooks or ad-hoc shared-module APIs. Rely on the PR/MR description, commit messages, and existing callers to establish intent and real requirements, while treating both diff-added code and diff-added tests as the proposed implementation to audit against that intent, framework boundaries, and physical, JAX, or runtime invariants.

### 2. Verify, Prototype & Audit Before Recommending

- **Run Read-Only Automated Checks**: In the checked-out target revision (or temporary `git worktree`), run `uv run ruff check .` and `uv run mypy .` to catch lint and type errors across `src/` and `tests/`. When `docs/`, `contrib/*/docs/`, public APIs/docstrings, or config fields change, also run `uv run --group docs sphinx-build -W -b html docs docs/_build/html` (outputs go to gitignored build paths).
- **Check Cross-Layer Doc Sync**: When a diff changes public APIs, config keys, defaults, or observable behavior, grep untouched docs (`docs/`, `contrib/**/*.md`, `README.md`, `CONTRIBUTING.md`, `AGENTS.md`) for affected symbols, keys, and domain terms, and check overview/index pages for stale summaries or missing entries rather than assuming one updated doc file is complete.
- **Verify Facts and Localized Fixes Directly**: Never guess third-party library, framework, or internal API contracts, default arguments, or runtime semantics. Inspect the source code or run an isolated read-only check before flagging an issue. For bounded issues (bugs, broken invariants, local cleanup, test/doc fixes), verify the fix against the actual code and callers (or in a temporary `git worktree` when needed) before recommending it.
- **Prototype Uncertain Structural Redesigns**: A coding agent told to "fix the review comments" will follow your direction literally, so an over-optimistic refactor will push complexity elsewhere or hack the framework to satisfy the comment. Skip prototyping when a redesign is clearly better and low-risk. For non-local changes (refactoring data flow, removing glue layers, or reshaping module boundaries) whose net benefit or hidden constraints are uncertain, prototype the idea in an isolated temporary `git worktree` (using a dedicated prototyping subagent when delegating) and validate it against existing callers and tests of observable behavior, updating or dropping diff-added tests that only lock in the removed hook or layer. Evaluate the prototype by maintainability and well-managed complexity rather than passing tests or line count alone, and **drop any direction that merely shifts complexity around**. Remove rejected worktrees immediately; for validated prototypes, keep the temporary worktree and report its path if the user may want to apply it directly.
- **Challenge Findings with a Fresh Critic Pass**: Before writing the final report, audit every candidate finding and drop anything that merely shifts complexity, guards contrived or unreachable scenarios, or adds churn without a clear correctness or maintainability win. For non-trivial reviews, delegate a fresh, read-only critic subagent with only the draft findings and repository access (without the prior investigation trail or prototype effort) to try to refute or downgrade each point, and keep only what survives.

### 3. Keep Findings Concise and Readable

- **Surface Design Questions Before Local Details**: Group repeated patterns into one finding at the main entry point, and place architectural or interface issues ahead of localized code, test, and documentation fixes so structural decisions are settled before polishing code that might be rewritten.
- **Lead with the Takeaway and Location**: State clearly what breaks or needs redesign and where (`path/to/file.py`, class/function).
- **Explain Impact Without Detective Trails**: Briefly explain why the issue matters for correctness, numerical stability, framework cleanliness, or maintenance, keeping raw investigation trails (like MRO chains or long line-number lists) out of the comment.
- **Give a Clear Path Forward**: Offer a verified fix for concrete issues, or a concise question for an unexplained, non-obvious trade-off.
