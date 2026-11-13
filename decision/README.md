# Decisions (ADRs)

This folder records every significant decision made while developing this
project, one Architecture Decision Record (ADR) per file. Agents and
contributors should check here first when they have a question about why the
project is built the way it is, and read only `Accepted` ADRs by default.

Write an ADR when a choice is hard to reverse or would be questioned later,
for example model architecture, data handling, training setup, or evaluation.

## Lifecycle — supersede, never rewrite; deprecate, never delete

- **Decision changed** → write a new ADR, then set the old one's `status:` to
  `Superseded by ADR-<slug>` with one line saying why. The history is the value.
- **Subject removed** → set `status: Deprecated` with one line of context.
- **Typos / links / clarity** → edit freely, including the title text, but never
  the filename. The decision itself is immutable.
- List the ADRs that are not currently in force with:
  `grep -L '^status: Accepted' decision/ADR-*.md`

## File format

Name the file `ADR-<short-kebab-title>.md`; the body must be 15 lines or fewer.
The filename is the ADR's identity and must not change once committed, because
a rename breaks every citation of it (other ADRs, notes, code comments,
the report).

```markdown
---
status: Accepted # Accepted | Superseded by ADR-<slug> | Deprecated
date: YYYY-MM-DD
areas: [data] # greppable tags, e.g. data, model, training, evaluation
---

# ADR — Title

Context: <the situation, 1-2 lines>
Decision: <what we chose, 1-2 lines>
Why: <the deciding reasons, 2-3 lines>
Rejected: <alternatives and the one-line reason each lost>
```
