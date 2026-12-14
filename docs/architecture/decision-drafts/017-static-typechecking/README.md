---
title: "ADR-017: Static typechecking"
status: Draft
date: 2026-11-27
decision-makers: []
consulted: []
informed: []
depends_on: ["008"]
---

Currently, ToOp uses beartype during test-time to verify type-correctness. However, relying on this has a few flaws:

- Issues are only discovered at test time when the corresponding code runs
- Beartype uses stochastic checking, not all issues are discovered
- Beartype is relatively lenient with missing or too generic type annotations

Hence the effort is to introduce static type checking.  Multiple tools are available, but ty seems to be the community favorite. It makes sense to defer this effort until after the end-of-year cleanup, as functions that shall be deleted do not need type annotations.
