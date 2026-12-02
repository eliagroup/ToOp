---
title: "ADR-026: Contingency Propagation"
status: Draft
date: 2026-12-02
decision-makers: []
consulted: []
informed: []
depends_on: []
---

Currently, the powsybl and the ToOp contingency propagation are different. Part of it is already exposed through pypowsybl, hence we could reuse the same contingency propagation in the importer instead of our self-built graph walk.
