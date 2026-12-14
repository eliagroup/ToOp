---
title: "ADR-027: Export the same changes as the validator sees"
status: Under Implementation
date: 2026-12-02
decision-makers: []
consulted: []
informed: []
depends_on: []
---

Export routines (dgs, openrao, ...) currently use a different set of functions to apply the topology to a powsybl grid than the AC validator. This is not so optimal, as resultingly the export might be different.

In a rework, we want to extend the SwitchUpdateSchema to a NodeBreakerUpdateSchema that holds
- Switch updates
- PST updates
- Metadata about the switch updates to group them into actions

Then, the NodeBreakerUpdateSchema becomes the new input for the PostprocessRunners.
