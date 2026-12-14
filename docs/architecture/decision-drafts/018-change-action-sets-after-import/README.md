---
title: "ADR-018: Change Action sets"
status: Draft
date: 2026-11-27
decision-makers: []
consulted: []
informed: []
depends_on: ["001"]
---

Currently, our optimizer starts with exactly the action set that the importer produced. However, in reality, there might be situations in which the operator might want to delete actions (or categories of actions, such as all switching actions on a specific station). Operational reasons that are not clear from the grid files might dictate such a restriction. We do not envision *addition* of actions after import, as that corresponds with a large overhead, such that a rerun of the importing pipeline seems the more feasible scenario to support action additions. On PSTs, groupings or ranges might be adjusted after the import, so extending the range might technically add actions. However, extending the PST range will not incur a rebuild of the cached loadflow structures.

This ADR has a soft dependency on 016, as a format for stored action sets would be a great basis to define action set changes as well.
