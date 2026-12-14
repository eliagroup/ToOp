---
title: "ADR-020: Operator Strategies instead of SwitchUpdates"
status: Draft
date: 2026-12-01
decision-makers: []
consulted: []
informed: []
depends_on: []
---

Currently, we build upon SwitchUpdateSchema as a list of switching actions that shall be applied. This is very similar to the interface of OperatorStrategies in the contingency analysis API. A thought is whether to just directly use them.

There are a few reasons not to do this:

- ADR 006 will completely rework the API, potentially including switching results. As the shared API is powsybl-based, I would expect some functionality to realize a RA API based action onto an IIDM grid.
- We might need more metadata around the SwitchUpdateSchema, e.g. to which action a switch update belongs, the name of the station that is switched for display purposes, ...

It is a question if we want to go ahead with this ADR or reject it, current tendency towards rejection.
