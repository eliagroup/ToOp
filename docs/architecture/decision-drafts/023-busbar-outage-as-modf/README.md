---
title: "ADR-023: Busbar-outages as MODFs"
status: Draft
date: 2026-12-01
decision-makers: []
consulted: []
informed: []
depends_on: []
---

The current approach at busbar-outages is a skeleton logic developed a year ago. The idea behind the skeleton logic is to perform a busbar outage, but to leave one branch standing that reaches the busbar so it isn't disconnected and causes a network split, which drives the lodf/bsdf denominator to zero. This skeleton branch has zero flows and thus does not influence the loadflow results, it is simply there to enable a "converged" DC loadflow and avoid PTDF singularity. The disadvantage of the current approach is that it

- relies on assumptions about which branch can become the skeleton branch that are true at import time, but not necessarily at runtime. A retry logic is implemented to circumvent most of the problems, but that doesn't alleviate the problem completely
- Does not handle large formed islands well that stem from the busbar outage and a split performed somewhere else in the grid. It can be argued that this edge case shall never be a viable topology and thus it is ok to fail a loadflow in this case which will lead to topology rejection.
- Takes a major chunk of the current loadflow solving time

Thus, the question is whether the approach should be refactored. There are a couple of ideas, also discussed in the internal paper draft "Network splitting outages in powerflow calculations".

Ideas are:

- Still skeleton approach, but with a runtime graph walk to determine the skeleton branch
- Mathematical approaches like partial refactoring, grounded laplacian handling, ...

The paper shall serve as a decision basis, so this ADR should stay open until it is decided which way to go in an implementation.
