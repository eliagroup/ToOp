---
title: "ADR-022: Sensitivity-based topology simplification"
status: Draft
date: 2026-12-01
decision-makers: []
consulted: []
informed: []
depends_on: []
---

There are topologies which have a decent impact in DC, but their AC effect is very limited. Sometimes, the optimizer opens additional couplers that make sense in DC, but not in AC. As a direct AC based optimization is infeasible, a question is if such mistakes can be corrected for post-optimization. 

One idea would be to perform a sensitivity computation of the *inverse* of every action after the topology has been applied, e.g. take every split, every disconnection and every PST that has been changed and compute sensitivities for them towards the defining contingencies. If the removal of an action has a low sensitivity towards the congestion, lower than the remaining band towards overload, then it is sensible to assume that the topology can be simplified. The simplified candidate needs to still undergo full AC validation as all candidates that are to be presented to the operators, but it might be added to the queue by the AC validator (which then isn't only a validator anymore, technically speaking).

The impact computation could happen through

- Either by AC trial+error, just computing a single loadflow with each thing removed
- Or by Sensitivity Analysis API in powsybl, that offers direct sensitivity computations based on the loadflow jacobian

Likely the latter is the best approach.
