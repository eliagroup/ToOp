---
title: "ADR-031: Metrics go up"
status: Draft
date: 2026-12-17
decision-makers: []
consulted: []
informed: []
depends_on: []
---

Currently, all our metrics share the property that a higher value is worse. The only exception to this is the DC fitness. Notably, the AC fitness follows the logic of higher -> worse, so it is technically a "penalty" and not a fitness.

To be consequent, all metrics should go up. E.g. a higher value is worse. We also rename all occurrences of fitness to penalty.
