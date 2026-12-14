---
title: "ADR-025: Drop contingency lib"
status: Draft
date: 2026-12-02
decision-makers: []
consulted: []
informed: []
depends_on: []
---

The current contingency lib serves multiple purposes purposes: 

- It abstracts away from pandapower + powsybl
- It serves a well-designed and storage capable loadflow results interface
- It implements missing features that are not yet in the respective frameworks

The first point will be obsolete with 024 drop pandapower. The second point does not require a separate package. The third point is bad design, missing features in the loadflow solver engine should be PR-ed upstream directly in the solver package and not be maintained in a wrapper library.

Hence, all arguments to have the contingency lib are essentially void and we should drop it. Of course, we can only do so once we have actually implemented all features that we need upstream and once dropping pandapower support has been decided.
