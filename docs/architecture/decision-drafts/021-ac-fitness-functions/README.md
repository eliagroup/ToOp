---
title: "ADR-021: Configurable AC fitness functions"
status: Draft
date: 2026-12-01
decision-makers: []
consulted: []
informed: []
depends_on: []
---

Currently, we only have a DC fitness function that can be configured through the parameters. However, we want to be able to have AC fitness functions as well, primarily for display reasons. Currently, the frontend evaluates these fitness functions, but it seems more appropriate to evaluate them directly in the AC pipeline. This way, they can be part of logged metrics and be used for potential AC post-hoc optimization. They would be just another metric together with the other metric, and I would not repeat the mistake of flipping the sign on the fitness as in DC.

A similar format to the DC fitness function definition can be reused, with two additions:

- There can be more than one AC fitness function
- Each of them needs a name
