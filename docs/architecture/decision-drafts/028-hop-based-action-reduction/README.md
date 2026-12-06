---
title: "ADR-028: Hop-based action reduction"
status: Draft
date: 2026-12-02
decision-makers: []
consulted: []
informed: []
depends_on: []
---

It is typical in operations to only require actions in a certain circumference around a congestion, with number of hops being the distance metric. This hop distance might depend on the grid area, long corridors might require large hop distances while very meshed grids can operate with lower distances.

Restricting the optimizer to a hop distance would

- speed up the computation
- return more understandable results

so it is a sensible addition to ToOp. This restriction could either happen

- At import time, cleaning the action set (easy to implement)
- At optimization time as a metric result from a graph walk/lookup in a busxbus distance matrix

The latter would have the advantage that this could become a repertoire dimension, such that the search radius can be examined post-optimization. But an easier approach would be to add the filtering at the end of the importing time, after all actions have been enumerated.

The hop-based action reduction could also be combined well with 015-bruteforce mode where a very restricive distance around the congestion, we perform a full bruteforce, and for the rest of the grid, random search is used.
