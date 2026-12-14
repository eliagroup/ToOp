---
title: "ADR-019: Reconnections"
status: Draft
date: 2026-12-01
decision-makers: []
consulted: []
informed: []
depends_on: []
---

Currently, ToOp can

- do busbar reassignments
- open busbar couplers
- disconnect elements
- switch PSTs

That leaves out one more major dimension that day-ahead operators are concerned with: Reconnections. Reconnections, also reffered to as "cancelling maintenances", is the process of taking a piece of equipment that the maintenance planning has disconnected and reconnect it within the topology optimization. This is technically a costly process, but still fits into the non-costly part of the day-ahead work. A full optimization of this process would have to take into account the cost of cancelling the maintenance, the risk and additional operating costs of leaving the equipment piece unmaintained until an alternative appointment to perform the maintenance can be found, the redispatch cost saving of cancelling the maintenance, etc. This is out of scope of the ToOp project for now. However, with a relatively simple implementation, the operators which currently have to take these decisions can be supported. Adding another repertoire dimension for number of reconnections enables a very easy comparison, where operators can see for 0, 1, ..., N reconnections, what are the best topologies found and how much overload remains on the grid. 

To roughly include the complexity of a cancellation, the reconnections are assigned different priorities. Let's assume we have 3 discrete categories in the SO operations: high, mid and low. A high-category maintenance can only be cancelled if severe operational pressure demands so, so within ToOp, it is not optimized and just assumed to not be part of the action set. Mid-category require significant overload savings from cancelling the maintenance. Low require less and they are easy to cancel and reschedule. The priority level will then become an an additional penalty in the fitness function roughly equivalent to the expected MW saving, such that the cell with x reconnections will favor the candidates of lower priority when similarly effective.

When 010 timeseries optim is implemented, another concern added may be the movement of maintenances, only changing the interval in which they are active but not whether they happen at all. This shall be scope of a separate ADR.

The implementation required for reconnections would incude

- A LCDF (line closure distribution factors) implementation, which is just a LODF with inverse sign.
- Wiring through the solver to pipe the reconnections to compute_lodf_bsdf_static_flows.
- An optimizer addition to store and mutate reconnections
- Importing functions that read the available reconnections from some format (maybe check in NC profiles if this is modelled out already?)
- Test-harness to check for correctness, e.g. that no line gets disconnected that was just reconnected
