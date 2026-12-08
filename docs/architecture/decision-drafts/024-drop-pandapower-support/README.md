---
title: "ADR-024: Drop pandapower support"
status: Draft
date: 2026-12-02
decision-makers: []
consulted: []
informed: []
depends_on: []
---

In the past, ToOp has tried to maintain both pandapower and powsybl support and be independent of the underlying framework. After more than a year of focussing on powsybl, the pandapower support is meager at best. It is a large effort, especially on importing side, to maintain two source frameworks. The long-term perspective of ToOp mentions several deeper integrations into powsybl, which raises the question on which state the pandapower support shall be upheld.

On the flip-side, the separation has also enforced sensible abstractions in the ToOp architecture, such as the backend that extracts all data from powsybl at once and then sends it into preprocessing. This pattern seems helpful to structure the importing, and when pandapower is dropped, the assumption of multiple grid frameworks might be sensible to keep to guide towards clean architecture.

Concretely, pandapower and powsybl are abstracted away in three major locations:

- The contingency lib
- The importing pipeline (asset topology generation + masks + AbstractBackend)
- The AC validation (leftover from a time before we had the contingency lib)

Going forward, we would like to prune pandapower support. It is to be discussed if partial pandapower support shall be retained in reduced form:

- A barebones AbstractBackend to extract PTDF/etc from pandapower, so that ToOp can run given an action set.

However, the recent addition of a [pandapower -> powsybl](https://github.com/powsybl/pypowsybl/blob/main/pypowsybl/network/impl/pandapower_converter.py) converter seems to make this feature obsolete as well, if required, a grid can be converted to powsybl and then imported. It is questionable which one is less reliable, an upstream converter that is not even properly documented or an unmaintained interface in ToOp. But that might be an unavoidable pain for pandapower based users of the library.

The current sentiment goes towards a full removal of the pandapower dependency from the repo.
