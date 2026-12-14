---
title: "ADR-013: Sparse PTDF"
status: Draft
date: 2026-11-27
decision-makers: []
consulted: []
informed: []
depends_on: []
---

ToOp is currently optimized for grids up to ca 10k buses, after that the quadratic memory requirement of a dense inverse slows down the approach so much that it is no longer sensible. All operations that update the dense inverse (as in compute_bsdf_lodf_static_flows) are extremely costly and very low batch sizes are required to even run the problem, even on strong hardware. However, there is some interest in a europe-scale optimization within the ToOp approach. A fundamental proposal how to tackle these scales is to replicate the same DC/AC structure, but let the DC solver retain sparse LU decompositions instead of dense inverses. As sparse support on GPU is tricky, this would likely mean that the sparse DC solver will run on CPU and would have to target process-parallelism more than SIMD (SIMD in the math routines, but no need to SIMD-parallelize between topologies). That also means most padding approaches in the current solver can be replaced by skipping computations (e.g. fake BSDF computations). 

Fundamentally, there are two ways how to implement sparse-ptdf maths:
- Abstractions around the math calls + low level routines (bsdf/lodf/etc), replace them transparently but keep the surrounding jax code
- A full-woodbury solver rebuild in Rust/Java + binding to a shared loadflow interface (benefits strongly from 014)

For the abstraction approach, the main question is the resulting performance. We have the approach to update the PTDF after all k branch-altering topology updates, so that we have rank-1 updates for all N-1 cases. This requires an ugly algorithm (Bennet's algorithm/Forrest-Tumlin/etc). However, it might be preffered to assemble rank k+1 updates for all N-1 cases including the same k topology updates on CPU and perform a simple woodbury identity without doing any LU updates. The full-woodbury approach has the advantage of better parallelization within a topology, as the individual woodbury updates can all happen on different cores with a shared-memory base LU decomposition. A small experiment might have to determine the preferred route for this approach. If the latter (no LU update, direct woodbury identity) is better, then likely a Rust/Java reimplementation is the way to go as the shared structure between an end-to-end woodbury approach and the current operational LU update approach might be minimal.
