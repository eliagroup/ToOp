---
title: "ADR-029: ToOp MCP interface"
status: Draft
date: 2026-12-02
decision-makers: []
consulted: []
informed: []
depends_on: []
---

Agentic analysis workloads (and us debugging stuff) might benefit from a well-defined MCP interface to ToOp, such that agents can autonomously perform optimizations. We might ship it together with [pypowsybl-mcp](https://github.com/powsybl/pypowsybl-mcp)

Before we implement any MCP however, we should see how far we get with documenting the current API well and simplifying call signatures.
