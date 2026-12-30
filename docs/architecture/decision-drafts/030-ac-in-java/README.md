---
title: "ADR-030: AC in java"
status: Draft
date: 2026-12-10
decision-makers: []
consulted: []
informed: []
depends_on: ["002"]
---

Currently, we loose quite significant amounts of performance through the java-python layer. Copying all data between them, even with the limit results, tends to take more time than running the actual loadflow. The long-term fix would be to port the entire AC worker to java. We surely won't do that before we have done some cleanup and the postgres rework.

The AC worker does not do a lot. It includes

- Worker handling + queue communication (currently kafka, soon postgres)
- Saving + choosing topologies
- Running the contingency analysis (already in java)
- Evaluating the contingency analysis down to metrics

Hence, the size of the service would not be too large. However, we would have a mixed technology stack, where the features which are currently implemented in python need to move to java. That would include minor duplication, as the queue handling is currently shared between DC and AC.

The performance benefit, especially with a high-performance research solver, makes this rewrite relatively attractive.
