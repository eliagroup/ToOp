# Grid Helpers

The Grid Helpers package provides essential utility functions and abstractions for working with electrical grid models in [`pypowsybl`](https://pypowsybl.readthedocs.io/).

## Usage
This package is not intended to be used directly, but is rather a collection of functions used by other ToOp packages

## Overview

Grid Helpers bundles the pypowsybl operations the other packages share: data extraction, manipulation, and conversion.

### Key Features

- **Data Standardization**: Consistent interfaces for extracting loadflow results, branch parameters, and injection data
- **Example Networks**: Curated test grids including IEEE cases and synthetic networks
- **Loadflow Integration**: Parameter configuration and result extraction for power flow studies

## PyPowSyBl Key Data Structures and Concepts
- **Loadflow parameter**:A collection of loadflow parameter used by the ToOp project.
- **Helpers**: A standardized function set to get grid information. Heavy used by the [`PowsyblBackend`][toop_engine_dc_solver.preprocess.powsybl.powsybl_backend.PowsyblBackend]. 
- **Asset Topology helpers**: Powsybl helpers expose asset-topology support, with canonical master data and runtime station snapshots as the productive model; legacy topology wrappers remain available for compatibility.
- **Single line diagram (SLD)**: A modified version of the powsybl SLD, with a bright and dark mode. This could be integrated into powsybl itself as it's own package (java).
- **Polars DataFrame**: Once you have millions of rows in you dataframe, the PowSyBl (Java) to PyPowSybl converter (Java->C++->Python->Pandas) becomes slow. You can eliminate one large bottleneck by removing pandas from this data extraction path. Ideally the transfer from Java to PyPowSyBl would deliver in this case parquet as a format. The speed boost only starts with large amount of N-1 cases: 3000 Bus network with more than 500 N-1 cases. Below that the speed of collection is roughly equal.

### Integration Examples

For complete integration examples with other ToOp packages, see:

- **[DC Solver Examples](https://eliagroup.github.io/ToOp/quickstart/)**: Grid preprocessing and optimization setup
- **[Contingency Analysis](https://eliagroup.github.io/ToOp/contingency_analysis/intro/)**: N-1 analysis configuration
- **[Topology Optimizer](https://eliagroup.github.io/ToOp/topology_optimizer/intro/)**: Multi-objective switching optimization

## Reference Documentation

For detailed API documentation, see:

- **[PyPowSyBL Helpers][toop_engine_grid_helpers.powsybl]**: Full pypowsybl functionality guide
- **[Example Networks][toop_engine_grid_helpers.powsybl.example_grids]**: Comprehensive test network catalog
