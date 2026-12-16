# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

import pandas as pd
from toop_engine_importer.pypowsybl_import.contingency_from_file.helper_functions import AllGridElementsSchema


def test_all_grid_elements_schema_validates_grid_elements() -> None:
    grid_elements_data = pd.DataFrame(
        {
            "element_type": ["LINE", "GENERATOR"],
            "grid_model_id": ["rdf1", "rdf2"],
            "grid_model_name": ["line1", "generator1"],
        }
    )
    validated_df = AllGridElementsSchema.validate(grid_elements_data)
    assert not validated_df.empty
    assert validated_df.equals(grid_elements_data)
