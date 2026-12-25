# ADNI metadata

Follow the [manifest instructions](../../README.md#1-prepare-the-adni-csv-manifest). Supply authorized local ADNIMERGE and imaging metadata exports. Keep source records and participant-level outputs in an access-controlled location. This directory is ignored except for this README.

Each new row represents one position, ordered from earliest to latest. The same eligible image may fill several slots. Count unique PTIDs for participant totals and distinct acquisition dates for observed visits. The first dementia date is a cutoff for scan eligibility and is never a model feature.

Generate the manifest with [prepare_adni_csv.py](../../prepare_adni_csv.py). The longitudinal loader requires the cutoff and position columns.
