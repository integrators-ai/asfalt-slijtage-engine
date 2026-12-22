"""Benchmark layer: AsfaltAI versus the CROW decay models, on the same pairs.

    [reference + inspections]  ->  [panel]  ->  [methods]  ->  [pairs.parquet]
                                                                     |
                                              [metrics] + [aggregate] -> [report]

Generic, like everything else right of the contract: nothing here knows which
client it is looking at. Clients enter only as the ``bron`` breakdown column.

``pairs.py`` defines the single artefact every published number is derived
from. Read it before adding anything here.
"""
