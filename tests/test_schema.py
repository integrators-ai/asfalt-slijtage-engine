"""Self-checks for the client/model contract.

These are what make "add a client" a bounded job: they pin what an adapter has
to return, and they run without any of the 43 GB of real data.
"""

import numpy as np
import pandas as pd
import pytest

from roadwear.clients import CLIENTS, load_client
from roadwear.schema import (
    GEOMETRY_COL,
    ID_COL,
    MACRO_NUMERIC_COLS,
    SchemaError,
    validate_inspections,
    validate_reference,
)
from fixtures import make_tables


def test_fixture_tables_satisfy_the_contract():
    reference, inspections = make_tables()
    ref_report = validate_reference(reference)
    insp_report = validate_inspections(inspections)

    assert ref_report.n_rows == len(reference)
    assert ref_report.intensity_cols == ("intensity_p15", "intensity_p50", "intensity_p85")
    assert "rafeling" in insp_report.damage_kinds
    assert insp_report.n_rows == len(inspections)


def test_missing_column_is_named():
    reference, _ = make_tables()
    broken = reference.drop(columns=["ahn_diff"])
    with pytest.raises(SchemaError, match="ahn_diff"):
        validate_reference(broken)


@pytest.mark.parametrize("col", MACRO_NUMERIC_COLS)
def test_null_macro_factor_is_refused(col):
    """A NaN macro factor is a broken join, and must not reach a fit.

    Left through, it either crashes the forest or is silently absorbed by
    HistGradientBoosting — two different failures from one cause.
    """
    reference, _ = make_tables()
    reference.loc[reference.index[:3], col] = np.nan
    with pytest.raises(SchemaError, match=col):
        validate_reference(reference)


def test_duplicate_segment_ids_are_refused():
    """The province's old reference table had 49 228 of these.

    One row per segment-inspection read as an inference table means several
    predictions per wegvak, and the same segment on both sides of any split
    that is not grouped by id.
    """
    reference, _ = make_tables()
    doubled = pd.concat([reference, reference.iloc[:5]], ignore_index=True)
    with pytest.raises(SchemaError, match="duplicate"):
        validate_reference(doubled)


def test_inspection_predating_maintenance_is_refused():
    _, inspections = make_tables()
    inspections.loc[inspections.index[0], "age_months"] = -12
    with pytest.raises(SchemaError, match="negative"):
        validate_inspections(inspections)


def test_inspections_need_at_least_one_damage_kind():
    _, inspections = make_tables()
    stripped = inspections.drop(
        columns=[c for c in inspections.columns if c.startswith("score_")]
    )
    with pytest.raises(SchemaError, match="score_<kind>"):
        validate_inspections(stripped)


def test_reference_geometry_is_wkt_not_a_geometry_object():
    """Parquet cannot hold shapely objects; adapters must emit WKT strings."""
    reference, _ = make_tables()
    assert reference[GEOMETRY_COL].map(type).eq(str).all()


@pytest.mark.parametrize("slug", sorted(CLIENTS))
def test_every_registered_client_satisfies_the_adapter_interface(slug):
    """Catches a half-written adapter at import, not forty minutes into a join."""
    adapter = load_client(slug)
    assert adapter.SLUG == slug
    assert adapter.RAW and all(isinstance(v, str) for v in adapter.RAW.values())
    assert adapter.INTENSITY_SOURCES
    assert callable(adapter.build_tables)


@pytest.mark.parametrize("slug", sorted(CLIENTS))
def test_adapter_refuses_an_intensity_source_it_cannot_serve(slug, tmp_path):
    """The gemeente has no legacy coverage; asking for it must raise, not join empty."""
    adapter = load_client(slug)
    if set(adapter.INTENSITY_SOURCES) >= {"fileradar", "legacy"}:
        pytest.skip(f"{slug} accepts every source")
    with pytest.raises(ValueError, match="intensity source"):
        adapter.build_tables(tmp_path, tmp_path, "legacy")


def test_score_model_reexports_the_contract_names():
    """One definition of the column vocabulary, not six."""
    from roadwear import schema, score_model

    assert score_model.ID_COL is schema.ID_COL
    assert score_model.AGE_COL is schema.AGE_COL
    assert score_model.SCORE_COL is schema.SCORE_COL
    assert ID_COL == "wegvakonderdeel_bgt_guid"
