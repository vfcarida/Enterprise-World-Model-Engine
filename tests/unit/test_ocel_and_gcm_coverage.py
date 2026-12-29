"""Unit tests covering native OCEL 2.0 interop (ADR-055) and scoped DoWhy-GCM RNG (T-02)."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from ewm_engine.causal.gcm_engine import (
    CausalDAGValidationError,
    CausalMechanismError,
    EngineCausalInterface,
    _scoped_legacy_rng_seed,
    load_ocel_historical_dataframe,
    validate_strict_dag,
)
from ewm_engine.core.boundary import validate_numeric_array_boundary
from ewm_engine.core.ocel import (
    OcelEventRecord,
    OcelLogData,
    OcelObjectRelation,
    OcelObjectTarget,
    StateEncoder,
    StateEncodingError,
    export_to_ocel_json,
    export_to_ocel_xml,
    read_ocel2_json,
    read_ocel2_sqlite,
    validate_ocel2_json,
    validate_ocel2_sqlite,
)


@pytest.mark.unit
def test_native_ocel2_full_pipeline_and_negative_constraint_checks(tmp_path: Path) -> None:
    """Verify native Apache-2.0 OCEL 2.0 validation, DataFrames, extended table, JSON/XML, and guards."""
    db_path = tmp_path / "unit_ocel.sqlite"
    json_path = tmp_path / "unit_ocel.jsonocel"
    xml_path = tmp_path / "unit_ocel.xmlocel"

    with StateEncoder(db_path) as encoder:
        encoder.encode_event(
            OcelEventRecord(
                event_id="e1",
                event_type="ApproveOrder",
                timestamp="2026-12-29T10:00:00.123456Z",
                objects=(
                    OcelObjectTarget(
                        object_id="u1",
                        object_type="User",
                        qualifier="approver",
                        attributes={"active": True, "level": 3, "score": 9.5},
                    ),
                    OcelObjectTarget(
                        object_id="o1",
                        object_type="Order",
                        qualifier="subject",
                        attributes={"total": 250.0, "currency": "USD"},
                    ),
                ),
                attributes={"approved": True, "retries": 1, "fee": 2.5, "note": "ok"},
                object_relations=(
                    OcelObjectRelation(source_id="u1", target_id="o1", qualifier="approves"),
                ),
            )
        )
        sat, unsat = encoder.validate_schema()
        assert len(sat) == 24
        assert unsat == []

        with pytest.raises(StateEncodingError, match="positive"):
            encoder.export_to_ocel_json(json_path, max_payload_bytes=0)
        with pytest.raises(StateEncodingError, match="positive"):
            encoder.export_to_ocel_xml(xml_path, max_payload_bytes=0)
        with pytest.raises(StateEncodingError, match="max_payload_bytes"):
            encoder.export_to_ocel_xml(xml_path, max_payload_bytes=16)

        export_to_ocel_json(encoder, json_path)
        export_to_ocel_xml(encoder, xml_path)

    assert validate_ocel2_json(json_path) is True
    assert xml_path.exists()
    assert "pm4py" not in sys.modules

    ocel_sql = read_ocel2_sqlite(db_path, validate=True)
    assert isinstance(ocel_sql, OcelLogData)
    assert len(ocel_sql.events) == 1
    assert len(ocel_sql.objects) == 2
    assert len(ocel_sql.relations) == 2
    assert len(ocel_sql.o2o) == 1
    ext = ocel_sql.get_extended_table()
    assert isinstance(ext, pd.DataFrame)
    assert "ocel:type:Order" in ext.columns

    ocel_json = read_ocel2_json(json_path, validate=True)
    assert len(ocel_json.events) == 1
    assert len(ocel_json.objects) == 2

    # Error branches: missing paths & corrupted SQLite DB failing constraints
    with pytest.raises(StateEncodingError, match="does not exist"):
        validate_ocel2_sqlite(tmp_path / "missing.sqlite")
    with pytest.raises(StateEncodingError, match="not found"):
        read_ocel2_sqlite(tmp_path / "missing.sqlite")
    with pytest.raises(StateEncodingError, match="not found"):
        read_ocel2_json(tmp_path / "missing.jsonocel")
    with pytest.raises(StateEncodingError, match="not found"):
        validate_ocel2_json(tmp_path / "missing.jsonocel")

    bad_db = tmp_path / "corrupt.sqlite"
    conn = sqlite3.connect(str(bad_db))
    conn.execute("CREATE TABLE dummy (id TEXT);")
    conn.commit()
    conn.close()
    bad_sat, bad_unsat = validate_ocel2_sqlite(bad_db)
    assert len(bad_sat) < 24
    assert len(bad_unsat) > 0
    with pytest.raises(StateEncodingError, match="validation failed"):
        read_ocel2_sqlite(bad_db, validate=True)

    # Custom schema_path check
    schema_copy = tmp_path / "custom_schema.json"
    schema_copy.write_text(json.dumps({"type": "object"}), encoding="utf-8")
    assert validate_ocel2_json(json_path, schema_path=schema_copy) is True


@pytest.mark.unit
def test_gcm_engine_dag_guards_and_scoped_rng_isolation(tmp_path: Path) -> None:
    """Verify DAG validation guards, OCEL dataframe error paths, and zero global RNG leakage."""
    with pytest.raises(CausalDAGValidationError, match=r"networkx\.DiGraph"):
        validate_strict_dag({"a": ["b"]})

    with pytest.raises(CausalDAGValidationError, match="at least one node"):
        validate_strict_dag(nx.DiGraph())

    self_loop = nx.DiGraph([("A", "A")])
    with pytest.raises(CausalDAGValidationError, match="self-loops"):
        validate_strict_dag(self_loop)

    cyclic = nx.DiGraph([("A", "B"), ("B", "A")])
    with pytest.raises(CausalDAGValidationError, match="cycle"):
        validate_strict_dag(cyclic)

    with pytest.raises(CausalMechanismError, match="not found"):
        load_ocel_historical_dataframe(tmp_path / "missing.sqlite")

    # Verify _scoped_legacy_rng_seed restores external np.random state identically
    np.random.seed(999)
    expected_next = np.random.random()
    np.random.seed(999)
    with _scoped_legacy_rng_seed(42):
        _ = np.random.random()
    actual_next = np.random.random()
    assert actual_next == expected_next

    # Unfitted EngineCausalInterface guards
    dag = nx.DiGraph([("X", "Y")])
    iface = EngineCausalInterface(dag, seed=7)
    assert iface.topological_nodes == ("X", "Y")
    assert iface.is_fitted is False
    assert iface.assigned_mechanisms == {}
    assert iface.last_intervention_time_ms == 0.0
    assert list(iface.dag.nodes) == ["X", "Y"]
    assert iface.scm is not None

    with pytest.raises(CausalMechanismError, match="before calling predict"):
        iface.predict()
    with pytest.raises(CausalMechanismError, match="before calling simulate_intervention"):
        iface.simulate_intervention("X", 1.0)
    with pytest.raises(CausalMechanismError, match=r"Expected pandas\.DataFrame"):
        iface.assign_mechanisms(12345)
    with pytest.raises(CausalMechanismError, match="missing columns"):
        iface.assign_mechanisms(pd.DataFrame({"X": [1.0, 2.0]}))
    with pytest.raises(CausalMechanismError, match="at least 2 rows"):
        iface.assign_mechanisms(pd.DataFrame({"X": [1.0], "Y": [2.0]}))


@pytest.mark.unit
def test_numeric_array_boundary_validation() -> None:
    """Cover core/boundary.py vectorized boundary validation branches."""
    valid = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    assert validate_numeric_array_boundary(valid, expected_ndim=1) is valid

    with pytest.raises(TypeError, match=r"numpy\.ndarray"):
        validate_numeric_array_boundary([1.0, 2.0])
    with pytest.raises(ValueError, match="ndim=2"):
        validate_numeric_array_boundary(valid, expected_ndim=2)
    with pytest.raises(TypeError, match="numeric dtype"):
        validate_numeric_array_boundary(np.array(["a", "b"]))
    with pytest.raises(ValueError, match="NaN"):
        validate_numeric_array_boundary(np.array([1.0, float("nan")]))
    with pytest.raises(ValueError, match="infinite"):
        validate_numeric_array_boundary(np.array([1.0, float("inf")]))
    assert validate_numeric_array_boundary(
        np.array([1.0, float("nan"), float("inf")]), allow_nan=True, allow_inf=True
    ).shape == (3,)
