"""DoWhy-GCM Structural Causal Model (SCM) Interface for Enterprise World Models (E4).

Integrates graphical Structural Causal Models (`dowhy.gcm.StructuralCausalModel`) to
mathematically distinguish between Rung-1 observational association ($P(Y \\mid X=x)$ via
`.predict()`) and Rung-2 causal intervention ($P(Y \\mid do(X=x))$ via
`.simulate_intervention()`), climbing Pearl's Causal Hierarchy.

Hosted in `ewm_engine.causal.gcm_engine` (re-exported via `ewm_engine.core.causal`) so
`ewm_engine.core` remains strictly free of global NumPy RNG calls (`ADR-005`/`ADR-012`),
and all DoWhy legacy RNG seeding is serialized with a lock and restored cleanly in `finally:`.
"""

from __future__ import annotations

import sqlite3
import threading
import time
import warnings
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Tuple, Union

import numpy as np

from ewm_engine.core.types import EngineError

if TYPE_CHECKING:
    import networkx as nx
    import pandas as pd

_LEGACY_RNG_LOCK = threading.Lock()


@contextmanager
def _scoped_legacy_rng_seed(seed: int) -> Iterator[None]:
    """Thread-safely seed NumPy's legacy RNG for DoWhy-GCM and restore prior state on exit."""
    with _LEGACY_RNG_LOCK:
        saved_state = np.random.get_state()
        np.random.seed(seed)
        try:
            yield
        finally:
            np.random.set_state(saved_state)


class CausalDAGValidationError(EngineError):
    """Raised when a provided causal graph fails strict DAG acyclicity or structural checks."""


class CausalMechanismError(EngineError):
    """Raised when causal mechanism assignment, fitting, or interventional sampling fails."""


def _import_networkx() -> Any:
    """Lazily import networkx to preserve zero-heavy-import startup contracts."""
    import networkx as nx

    return nx


def _import_pandas() -> Any:
    """Lazily import pandas to preserve minimal wheel startup contracts."""
    import pandas as pd

    return pd


def _import_dowhy_gcm() -> Any:
    """Lazily import dowhy.gcm with Python 3.12 SyntaxWarning suppression."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=SyntaxWarning, module=r"^dowhy(\.|$)")
        from dowhy import gcm

    gcm.config.disable_progress_bars()
    return gcm


def validate_strict_dag(dag: Any) -> Tuple[str, ...]:
    """Validate that `dag` is a non-empty `networkx.DiGraph` satisfying strict acyclicity."""
    nx = _import_networkx()
    if not isinstance(dag, nx.DiGraph):
        raise CausalDAGValidationError(
            f"Expected a networkx.DiGraph for SCM initialization, got {type(dag).__name__}."
        )
    if dag.number_of_nodes() == 0:
        raise CausalDAGValidationError("Causal DAG must contain at least one node.")

    self_loops = list(nx.selfloop_edges(dag))
    if self_loops:
        raise CausalDAGValidationError(
            f"Causal Graph violates DAG acyclicity due to self-loops: {self_loops}",
            details={"self_loops": self_loops},
        )

    if not nx.is_directed_acyclic_graph(dag):
        try:
            cycle = list(nx.find_cycle(dag, orientation="original"))
        except Exception:
            cycle = []
        raise CausalDAGValidationError(
            f"Causal Graph violates strict DAG acyclicity check (cycle detected: {cycle}).",
            details={"cycle": cycle},
        )

    return tuple(str(n) for n in nx.topological_sort(dag))


def load_ocel_historical_dataframe(
    sqlite_path: Union[str, Path],
    *,
    object_type_table: Optional[str] = None,
    event_type_table: Optional[str] = None,
    columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Extract historical numerical/tabular observations from an E2 OCEL 2.0 SQLite store."""
    db_path = Path(sqlite_path)
    if not db_path.exists():
        raise CausalMechanismError(f"OCEL 2.0 SQLite database not found at '{db_path}'.")

    pd_mod = _import_pandas()
    conn = sqlite3.connect(str(db_path))
    try:
        target_table = event_type_table or object_type_table
        if target_table is None:
            cursor = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND (name LIKE 'event_%' OR name LIKE 'object_%') "
                "AND name NOT IN ('event', 'object', 'event_map_type', 'object_map_type', "
                "'event_object', 'object_object') ORDER BY name ASC"
            )
            candidates = [row[0] for row in cursor.fetchall()]
            if not candidates:
                raise CausalMechanismError(
                    f"No typed attribute tables found in OCEL 2.0 database '{db_path}'."
                )
            target_table = candidates[0]

        safe_tbl = str(target_table).replace('"', '""')
        df: pd.DataFrame = pd_mod.read_sql_query(
            f'SELECT * FROM "{safe_tbl}"',  # nosec B608
            conn,
        )
        if columns is not None:
            missing = [c for c in columns if c not in df.columns]
            if missing:
                raise CausalMechanismError(
                    f"Columns {missing} not found in OCEL table '{target_table}' "
                    f"(available: {list(df.columns)})."
                )
            df = df[columns].copy()
        return df
    finally:
        conn.close()


class EngineCausalInterface:
    """DoWhy-GCM Structural Causal Model (SCM) Engine Interface (E4)."""

    def __init__(
        self,
        dag: nx.DiGraph,
        *,
        seed: int = 42,
    ) -> None:
        self._topological_nodes: Tuple[str, ...] = validate_strict_dag(dag)
        self._dag: nx.DiGraph = dag.copy()
        self._seed: int = int(seed)
        self._is_fitted: bool = False
        self._assigned_mechanisms: Dict[str, str] = {}
        self._training_data: Optional[pd.DataFrame] = None
        self._last_intervention_time_ms: float = 0.0

        gcm = _import_dowhy_gcm()
        self._scm: Any = gcm.StructuralCausalModel(self._dag)

    @property
    def dag(self) -> nx.DiGraph:
        """Return a defensive copy of the underlying `networkx.DiGraph`."""
        return self._dag.copy()

    @property
    def scm(self) -> Any:
        """Return the underlying `dowhy.gcm.StructuralCausalModel` instance."""
        return self._scm

    @property
    def topological_nodes(self) -> Tuple[str, ...]:
        """Return the DAG nodes in topological sort order."""
        return self._topological_nodes

    @property
    def assigned_mechanisms(self) -> Dict[str, str]:
        """Return a mapping of DAG node names to their assigned DoWhy-GCM mechanism descriptions."""
        return dict(self._assigned_mechanisms)

    @property
    def is_fitted(self) -> bool:
        """Return True if causal mechanisms have been assigned and fitted to historical data."""
        return self._is_fitted

    @property
    def last_intervention_time_ms(self) -> float:
        """Return the wall-clock execution time (in ms) of the most recent `simulate_intervention` call."""
        return self._last_intervention_time_ms

    def assign_mechanisms(
        self,
        data: Union[pd.DataFrame, str, Path],
        *,
        override_models: bool = True,
        fit: bool = True,
        ocel_table: Optional[str] = None,
        assignment_mode: Literal["auto", "linear"] = "auto",
    ) -> Dict[str, str]:
        """Assign and optionally fit causal mechanisms to the SCM using `dowhy.gcm`.

        Args:
            data: Historical `pandas.DataFrame` or path to an OCEL 2.0 SQLite database.
            override_models: Passed to `dowhy.gcm.auto.assign_causal_mechanisms` when
                `assignment_mode="auto"`.
            fit: Whether to fit assigned causal mechanisms immediately on `data`.
            ocel_table: Optional OCEL 2.0 event table filter when loading from SQLite.
            assignment_mode: `"auto"` (default) uses `dowhy.gcm.auto.assign_causal_mechanisms`;
                `"linear"` assigns `EmpiricalDistribution` to roots and linear
                `AdditiveNoiseModel` to child nodes for fast deterministic fitting.
        """
        self._topological_nodes = validate_strict_dag(self._dag)
        pd_mod = _import_pandas()

        if isinstance(data, (str, Path)):
            df = load_ocel_historical_dataframe(
                data,
                event_type_table=ocel_table,
                columns=list(self._topological_nodes),
            )
        elif isinstance(data, pd_mod.DataFrame):
            df = data.copy()
        else:
            raise CausalMechanismError(
                f"Expected pandas.DataFrame or OCEL SQLite path, got {type(data).__name__}."
            )

        missing_cols = [node for node in self._topological_nodes if node not in df.columns]
        if missing_cols:
            raise CausalMechanismError(
                f"Historical data is missing columns for DAG nodes: {missing_cols}."
            )
        if len(df) < 2:
            raise CausalMechanismError(
                "Historical dataset must contain at least 2 rows to assign and fit causal mechanisms."
            )

        gcm = _import_dowhy_gcm()
        with _scoped_legacy_rng_seed(self._seed):
            if assignment_mode == "linear":
                for node in self._topological_nodes:
                    if self._dag.in_degree(node) == 0:
                        self._scm.set_causal_mechanism(node, gcm.EmpiricalDistribution())
                    else:
                        self._scm.set_causal_mechanism(
                            node,
                            gcm.AdditiveNoiseModel(gcm.ml.create_linear_regressor()),
                        )
            elif assignment_mode == "auto":
                gcm.auto.assign_causal_mechanisms(
                    self._scm,
                    df,
                    override_models=override_models,
                )
            else:
                raise CausalMechanismError(
                    f"Unsupported assignment_mode {assignment_mode!r}; expected 'auto' or 'linear'."
                )
            if fit:
                gcm.fit(self._scm, df)
                self._is_fitted = True

        self._training_data = df
        self._assigned_mechanisms = {
            node: str(self._scm.causal_mechanism(node)) for node in self._topological_nodes
        }
        return dict(self._assigned_mechanisms)

    def predict(
        self,
        observed_data: Optional[pd.DataFrame] = None,
        *,
        n_samples: int = 100,
    ) -> pd.DataFrame:
        """Generate observational Rung-1 samples or forward predictions without graph surgery.

        Distinction from `.simulate_intervention()` (E4 Requirement 12):
        - `.predict()` operates on Rung 1 (Association / Observation): evaluates the natural
          observational graph without severing incoming parent edges.
        - `.simulate_intervention()` operates on Rung 2 (Intervention / Action): performs
          graph surgery via the do-operator, severing incoming edges into target nodes.
        """
        if not self._is_fitted:
            raise CausalMechanismError(
                "Causal mechanisms must be assigned and fitted via assign_mechanisms() before calling predict()."
            )

        gcm = _import_dowhy_gcm()
        with _scoped_legacy_rng_seed(self._seed):
            if observed_data is None:
                sampled: pd.DataFrame = gcm.draw_samples(self._scm, num_samples=int(n_samples))
                return sampled[list(self._topological_nodes)]

            result_df = observed_data.copy()
            for node in self._topological_nodes:
                if node in result_df.columns:
                    continue
                parents = list(self._dag.predecessors(node))
                if not parents:
                    drawn = gcm.draw_samples(self._scm, num_samples=len(result_df))
                    result_df[node] = drawn[node].to_numpy()
                else:
                    parent_matrix = result_df[parents].to_numpy()
                    mech = self._scm.causal_mechanism(node)
                    result_df[node] = np.asarray(mech.draw_samples(parent_matrix)).reshape(-1)
            return result_df[list(self._topological_nodes)]

    def simulate_intervention(
        self,
        target_node: Union[str, Mapping[str, Any]],
        value: Optional[Any] = None,
        n_samples: int = 1000,
    ) -> pd.DataFrame:
        """Simulate an atomic or multi-node causal intervention $do(V_s = v_s)$ via DoWhy-GCM.

        Distinction from `.predict()` (E4 Requirement 12):
        Unlike `.predict()` (observational Rung 1), `.simulate_intervention()` executes Pearl's
        do-operator (Rung 2) adhering to the Modularity Assumption: severing incoming edges into
        `target_node`, fixing its value with zero variance, leaving upstream ancestors invariant,
        and propagating causal effects strictly to downstream descendants.
        """
        if not self._is_fitted:
            raise CausalMechanismError(
                "Causal mechanisms must be assigned and fitted via assign_mechanisms() "
                "before calling simulate_intervention()."
            )
        if int(n_samples) < 1:
            raise CausalMechanismError(f"n_samples must be >= 1, got {n_samples}.")

        if isinstance(target_node, str):
            if value is None:
                raise CausalMechanismError(
                    f"Intervention value must be provided when target_node='{target_node}' is a string."
                )
            raw_interventions: Dict[str, Any] = {target_node: value}
        elif isinstance(target_node, Mapping):
            raw_interventions = dict(target_node)
        else:
            raise CausalMechanismError(
                f"target_node must be a node name (str) or mapping, got {type(target_node).__name__}."
            )

        if not raw_interventions:
            raise CausalMechanismError("At least one target_node intervention must be specified.")

        unknown_nodes = [n for n in raw_interventions if n not in self._dag.nodes]
        if unknown_nodes:
            raise CausalMechanismError(
                f"Cannot intervene on unknown node(s) {unknown_nodes} not present in DAG {list(self._topological_nodes)}."
            )

        gcm_interventions: Dict[str, Any] = {}
        for node_name, forced_val in raw_interventions.items():
            if callable(forced_val):
                gcm_interventions[node_name] = forced_val
            else:
                scalar_val = (
                    float(forced_val) if isinstance(forced_val, (int, float)) else forced_val
                )
                gcm_interventions[node_name] = lambda _x, _v=scalar_val: _v

        gcm = _import_dowhy_gcm()
        with _scoped_legacy_rng_seed(self._seed):
            t0 = time.perf_counter()
            samples_df: pd.DataFrame = gcm.interventional_samples(
                self._scm,
                gcm_interventions,
                num_samples_to_draw=int(n_samples),
            )
            self._last_intervention_time_ms = (time.perf_counter() - t0) * 1000.0

        for node_name, forced_val in raw_interventions.items():
            if not callable(forced_val) and isinstance(forced_val, (int, float)):
                samples_df[node_name] = float(forced_val)

        return samples_df[list(self._topological_nodes)]


__all__ = [
    "CausalDAGValidationError",
    "CausalMechanismError",
    "EngineCausalInterface",
    "load_ocel_historical_dataframe",
    "validate_strict_dag",
]
