# OCEL 2.0 Procure-to-Pay (P2P) Case Study & External Replication Kit

This tutorial demonstrates a complete **Apache-2.0, CPU-only** enterprise workflow combining:

1. **Native OCEL 2.0 Relational State Encoding (`ADR-055`)**: Encoding a five-object Procure-to-Pay process (`PurchaseRequisition`, `PurchaseOrder`, `GoodsReceipt`, `Invoice`, `Payment`) into SQLite with $N:M$ Event-to-Object (`E2O`) and Object-to-Object (`O2O`) relationships, verified against all **24 OCEL 2.0 structural constraints** with zero in-process AGPL dependencies.
2. **Canonical JSONOCEL 2.0 Export**: Emitting a portable `.jsonocel` artifact compatible with external OCEL 2.0 process-mining tools.
3. **DoWhy-GCM Interventional Evaluation (`EngineCausalInterface`)**: Fitting structural causal mechanisms directly from the OCEL 2.0 SQLite database on the directed acyclic graph:
   $$\text{approval\_delay\_hours} \longrightarrow \text{invoice\_cycle\_hours} \longrightarrow \text{late\_payment\_penalty\_usd}$$
   and evaluating the policy intervention $\text{do}(\text{approval\_delay\_hours} = 4.0)$ with exact zero variance on the intervened variable.

---

## 1. Run the Self-Contained Replication Kit

Execute the reference script [`examples/ocel2_p2p_case_study.py`](https://github.com/vfcarida/Enterprise-World-Model-Engine/blob/main/examples/ocel2_p2p_case_study.py):

```bash
python examples/ocel2_p2p_case_study.py --n-orders 120 --seed 42
```

To run the same verification against an external public **PADS / 4TU OCEL 2.0** SQLite log containing matching numerical columns, pass `--input-sqlite`:

```bash
python examples/ocel2_p2p_case_study.py --input-sqlite /path/to/ocel2-p2p.sqlite --seed 42
```

---

## 2. Automated Verification

The full end-to-end integration test lives in [`tests/integration/test_ocel2_p2p_case_study.py`](https://github.com/vfcarida/Enterprise-World-Model-Engine/blob/main/tests/integration/test_ocel2_p2p_case_study.py):

```bash
pytest tests/integration/test_ocel2_p2p_case_study.py -v
```

---

## 3. External Replication Status & Epistemic Scope

- **Current Status:** `EXTERNALLY_REPRODUCED = 0` (per [`docs/scientific/claim-evidence-matrix.md`](../scientific/claim-evidence-matrix.md)). Independent third-party researchers can run the command above, compare `replication_sha256` against the committed seed=42 digest, and submit a replication report via GitHub Issues/PRs.
- **Causal Assumption Reminder:** Interventional estimates hold strictly under the declared DAG and DoWhy-GCM modularity assumption; observational correlations outside the declared SCM do not imply real-world causation.
