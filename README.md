# sec-training — cyber tiger-team training regimen machinery

Version-controlled training operations for the SEC tiger-team model (Qwen3.5-4B base),
created 2026-12-23 in response to the Helium colibri PROCESS review of
`docs/SEC_TRAINING_REGIMEN_2026-12-23.md` (review: `docs/SEC_TRAINING_REGIMEN_PROCESS_REVIEW_2026-12-23.md`
in the Nexusmill repo).

## Layout

- `spec/REGIMEN_SPEC.md` — State: hard constraints, dataset contract, training protocol, eval
  protocol, thresholds. `spec/amendments.md` — dated amendments (State changes; entries may be
  PROPOSED pending explicit owner approval). `spec/dataset_contract.json` — machine-readable
  contract. `spec/fidelity_text.txt` — held-out mixed-domain corpus for the export-fidelity gate.
- `configs/` — tracked copies of serving presets (e.g. `configs/models_dflash.ini`).
- `artifacts/` — the committed evidence: contract, decontamination, power-gate, template-mask,
  render-parity, export-fidelity, serving-gate, provenance and pre-train-gate reports.
- `scripts/` — the training/mix/ingest/convert scripts (moved out of untracked `E:\sec-training`).
- `manifests/` — dataset source manifests (ATT&CK, Nuclei, NVD, synthetic G/H) + generated
  dataset row manifests.
- `ops/` — the enforcers:
  - `registry.py` / `pre_train_gate.py` — append-only experiment registry + pre-train gate
    (deny an unseen/rejected tuple without a dated post-reject change spec).
  - `validate_dataset.py` — dataset contract validator (stratum shares vs eval weights, format
    coverage, holdout split present).
  - `decontaminate.py` — exact + n-gram/MinHash + identifier overlap vs dev AND test pools.
  - `provenance.py` — full 64-hex provenance envelope per run.
  - `bypasses.py` — bypass/override ledger (owner approval, reason, scope, expiry).
  - `check_template_masks.py` — chat-template masking verification artifact.
  - `render_parity.py` — transformers vs llama-server (jinja) prompt-render parity.
  - `export_fidelity.py` — merged_16bit -> bf16.gguf -> q8_0.gguf fidelity gate.
  - `serving_bench_gate.py` — serving gate under the exact models.ini preset (Q8+, speculative
    decoding configured, >=200 tok/s measured).
  - `make_dataset_manifest.py` — dataset manifest + per-row sha256 manifest generator.
  - `split_holdout.py` — deterministic per-stratum holdout split.
- `tests/` — unittest suites for the ops.

Data and model weights stay on `E:\sec-training` (datasets, adapters, merged checkpoints,
GGUF); only scripts, manifests, specs and reports live here. Every run must emit a provenance
envelope (full sha256) binding base -> dataset -> script+git sha -> hyperparams -> adapter ->
merged -> bf16 -> q8_0 -> models.ini stanza -> battery pool/config.
