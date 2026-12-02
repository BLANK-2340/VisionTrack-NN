# Policy-aware folder inference

The folder-inference command applies a validation-fixed abstention policy to a
flat directory of P2/P5 PGM images. It records every file's top prediction,
probability, top-two confidence margin and accepted/abstained decision.

```bash
python -m vision_baseline.infer_folder model.vtnn images/ evaluation.json \
  --output folder-inference.json
```

`evaluation.json` may be the calibration report produced by
`python -m vision_baseline.evaluate`; the command reads its
`abstention_policy` record. A standalone policy record is also accepted. Policy
JSON rejects duplicate keys, non-finite values, inconsistent counts and files
larger than 64 KiB. Image paths are relative and deterministically sorted.

The command never fits or adjusts the threshold against the inference folder.
Coverage can therefore differ from validation coverage. The folder is unlabeled,
so the report cannot claim accuracy or selective risk. Confidence, margin and an
accepted decision are not guarantees of correctness.

## Atomic report publication

The CLI now serializes finite canonical JSON completely before opening an output
file, creates the parent directory if needed, and reuses the same-directory byte
publisher used for checkpoints and policy audits. It exclusively creates the
`<output>.tmp` sibling, flushes and file-syncs it, closes it, then replaces the
destination. Existing reports remain unchanged if inference, serialization,
sync or replacement fails. A pre-existing temporary entry (including a dangling
symbolic link) is rejected and preserved. Only a temporary file created by this
attempt is cleaned on failure. A success message is printed only after publication.

The report's schema-version 1 and canonical bytes are unchanged. Successful
invocations still overwrite the requested destination. The `infer_folder` API
still returns a dictionary without writing. The CLI's private `_write` injection
is for deterministic failure tests, not a new storage backend contract.

This relies on host filesystem replacement semantics. It adds no reader locking,
parent-directory fsync, multi-file transaction, authenticated provenance or
crash-durability guarantee, and makes no new accuracy or performance claim.
