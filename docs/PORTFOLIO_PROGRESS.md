# Portfolio continuity

## December 3, 2026 — strict checkpoint metadata parsing

Read current main 145ba66c6f8f2cae6c789b0298ae1ce4d19a6e8c, instructions,
files, recent commits and open PRs (none). Atomic folder publication is complete
and is not rebuilt. Targeted malformed-checkpoint tests failed against the old
loader: nine checksum-valid cases were accepted, including boolean/float version
values, duplicate keys and ignored unknown/nonfinite metadata.

Require the exact four version-1 fields and actual integer version, reject JSON
duplicate keys/nonfinite constants, and normalize JSON recursion errors to
ValueError. Retain existing shape/resource/checksum/numeric validation. Four new
test groups independently replace metadata and recompute a valid wire checksum;
cover type/schema/duplicate cases, construction isolation, and legal whitespace/
key-order compatibility across three model shapes. Verify exact parameters,
negative zero, predictions and canonical reserialization for valid inputs.

Original main.py, serializers, models, fixed evaluation protocols, recorded
results and public demos are unchanged. The stricter loader intentionally rejects
previously tolerated malformed metadata; no format-version bump or new wire
encoding. Hashes are not authentication, and this remains an educational bounded
loader, not a hostile-input sandbox. No new model-quality or performance result.

Before publication run full warning-strict suite, four saved-artifact validators,
syntax, clean committed-archive showcase, final diff and verify remote tree/bytes.
Actual publication and check results belong in automation continuity.
November remains 4/5 complete with December1 deadline missed; CUDA compilation,
device correctness/sanitizers/benchmarks remain pending actual compatible free
execution. December conformal showcase accepted December1, not a CUDA replacement.
Next inspect another real boundary issue or maintain accepted demos; no forced
quota commit or further December repository.

## December 2, 2026 — atomic folder-inference reports

Started from public main d18970ecaafde8e489ec30832e5e33211c4fde73, no open
PRs. Read latest continuity: checkpoint and policy-audit atomic publication
already complete, folder inference was the next unfinished milestone.

Route canonical finite JSON through the existing exclusive same-directory byte
publisher before printing success. Preserve report schema, inference math,
thresholds, default prediction path, checkpoint bytes, original main.py and all
recorded Fashion-MNIST artifacts. Add four CLI test groups: exact canonical bytes,
overwrite/new parent, replacement/fsync failures, regular/dangling-link temporary
collisions, invalid report/nonfinite serialization and no premature success.
Foreign entries and existing report bytes must remain unchanged on failure.

Before publication run full warning-strict tests, saved-result validation, syntax,
clean committed-archive showcase and final diff. Actual results and remote commit
are recorded in automation continuity after verification. No new model-quality
or benchmark measurements. File fsync is not parent-directory crash durability;
no locking, transaction or adversarial-directory guarantee is added.

November final December1 deadline missed: 4/5 bounded complete, CUDA compilation,
device correctness, device sanitizers and GPU measurements pending actual free
compatible hardware. December conformal public showcase accepted December1;
this maintenance does not replace the missing CUDA gate. Next maintain accepted
public demos and inspect actual robustness issues, without rebuilding completed
atomic publication or expanding auxiliary evidence tooling for quotas.

## November 12, 2026 — atomic policy-audit publication (Asia/Kolkata)

Started from public `main` at
`c04e9f083c4f4dd2fdc9a13ed85796ab9ee46285`, with no authorized commits today
and no open pull requests. Existing audit calculations, canonical JSON bytes,
schema version 2 and recorded model results remain unchanged.

### Completed

- Reused the checked same-directory atomic byte publisher for policy-audit JSON.
- Kept canonical report serialization byte-identical while rejecting non-finite
  output before publication.
- Added CLI-level replacement-failure and stale/concurrent temporary-collision
  coverage proving that an existing report remains unchanged and foreign
  temporary content is preserved.

### Validation and limitations

- The warning-strict suite, exact canonical bytes and clean committed-archive
  showcase must pass before publication.
- Atomic replacement relies on host filesystem semantics and does not provide
  reader locking or parent-directory `fsync`. This changes persistence safety
  only; it adds no model-quality, accuracy, latency or hardware claim.

### Next concrete milestone

Apply the same opt-in atomic publication contract to deterministic folder
inference JSON, preserving its schema and bytes with overwrite and failure tests.

## November 11, 2026 — atomic checkpoint publication (Asia/Kolkata)

Started from public `main` at
`045a34081eeffadbc1e676f5a4a1eb4df40298c9`, with no authorized commits today
and no open pull requests. Existing checkpoint bytes, model behavior, recorded
Fashion-MNIST results and report schemas remain unchanged.

### Completed

- Added an opt-in same-directory atomic byte publisher using exclusive temporary
  creation, flush, file `fsync` and `os.replace`.
- Added atomic TinyConvNet checkpoint persistence without changing canonical
  version-1 bytes or removing the established direct writer.
- Routed the runnable synthetic demo through atomic publication and covered
  exact bytes, overwrite, invalid-model failure, injected replacement failure,
  cleanup and stale/concurrent temporary collision behavior.

### Validation and limitations

- Atomic replacement relies on host filesystem semantics and does not provide
  reader locking or parent-directory `fsync`; it is not a transactional storage
  system or authenticity mechanism.
- This milestone changes persistence safety only. It adds no accuracy, latency,
  GPU, full-dataset or model-quality claim.

### Next concrete milestone

Reuse the checked atomic byte publisher for canonical JSON policy-audit output,
with CLI failure-injection coverage that preserves an existing report and no
changes to audit calculations or schemas.

## November 9, 2026 — source-bound policy audit (Asia/Kolkata)

Started from public `main` at
`79d1060283a68489f180d28e6f40b859f9f1e9af`, with no open pull requests and one
earlier substantive portfolio commit today. Existing model behavior, recorded
Fashion-MNIST results and default inference output remain unchanged.

### Completed

- Bound every labeled audit input to its relative path, target and SHA-256, then
  added canonical hashes for the ordered input manifest and frozen policy.
- Added a strict offline validator that accepts only bounded, duplicate-free,
  finite, canonical JSON and regenerates the full report from the exact
  checkpoint, policy, label mapping and image bytes.
- Added known-hash coverage and corruption tests for report, input and policy
  drift, plus source validation in the clean committed-archive workflow.

### Validation and limitations

- The full warning-strict suite, byte-repeatable audit generation and clean
  committed-archive verification are required before release.
- SHA-256 establishes deterministic content identity, not authenticated
  provenance. Selective-risk estimates remain descriptive and can be unstable
  on small per-class supports.

### Next concrete milestone

Rotate to `cpp-autograd-engine` and add opt-in atomic path-based checkpoint saves
with round-trip and failed-replacement safety tests while preserving the existing
stream formats and numeric compatibility.

## November 4, 2026 — labeled-folder policy audit (Asia/Kolkata)

Started from public `main` at
`ee537da8b0b4dfaa22e45d9d0d6ac307ca4d8f4b`, with no open pull requests and one
earlier substantive portfolio commit today. Existing folder-evaluation output,
checkpoints, recorded results and default inference remain unchanged.

### Completed

- Added a separate audit command for applying the frozen abstention policy to
  strict labeled class-directory datasets without refitting.
- Reports aggregate and per-class coverage, accepted errors and selective risk,
  retaining deterministic prediction-level evidence.
- Keeps zero-acceptance classes explicit with null risk rather than omitting them
  or assigning a misleading zero.
- Added exact known-result, zero-acceptance, invalid-policy and byte-repeatability
  tests plus clean-archive showcase integration.

### Validation and limitations

- The warning-strict suite and clean committed-archive verification are required
  before release.
- Per-class estimates are descriptive and can be unstable for small supports;
  the audit dataset must not be used to refit the threshold.

### Next concrete milestone

Rotate to `cuda-kernel-lab` and verify its committed benchmark evidence against
the current clean-checkout workflow. Keep CUDA/NVCC/GPU measurements pending
unless real compatible hardware is available.

## November 4, 2026 — policy-aware folder inference (Asia/Kolkata)

Started from public `main` at
`bbaa28e499fb839dccc5cf1ae8049c5e923c9d07`, with no open pull requests and no
earlier authorized portfolio commits today. Existing checkpoints, result
artifacts and default single-image inference remain unchanged.

### Completed

- Added deterministic flat-folder PGM inference that consumes the policy record
  embedded in the established calibration report and never refits on inference
  inputs.
- Records relative paths, top predictions, probabilities, confidence margins and
  accepted/abstained decisions plus aggregate coverage.
- Added strict bounded JSON policy loading with duplicate-key, non-finite,
  schema and internal-consistency validation.
- Added decision, ordering, wrapper-loading, malformed-input and byte-repeatable
  CLI tests plus clean-archive showcase integration.

### Validation and limitations

- The warning-strict suite and clean committed-archive verification are required
  before release.
- Inference folders are unlabeled, so reports do not claim accuracy or selective
  risk. Acceptance is not a correctness guarantee, and coverage may shift.

### Next concrete milestone

Add a deterministic labeled-folder policy audit that groups selective risk by
class and makes zero-acceptance classes explicit without changing existing
evaluation output.

## November 3, 2026 — validation-fixed abstention (Asia/Kolkata)

Started from public `main` at
`a42ec0bb0213adbc4d8a32fd8904ddd44917c27c`, with no open pull requests and two
earlier substantive portfolio commits today. The default inference path,
original `main.py`, model implementations and committed result artifacts remain
unchanged.

### Completed

- Added a frozen top-two-margin policy fitted only on validation probabilities,
  with deterministic boundary handling that retains all exact threshold ties.
- Added separate policy application and evaluation APIs reporting coverage,
  retained counts and selective risk without test-set refitting.
- Integrated the policy and its validation evidence into the deterministic
  calibration report under schema version 2, with focused separation, tie,
  empty-acceptance, serialization and invalid-input tests.

### Validation and limitations

- The warning-strict suite and clean committed-archive verification are required
  before release.
- Abstention does not guarantee correctness. Coverage and selective risk may
  shift under distribution change; the target coverage must be chosen before
  final-test inspection.

### Next concrete milestone

Add a small policy-aware folder inference command that records accepted and
abstained files while keeping the existing default single-image output stable.

## November 3, 2026 — deterministic ranked inference (Asia/Kolkata)

Started from public `main` at
`12674754043ee6e7b097a549078736b5f913be01`, with no open pull requests and one
earlier portfolio commit today in another authorized repository. The original
`main.py`, model implementations and recorded result artifacts remain unchanged.

### Completed

- Added validated top-k inference for probability matrices and `TinyConvNet`
  batches, with stable descending probability order and ascending class-index
  tie breaks.
- Added a top-two confidence margin independent of requested `k`, strict input
  guards and optional ranked CLI output while preserving the default output.
- Added known-order, exact-tie, boundary, malformed-input and model-integration
  tests plus focused API and interpretation documentation.

### Validation and limitations

- The full warning-strict suite, clean committed-archive verification, default
  inference compatibility and ranked CLI behavior are required before release.
- Confidence and margins are descriptive model outputs, not correctness
  guarantees; thresholds and temperature require validation-only selection.

### Next concrete milestone

Add an optional validation-fixed abstention policy with coverage and selective
risk reporting, reusing the established calibration report without changing
the existing default inference path.

For the concise runnable-project index, measured-result boundaries and current
limitations, see [SHOWCASE.md](SHOWCASE.md).

## October 23, 2026 — portable environment fingerprint (Asia/Kolkata)

Started from `a3fec62f486b9455d386848bc21a9117ab590286`, the second of
today's three planned portfolio commits, with no open pull requests. The original
`main.py`, model implementations and recorded result JSON remain unchanged.

### Completed

- Added a canonical JSON environment command covering Python, platform, NumPy,
  BLAS/LAPACK build identity, build compilers and NumPy SIMD capabilities.
- Explicitly omits timestamps, host/user identity, executable/build paths and
  arbitrary command strings so reports are portable and safe to retain.
- Supports NumPy 2 structured configuration and the older NumPy 1 `get_info`
  interface; clean-archive and CI checks compare two independently written files.

### Verification

- Python 3.12 / NumPy 2.3.5 passed all 49 warning-strict tests, including
  redaction and byte-repeatability checks.
- The environment command identified the current NumPy build as SciPy OpenBLAS
  0.3.30 without retaining its private build paths. Final committed-tree archive
  verification is run immediately before publication.

### Next concrete milestone

Rotate to `cuda-kernel-lab` for clean-checkout showcase verification around its
existing benchmark artifacts. Keep CUDA execution, NVCC and GPU performance
measurements pending until a real CUDA runtime is available.

## October 23, 2026 — committed-result validation (Asia/Kolkata)

Started from `31be8d192313c4bb9968401e7cbf2126b1e69fa8`, the first of
today's three planned portfolio commits, with no open pull requests. The original
`main.py`, model implementations and recorded result JSON remain unchanged.

### Completed

- Added a dependency-free validator for all four committed Fashion-MNIST result
  artifacts, with bounded strict JSON parsing and duplicate/non-finite rejection.
- Recomputes confusion totals, accuracy, aggregate sample statistics, calibration
  regression counts, paired pooling deltas and exact parameter budgets.
- Proves cross-file provenance: the control matches its source report, the first
  spatial run matches the comparison, and the grid arm exactly embeds the prior
  multi-seed artifact.
- Added CLI, clean-archive and CI integration plus mutation tests for manifest,
  aggregate, confusion, paired-delta and duplicate-key corruption.

### Verification

- Python 3.12 / NumPy 2.3.5 passed all 46 tests with warnings promoted to
  errors, including four new mutation-focused artifact tests.
- The validator accepted all four committed artifacts, three spatial runs and
  six pooling-comparison runs under the shared recorded manifest SHA-256.
- Bytecode compilation and diff checks passed. Final committed-tree archive
  verification is run immediately before publication.

### Next concrete milestone

Record a portable Python/NumPy/BLAS environment fingerprint for future reports.
Keep a full official Fashion-MNIST run pending until a fixed protocol and enough
CPU time are available; do not tune against the repeatedly used subset.

## October 23, 2026 — showcase verification (Asia/Kolkata)

Started from `344498caba8ca377fa90d6b2fe3b367316a84275` with no open
pull requests and no commits yet today across the accessible allowlisted
repositories. The original `main.py`, prior models, reports and result artifacts
remain unchanged.

### Completed

- Added a committed-tree verifier that exports `HEAD` before running the complete
  suite, compilation, checkpointed demo, PGM inference and byte-repeatable
  calibrated evaluation.
- Added a concise showcase index of setup commands, runnable targets, evidence,
  recorded results and explicit interpretation limits.
- Clearly separates the synthetic regression evidence and measured official
  1,000/500/500 Fashion-MNIST subset results from a full-dataset benchmark claim.

### Verification

- Python 3.12 / NumPy 2.3.5 passed all 42 tests with warnings promoted to
  errors, plus bytecode compilation.
- The checkpointed synthetic demo and included PGM inference path passed; the
  image was classified as class 0 (`vertical`).
- Two calibrated-evaluation runs produced byte-identical JSON. Final
  committed-tree archive verification is run immediately before publication.

### Next concrete milestone

Add schema and cross-artifact consistency validation for committed result JSON,
then consider a separately fixed full official Fashion-MNIST protocol only if
available CPU time permits. Do not tune against the repeatedly used test subset.

## October 19, 2026 — matched-budget continuation (Asia/Kolkata)

Started from main `1d8fbea8ac6a192ea3beadce397993d6b76f32d8`. One
portfolio commit was already present in today's Kolkata window; no open PRs
were present. The original `main.py`, prior implementations and results remain
unchanged.

### Completed

- Added an exactly matched-total-parameter comparison using the established CNN:
  8 channels with 4×4 grid pooling versus 68 channels with global pooling, both
  1,370 active trainable parameters.
- Added architecture-budget derivation, paired seed differences, complete per-arm
  reports and guards against mismatched protocols, manifests, seeds and budgets.
- Added four tests for actual parameter counts, independent global-pooling
  equivalence in forward/gradient calculations, known paired statistics, rejected
  comparisons and two-run fixture CLI byte reproducibility.
- Explicitly documented width/capacity allocation and compute confounders: this
  is not a pure pooling-only causal ablation.

### Verification

- All 42 tests passed under Python 3.12.14 / NumPy 2.3.5 with warnings treated as
  errors. Bytecode compilation and diff checks passed.
- Official data passed upstream MD5 checks and rebuilt the exact previous
  1,000/500/500 manifest. All six prescribed model/seed runs completed.
- At 1,370 parameters per model, mean accuracy was 72.67% (grid) versus 36.00%
  (global); mean paired difference was 36.67 percentage points with sample
  standard deviation 1.29 points. This is a matched-budget comparison, not a
  pooling-only causal claim or independently held-out benchmark result.
- The grid arm exactly reproduced the earlier committed multi-seed report.
  Final-source reconstruction, all six budgets and all confusion totals passed.
  All per-arm reports and calibration regressions are preserved in the result.
- Original training/checkpoint/inference smoke checks passed. The full official
  comparison was run once; only fixture comparisons were independently repeated.
  GitHub Actions results require separate confirmation.

### Next concrete milestone

Rotate to `cuda-kernel-lab` for robustness/reproducibility checks around the
existing CPU benchmark report and available compiler paths. Keep actual GPU,
NVCC and compute-sanitizer measurements pending if the required runtime is absent.

## October 19, 2026 (Asia/Kolkata)

Started from `65c8b6f62415343cbdd564060270dd84f5692b83`, with no open PRs
and no commits yet in today's Kolkata date window across the six accessible
allowlisted repositories. Preserved the original `main.py` and all previous work.

### Completed

- Added a fixed-protocol multi-seed runner around the established spatial CNN,
  retaining every seed's complete report and validation-only calibration.
- Added min/max/mean/sample-standard-deviation summaries for accuracy, F1, NLL
  and ECE, plus paired calibration changes and explicit regression counts.
- Added distinct-seed, identical-protocol and manifest-mutation guards; synthetic
  source manifests remain explicitly distinguished from official files.
- Added five tests for independent known statistics, rejected plans and mismatched
  runs, manifest changes, and repeated real fixture training/CLI artifact bytes.

### Verification

- Python 3.12.14 / NumPy 2.3.5 passed all 38 tests with warnings as errors and
  bytecode compilation. No full-data or GPU result is implied by these tests.
- Official files passed all four MD5 checks; the rebuilt 1,000/500/500 manifest
  exactly matched the earlier comparison's SHA-256.
- Seeds 20261014/15/16 yielded 72.0%, 72.6% and 73.4% test accuracy; mean
  72.67%, sample standard deviation 0.70 percentage points. Mean macro F1 was
  0.723750. Full per-seed reports and aggregation are retained in the result JSON.
- Temperature calibration increased test NLL in two runs and ECE in two runs;
  these regressions are explicitly preserved, not filtered out.
- Two independent full official-data suites produced byte-identical JSON.
  Artifact consistency checks, original train-save-infer smoke checks and
  `git diff --check` passed. Remote CI results require separate confirmation.

### Next concrete milestone

Add a parameter-matched pooling comparison under the same fixed manifest and
prespecified training/seed protocol. Keep architecture capacity differences and
calibration regressions explicit; do not tune against test results.

## October 7, 2026 (Asia/Kolkata)

Source of truth before this session: `main` at
`1a66a6beef5381f9cd17aae4525442c27bffad2a`. No open pull requests or
October 7 commits existed in the authorized repositories when inspected.

### Completed

- Added a deterministic, versioned, checksum-protected TinyConvNet checkpoint
  format with path and bytes APIs, exact array restoration and no pickle.
- Added strict architecture, shape, finiteness, payload, checksum and resource
  validation, including overflow-safe handling of untrusted shape metadata.
- Added P2/P5 PGM parsing for 8-bit and 16-bit images, plus a command-line
  checkpoint-to-image inference path and original 12x12 demo image.
- Extended the training demo with optional checkpoint output.
- Added six persistence/inference tests alongside the four existing baseline
  tests, and expanded architecture, limitations and reproducibility documentation.
- Preserved the repository's original `main.py` and all pre-delegation files.

### Actual verification

- `python -m unittest discover -s tests -v`: all 10 tests passed under Python
  3.12.14 and NumPy 2.3.5.
- `python -m vision_baseline.demo`: reproduced loss `1.108148 -> 0.011034`
  and train/test accuracy `1.0000` on the narrow synthetic orientation task.
- Train-save-infer pipeline produced a checkpoint and classified
  `examples/vertical_12x12.pgm` as class 0 (`vertical`).
- No real-world dataset result or GPU measurement is claimed.

### Next concrete milestone

Rotate to `cuda-kernel-lab` for CPU-oracle matrix-multiplication boundary tests
and a bounds-safe tiled CUDA kernel/benchmark. Keep NVCC, compute-sanitizer and GPU
performance validation explicitly pending until actual GPU access is available.
After that, add a small attributed public-data baseline to this vision project.

## October 12, 2026 (Asia/Kolkata)

### Completed

- Added stable probability prediction, deterministic scalar temperature fitting,
  NLL, multiclass Brier score, equal-width ECE reliability bins, and selective
  risk/coverage evaluation.
- Added independent calibration/test corruptions and a canonical JSON artifact
  containing the full reproducibility protocol and seeds.
- Added six evaluation tests, invalid-input coverage, two-run artifact comparison
  in CI, and a measured-results document.
- Preserved the original `main.py` and all pre-delegation files.

### Actual local verification

- Python 3.12.14 and NumPy 2.3.5 passed all 16 tests and bytecode compilation.
- Two CLI runs produced identical JSON; calibrated corrupted-test NLL was
  `0.057906`, Brier score `0.035628`, ECE `0.031575`, and accuracy `0.977778`.
- These are controlled synthetic-corruption results, not real-world performance.

### Next concrete milestone

Add reproducible CPU benchmark JSON and cross-kernel metadata to
`cuda-kernel-lab`, while keeping GPU measurements explicitly pending until a
real CUDA runtime is available.

## October 13, 2026 (Asia/Kolkata)

### Completed

- Added a deterministic image-folder evaluator for saved TinyConvNet checkpoints
  and strict class-directory PGM datasets.
- Added checkpoint identity, sorted relative sample paths, a true-row/predicted-
  column confusion matrix, accuracy, and macro/per-class precision, recall and F1
  to a canonical JSON artifact.
- Rejects ambiguous labels, missing or unknown classes, symlinks, nested content,
  non-PGM files, empty classes and invalid inference temperatures.
- Added four focused tests covering exact metrics, deterministic CLI bytes,
  portable paths and invalid layouts, while preserving the original `main.py`.

### Verification scope

- Full unit-test, bytecode and CLI checks are run
  before publishing; the resulting exact counts belong in the commit report.
- No external dataset accuracy, GPU result or production robustness is claimed.

### Next concrete milestone

Add a small attributed public-data adapter with an explicit preprocessing and
split manifest, while keeping the synthetic and user-folder results clearly
separated.

## October 14, 2026 (Asia/Kolkata)

### Completed

- Added an original dependency-light Fashion-MNIST IDX/gzip adapter with strict
  magic, shape, count, label, payload and resource-limit validation.
- Added upstream MD5 enforcement, recorded SHA-256 source identities and
  re-verification when materializing a split.
- Added deterministic, class-balanced train/validation/test manifests with exact
  sorted indices and explicit preprocessing; validation never consumes the
  official test source.
- Added five synthetic-fixture tests and attribution, license, usage and
  limitation documentation without redistributing dataset files.
- Preserved the repository's original `main.py` and prior task-owned features.

### Actual verification

- All 25 tests passed with warnings promoted to errors; bytecode compilation
  also passed.
- The upstream repository's four official files passed every published MD5
  check and produced a canonical 105,526-byte manifest.
- Materialized train/validation/test arrays had shapes `(5000, 28, 28)`,
  `(1000, 28, 28)` and `(1000, 28, 28)`, with all ten labels represented.
- No Fashion-MNIST model accuracy is claimed by this data-adapter milestone.

### Next concrete milestone

Run a controlled Fashion-MNIST subset experiment with a fixed training protocol,
then report accuracy, confusion and calibration artifacts separately from the
synthetic orientation benchmark.

### Controlled experiment completed

- Added a deterministic train/validation/test runner, optional checkpoint output,
  canonical report, confusion matrix and per-class/macro metrics.
- Ran one fixed 330-parameter TinyConvNet protocol on official, balanced
  1,000/500/500 subsets. Test accuracy was `0.288000`, macro F1 `0.272427`,
  calibrated NLL `1.858109` and 10-bin ECE `0.057498`.
- Added four focused tests covering matrix orientation, split accounting,
  deterministic report/checkpoint bytes and invalid hyperparameters.
- Recorded the weak result explicitly: global average pooling loses spatial
  layout, so this is an educational baseline rather than a competitive claim.

### Next concrete milestone

Add a spatially preserving model variant and compare it using the same manifest
and evaluation protocol. Keep the existing low-capacity result as the honest
control rather than replacing it.

### Spatial comparison completed

- Added a deterministic `conv3x3 -> ReLU -> 4x4 grid average pool -> linear`
  variant with explicit backpropagation and central finite-difference checks.
- On the identical official 1,000/500/500 manifest, test accuracy increased
  from `0.288000` to `0.720000` and macro F1 from `0.272427` to `0.721262`.
- Two complete real-data runs produced byte-identical JSON reports. The recorded
  calibration result includes the slight ECE regression after temperature fitting.
- Added a machine-readable comparison, exact manifest identity, confusion matrix,
  reproducibility notes and limitations. The original control remains unchanged.

### Next concrete milestone

Rotate to another project track. When returning to vision, add multi-seed
evaluation and a parameter-matched pooling ablation before expanding model depth.


