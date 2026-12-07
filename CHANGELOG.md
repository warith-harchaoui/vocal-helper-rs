# Changelog

All notable changes to `vocal-helper-rs` are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/), and the project adheres to
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.3.0] - 2026-12-07

### Added

- `stream_asr`: live transcription by Nemotron 3.5 ASR streaming, the Python
  twin's live default since 2026-11 (paired WER −0.031 [−0.051, −0.008] against
  the CTC head segment by segment, 24 files). `Listener` hears the whole stream
  and hands each diarized segment its words, keeping absolute time across
  decoder resets and filling lost frames with silence. Pure Rust, no native
  dependency, tested against the same fake engine as the Python twin.
- Feature `sherpa`: `stream_session::SherpaStream`, the engine for
  `stream_asr` through the `sherpa-onnx` crate 2.0.3 (Apache-2.0), pinned
  exactly like `ort`. `tests/parite_stream.rs` finds the same words and word
  starts as the Python twin on three languages, both on sherpa-onnx 2.0.3.
  Linked as a shared library: statically, its ONNX Runtime took over
  `OrtGetApiBase` and broke `ort` when `onnx` and `sherpa` were built together.
  No endpoint detection: each decoder reset loses the encoder cache, and the
  Python twin measured that it cost the whole gain of the continuous stream.

## [0.2.0] - 2026-11-05

The sessions choose their execution provider. Default behaviour changes: a
session used to open on ONNX Runtime's CPU default whatever was compiled in;
it now follows the caller, then `VOCAL_HELPER_PROVIDER`, then a measurement on
the device.

### Added

- Features `cuda`, `tensorrt`, `coreml`, `directml` and `openvino`, each
  implying `onnx` and mapped onto `ort`'s own. `cuda` and `tensorrt` use the
  CUDA 13 build of ONNX Runtime 1.31.0 that `ort` downloads (cuDNN 9,
  TensorRT 10, NVIDIA driver 580 or newer); there is no CUDA 12 build to
  download. The README's "Ubuntu + NVIDIA" section lists the libraries the
  providers look up, read with `ldd` in CI.
- `NemotronAsr::open_with(path, providers)` and
  `NemotronDiar::open_with(path, latency_s, providers)`, with `providers()`
  saying what each session kept. `open` keeps its signature.
- Order of authority, as in the Python twin: the `providers` argument, then
  `VOCAL_HELPER_PROVIDER` (one name or a comma-separated order, the twin's
  aliases), then, when more than one provider is compiled in, a measurement:
  5 s warm-up then 30 s of synthetic audio per provider, the fastest kept, the
  `Verdict` saved under the graph's digest in `$VOCAL_HELPER_RS_CACHE`
  (default `~/.cache/vocal-helper-rs`). With `onnx` alone nothing is measured.
- A provider that fails to register (no GPU, wrong CUDA, feature not compiled)
  is skipped with a warning on stderr; a session that cannot be committed on
  the providers kept is rebuilt on the CPU alone. Opening never fails for want
  of an accelerator. An unknown name in `VOCAL_HELPER_PROVIDER` is an error
  (`SessionError::Accel`, `DiarError::Accel`).
- `runtime::open_session` (feature `onnx`) and, in `accel`, the pure parts:
  `Provider::from_name` / `feature` / `is_compiled` / `compiled`,
  `requested_order`, `parse_order`, the `Registrar` trait with
  `register_in_order`, `measure`, `graph_digest`, `verdict_dir`,
  `load_verdict`, `save_verdict`, `PROBE_WARMUP`.
- `tests/onnx_accel.rs` with a one-node graph fixture: asking for CUDA on a
  machine without a GPU still opens a session that computes, and the fallback
  is reported. CI runs it in a second Ubuntu job built with
  `--features cuda,tensorrt` and `VH_EXPECT_NO_GPU=1`. No GPU inference has
  been run by this repository: no free runner has one.

- `tests/jumeau_ami.rs`, ignored by default: 20 one-minute AMI clips transcribed
  from Rust and compared with the Python twin's transcripts, kept in
  `tests/fixtures/ami_jumeau_int8.json` and written by
  `scripts/make_ami_jumeau.py`. Needs `VH_NEMOTRON_ASR_GRAPH` and
  `VH_AMI_SUBSET`.
- The agent skill `skills/vocal-helper-rs/` (Claude and OpenCode) with its
  trigger catalogue `TRIGGERS.md`. `tests/skill.rs` keeps them honest: the
  catalogue and its `references/triggers.md` mirror must stay identical, the
  `description` must fit the 1024-character cap and carry a SKIP clause.
- `scripts/install-hooks.sh`, which the pre-push hook already named: it points
  `core.hooksPath` at `.githooks/`.

### Changed

- `Verdict` gains `tried` (serde default: a 0.1 verdict still reads, and is
  remeasured) and `still_holds(digest, candidates)`.
- The crate description names transcription and the providers.
- The transcription figures are re-measured (2026-11-05, Apple M2 Max, int8):
  4.4 % WER from the Python twin over 20 min of AMI, not 0.86 % (that figure
  came from one minute). The gap is the int8 graph's noise floor, not the Rust
  host: the log-mel matches to 1.3e-6, the Python twin fed the Rust log-mel
  still disagrees on the same frames, and the Python twin against itself with
  graph optimizations off is 4.4 % apart too. RTF is 0.05 on CPU, against
  0.022 to 0.028 for the Python twin; the 0.15 of 0.1.0 was not reproduced.

## [0.1.0] - 2026-11-04

First release: the free local Nemotron paths of the Python `vocal-helper`,
end to end from Rust.

### Added

- **Streaming diarization with Nemotron 3** (`diar_session::NemotronDiar`,
  feature `onnx`): the file streams chunk by chunk through the ONNX graph while
  the speaker cache and FIFO are kept between steps. Per-frame probabilities
  match the Python twin to within 2e-6 on AMI (1.9e-6 over one minute,
  re-measured for this release), cache compression included.
  `examples/diarize.rs` diarizes a WAV.
- **Transcription with Nemotron 3.5** (`asr_session::NemotronAsr`, feature
  `onnx`): 30 s windows, greedy CTC, timed words, speaker and event tags. Text
  is within 0.86 % WER of the Python twin on the int8 graph.
  `examples/transcribe.rs` transcribes a WAV.
- The pure parts, all tested without a model and against fixtures generated by
  the Python twin: the log-mel front end (`mel`), the speaker-cache and FIFO
  bookkeeping (`cache`), the streaming schedule and its two ceilings
  (`schedule`, now read from the graph's metadata), per-frame probabilities to
  speech turns (`segments`), the NeMo ASR host (`asr`), and a reader for a
  graph's `metadata_props` that does not load its weights (`onnx_meta`).
- `accel`: the policy that picks an execution provider from timings taken on
  the device, keyed to a graph digest. It is not wired into the sessions yet:
  both open their graph on ONNX Runtime's CPU default.

### Notes

- Rust 1.82 without `onnx`; 1.92 with it, the floor of `ort` 2.0.0-rc.15.
  `ort` is pinned exactly, because its API changes between release candidates.
- The graphs are not shipped with the crate: callers pass their path.
