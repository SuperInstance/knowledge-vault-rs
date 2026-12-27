# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-26

### Changed

- **Breaking:** `Document::indexed_at` and `Document::updated_at` are now
  `time::OffsetDateTime` instead of `chrono::DateTime<chrono::Utc>`. The
  `chrono` crate is unmaintained (RUSTSEC-2026-0543) and has no fixed
  release, so it was replaced rather than upgraded. Timestamps remain RFC 3339
  on the wire and in SQLite, so existing databases keep loading.
- Bumped `rusqlite` to 0.44 (`libsqlite3-sys` 0.41), which carries the
  SQLite fix for CVE-2026-119375 (RUSTSEC-2026-0459).
- `rust-version` is now 1.91, the real floor of the dependency graph
  (`notify-types` 2.3.1 requires rustc 1.91). The previous declaration of
  1.85 had been unreachable since 2026-09-29.

### Added

- Regression test covering RFC 3339 round-tripping and the legacy `chrono`
  `+00:00` timestamp format.

### Fixed

- Nightly clippy lints `new_instead_of_clear` and `unnecessary_to_owned` in
  `src/chunker.rs` and `src/watcher.rs`.
- Clippy lint `chunks_exact_to_as_chunks` in `src/vault.rs`.
- `deny.toml` allowed the wrong crates.io registry URL
  (`github.com/rust/crates.io-index` instead of
  `github.com/rust-lang/crates.io-index`), so every crate in the graph
  reported `source-not-allowed`.

[0.2.0]: https://github.com/SuperInstance/knowledge-vault-rs/releases/tag/v0.2.0

## [0.1.0] - 2026-12-24

### Added

- Initial crates.io release.
- `KnowledgeVault` — SQLite-backed document store with SHA256 deduplication.
- `EmbeddingProvider` async trait with `PlaceholderEmbedder` (deterministic
  SHA256-derived vectors, no model needed) and `LocalEmbedder` (BGE-Micro).
- `LegacyDocumentIndexer` — chunk, persist, embed pipeline.
- Cosine similarity + VSS-based vector search with automatic fallback.
- `FileWatcher` — automatic reindexing on file changes (notify).
- 34 unit tests, 1 compile doctest.
- Zero warnings under `cargo build` + `cargo clippy`.

### Removed

- Unused `anyhow` dependency (replaced by `thiserror` throughout).

[0.1.0]: https://github.com/SuperInstance/knowledge-vault-rs/releases/tag/v0.1.0
