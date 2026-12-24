# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
