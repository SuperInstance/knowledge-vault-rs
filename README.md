# knowledge-vault-rs

📚 **Local document store for RAG** | 🧩 **Chunking** | 🔍 **SQLite storage, cosine and keyword search**

[![crates.io](https://img.shields.io/crates/v/knowledge-vault)](https://crates.io/crates/knowledge-vault)
[![CI](https://img.shields.io/github/actions/workflow/status/SuperInstance/knowledge-vault-rs/ci.yml)](https://github.com/SuperInstance/knowledge-vault-rs/actions)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

knowledge-vault splits documents into chunks, stores them with their vectors in one SQLite file and ranks them.

**There is no embedding model in this crate.** You bring one by implementing `EmbeddingProvider`. The `PlaceholderEmbedder` makes vectors from a SHA-256 of the text: equal texts match, and nothing else means anything. With it, only keyword scores are useful. `LocalEmbedder::load` always returns an error.

## Install

```toml
[dependencies]
knowledge-vault = "0.2"
tokio = { version = "1", features = ["full"] }
```

## Quick Start

```rust,no_run
use knowledge_vault::indexer::LegacyDocumentIndexer;
use knowledge_vault::{HybridSearch, KnowledgeVault, PlaceholderEmbedder, SearchOptions};
use std::path::Path;

#[tokio::main]
#[allow(deprecated)]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let vault = KnowledgeVault::open(Path::new("knowledge.db"), 384)?;
    let embedder = PlaceholderEmbedder::new(384); // put your model here

    LegacyDocumentIndexer::new(&vault, &embedder)
        .index_file(Path::new("README.md"))
        .await?;

    // Keyword weight only, since placeholder vectors carry no meaning.
    let options = SearchOptions {
        threshold: -1.0,
        limit: 5,
        ..Default::default()
    };
    let results = HybridSearch::new(&vault, 0.0, 1.0)
        .search("search documents", &embedder, &options)
        .await?;
    for result in results {
        println!("Score: {:.2} | {}", result.score, result.document_title);
    }
    Ok(())
}
```

## What is here

| Part | What it does |
|------|--------------|
| `Chunker` | Exact slices of the text, cut at paragraphs, sentences or words; `chunk_size` is a maximum of about 4 bytes per token |
| `KnowledgeVault` | SQLite tables for documents, chunks and vectors; exact cosine search over every stored vector |
| `VectorSearch`, `HybridSearch` | Filters by type and id, threshold, keyword scoring |
| `DocumentIndexer` | Background task fed by a channel; a changed file replaces its document |
| `FileWatcher` | Queues changed files for the indexer |
| `DocumentChunker` | Code, Markdown and word-window chunking |

## Limits

- Search reads every vector. It is meant for small collections; no speed figures are claimed.
- A deleted file stays in the vault until you call `delete_document`.
- The indexer logs a failed command; it does not report it to the sender.
- `KnowledgeVault` is not `Sync`. Share it as `Arc<tokio::sync::Mutex<KnowledgeVault>>`.

## Background indexing

```rust,no_run
use knowledge_vault::{DocumentIndexer, IndexerConfig, KnowledgeVault, PlaceholderEmbedder};
use std::{path::Path, sync::Arc};
use tokio::sync::Mutex;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let vault = Arc::new(Mutex::new(KnowledgeVault::open(Path::new("kv.db"), 384)?));
    let embedder = Arc::new(Mutex::new(PlaceholderEmbedder::new(384)));
    let (indexer, handle) = DocumentIndexer::new(vault, embedder, IndexerConfig::default());
    indexer.index_file("README.md".into()).await?;
    handle.shutdown().await;
    Ok(())
}
```

## Examples

`cargo run --example basic` (also `chunking`, `embeddings`, `search`, `watcher`).

## License

MIT
