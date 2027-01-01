//! # Knowledge Vault
//!
//! A local document store for retrieval: chunking ([`Chunker`]), SQLite storage
//! ([`KnowledgeVault`]), a background indexer ([`DocumentIndexer`]), a file
//! watcher ([`FileWatcher`]) and search ([`VectorSearch`], [`HybridSearch`]).
//!
//! No embedding model is included. Implement [`EmbeddingProvider`] with yours.
//! [`PlaceholderEmbedder`] makes vectors from a SHA-256 of the text, so only
//! equal texts match; [`LocalEmbedder::load`] always returns an error.
//!
//! Runnable versions of every stage are in `examples/`.

pub mod chunker;
pub mod embeddings;
pub mod indexer;
pub mod search;
pub mod vault;
pub mod watcher;

pub use chunker::{Chunk, ChunkOptions, Chunker};
pub use embeddings::{
    cosine_similarity, euclidean_distance, normalize_embedding, BatchOptions, ChunkMetadata,
    DocType, DocumentChunker, EmbeddingPipeline, EmbeddingProvider, LocalEmbedder,
    PlaceholderEmbedder,
};
pub use indexer::{DocumentIndexer, IndexCommand, IndexResult, IndexerConfig, IndexerHandle};
pub use search::{HybridSearch, SearchOptions, SearchResult, VectorSearch};
pub use vault::{ChunkRecord, ChunkResult, Document, KnowledgeVault, VaultStats};
pub use watcher::{FileChange, FileWatcher, WatchConfig};

/// Result type for knowledge operations
pub type KnowledgeResult<T> = std::result::Result<T, KnowledgeError>;

/// Knowledge error types
#[derive(Debug, thiserror::Error)]
pub enum KnowledgeError {
    #[error("Document not found: {0}")]
    NotFound(String),

    #[error("Invalid document format: {0}")]
    InvalidFormat(String),

    #[error("Embedding error: {0}")]
    EmbeddingError(String),

    #[error("Database error: {0}")]
    DatabaseError(String),

    #[error("IO error: {0}")]
    IoError(#[from] std::io::Error),

    #[error("SQLite error: {0}")]
    SqliteError(#[from] rusqlite::Error),

    #[error("Watch error: {0}")]
    WatchError(String),

    #[error("Internal error: {0}")]
    Internal(String),
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
