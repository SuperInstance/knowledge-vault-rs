//! Regression tests for faults in 0.1.0.
#![allow(deprecated)]
use knowledge_vault::indexer::LegacyDocumentIndexer;
use knowledge_vault::*;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::Mutex;

fn vault(dir: &Path) -> KnowledgeVault {
    KnowledgeVault::open(&dir.join("v.db"), 8).unwrap()
}

#[tokio::test]
async fn a_changed_file_can_be_indexed_again() {
    let dir = tempfile::tempdir().unwrap();
    let (v, e) = (vault(dir.path()), PlaceholderEmbedder::new(8));
    let indexer = LegacyDocumentIndexer::new(&v, &e);
    let path = dir.path().join("a.txt");
    for text in ["first version", "second version"] {
        std::fs::write(&path, text).unwrap();
        indexer.index_file(&path).await.unwrap();
    }
    let docs = v.list_documents(10).unwrap();
    assert_eq!(docs.len(), 1);
    assert_eq!(
        v.get_chunks(&docs[0].id).unwrap()[0].content,
        "second version"
    );
    assert_eq!(v.stats().unwrap().chunk_count, 1);
}

fn options(size: u32, overlap: u32, min: u32) -> ChunkOptions {
    ChunkOptions {
        chunk_size: size,
        chunk_overlap: overlap,
        min_chunk_size: min,
        respect_sentences: true,
        respect_paragraphs: true,
    }
}

#[test]
fn the_short_tail_is_kept() {
    let text = format!("{}\n\nTHE END.", "word ".repeat(20));
    let chunks = Chunker::with_options(options(25, 0, 10))
        .chunk(&text)
        .unwrap();
    assert!(chunks.iter().any(|c| c.content.contains("THE END.")));
}

#[test]
fn chunks_do_not_grow_without_punctuation() {
    let text = vec!["word ".repeat(10); 30].join("\n\n");
    let chunks = Chunker::with_options(options(30, 5, 1))
        .chunk(&text)
        .unwrap();
    for c in &chunks {
        assert!(c.content.len() <= 120, "{}", c.content.len());
        let slice = &text[c.start_offset as usize..c.end_offset as usize];
        assert_eq!(slice, c.content);
    }
}

#[tokio::test]
async fn a_missing_model_is_an_error() {
    assert!(EmbeddingPipeline::new(Path::new("/nonexistent/model")).is_err());
}

#[tokio::test]
async fn shutdown_does_not_wait_out_its_timeout() {
    let dir = tempfile::tempdir().unwrap();
    let (indexer, handle) = DocumentIndexer::new(
        Arc::new(Mutex::new(vault(dir.path()))),
        Arc::new(Mutex::new(PlaceholderEmbedder::new(8))),
        IndexerConfig::default(),
    );
    let start = Instant::now();
    handle.shutdown().await;
    assert!(start.elapsed() < Duration::from_secs(2));
    drop(indexer);
}

#[tokio::test]
async fn a_wrong_sized_embedding_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let v = vault(dir.path());
    let id = v.add_document("a", "text", "text").unwrap();
    v.insert_chunk("c", &id, 0, "text", 0, 4, 1).unwrap();
    assert!(v.insert_embedding("c", &[1.0; 3]).is_err());
    assert!(v.insert_embedding("c", &[f32::NAN; 8]).is_err());
    assert!(v.search(&[1.0; 3], 5).is_err());
    // A changed document replaces the old one and its chunks.
    assert_eq!(v.add_document("a", "other", "text").unwrap(), id);
    assert!(v.get_chunks(&id).unwrap().is_empty());
}

#[test]
fn window_and_markdown_chunking_finish_on_odd_input() {
    use knowledge_vault::embeddings::DocType;
    let chunker = DocumentChunker {
        max_words: 2,
        overlap_words: 5,
    };
    let chunks = chunker.chunk("one, two, three.", DocType::Text);
    assert_eq!(chunks.last().unwrap().content, "two, three.");
    // Carriage returns before multi-byte text used to cut inside a character.
    let text = "é\r\né\r\n# head\r\nbody";
    let parts = DocumentChunker::default().chunk(text, DocType::Markdown);
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[1].content, "# head\r\nbody");
}
