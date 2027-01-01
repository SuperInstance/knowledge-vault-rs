//! Document Chunker
//!
//! Splits documents into chunks suitable for embedding and retrieval.
//! Supports various chunking strategies.

use serde::{Deserialize, Serialize};
use tracing::{debug, instrument};

use crate::KnowledgeResult;

/// A chunk of text from a document
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Chunk {
    /// Chunk content
    pub content: String,
    /// Start offset in original document
    pub start_offset: u64,
    /// End offset in original document
    pub end_offset: u64,
    /// Estimated token count
    pub token_count: u32,
    /// Chunk index within document
    pub index: u32,
}

/// Chunking options
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkOptions {
    /// Target chunk size in tokens
    pub chunk_size: u32,
    /// Overlap between chunks in tokens
    pub chunk_overlap: u32,
    /// Minimum chunk size (don't create smaller chunks)
    pub min_chunk_size: u32,
    /// Respect sentence boundaries
    pub respect_sentences: bool,
    /// Respect paragraph boundaries
    pub respect_paragraphs: bool,
}

impl Default for ChunkOptions {
    fn default() -> Self {
        Self {
            chunk_size: 512,
            chunk_overlap: 50,
            min_chunk_size: 100,
            respect_sentences: true,
            respect_paragraphs: true,
        }
    }
}

/// Document chunker
pub struct Chunker {
    options: ChunkOptions,
}

impl Chunker {
    /// Create a new chunker with default options
    pub fn new() -> Self {
        Self {
            options: ChunkOptions::default(),
        }
    }

    /// Create a new chunker with custom options
    pub fn with_options(options: ChunkOptions) -> Self {
        Self { options }
    }

    pub(crate) fn options(&self) -> &ChunkOptions {
        &self.options
    }

    /// Chunk a document.
    ///
    /// Each chunk is an exact slice of `text` (trimmed), at most
    /// `chunk_size * 4` bytes (never less than 4), and together they cover all
    /// of it. A chunk ends at a paragraph, sentence or word boundary when there
    /// is one. `min_chunk_size` and the overlap are each at most half the size.
    #[instrument(skip(self, text))]
    pub fn chunk(&self, text: &str) -> KnowledgeResult<Vec<Chunk>> {
        debug!("Chunking {} characters", text.len());

        let max = (self.options.chunk_size.max(1) as usize).saturating_mul(4);
        let half = max / 2;
        let overlap = (self.options.chunk_overlap as usize)
            .saturating_mul(4)
            .min(half);
        let min = (self.options.min_chunk_size as usize)
            .saturating_mul(4)
            .min(half);

        let mut chunks = Vec::new();
        let mut start = 0;
        while start < text.len() {
            let end = self.cut(text, start, max, min.max(overlap));
            let slice = &text[start..end];
            let content = slice.trim();
            if !content.is_empty() {
                let offset = start + (slice.len() - slice.trim_start().len());
                chunks.push(Chunk {
                    content: content.to_string(),
                    start_offset: offset as u64,
                    end_offset: (offset + content.len()) as u64,
                    token_count: estimate_tokens(content),
                    index: chunks.len() as u32,
                });
            }
            if end == text.len() {
                break;
            }
            let back = next_boundary(text, end - overlap.min(end - start));
            // Begin the overlap at a word, and always move forward.
            let word = text[back..end]
                .find(char::is_whitespace)
                .map_or(back, |i| back + i);
            start = if overlap > 0 && word > start && word < end {
                word
            } else {
                end
            };
        }

        debug!("Created {} chunks", chunks.len());
        Ok(chunks)
    }

    /// Where the chunk that begins at `start` ends.
    fn cut(&self, text: &str, start: usize, max: usize, min: usize) -> usize {
        if text.len() - start <= max {
            return text.len();
        }
        let mut limit = start + max;
        while !text.is_char_boundary(limit) {
            limit -= 1;
        }
        if limit <= start {
            return next_boundary(text, start + max);
        }
        let window = &text[start..limit];
        let long_enough = |end: &usize| *end > min;
        let paragraph = || window.rfind("\n\n").map(|i| i + 2).filter(long_enough);
        let sentence = || {
            window
                .char_indices()
                .rev()
                .find(|&(i, c)| {
                    matches!(c, '.' | '!' | '?')
                        && text[start + i + 1..].starts_with(char::is_whitespace)
                })
                .map(|(i, _)| i + 1)
                .filter(long_enough)
        };
        let word = || window.rfind(char::is_whitespace).filter(long_enough);
        let found = self
            .options
            .respect_paragraphs
            .then(paragraph)
            .flatten()
            .or_else(|| self.options.respect_sentences.then(sentence).flatten())
            .or_else(word);
        found.map_or(limit, |end| start + end)
    }
}

impl Default for Chunker {
    fn default() -> Self {
        Self::new()
    }
}

/// The first character boundary at or after `at`.
fn next_boundary(text: &str, mut at: usize) -> usize {
    while at < text.len() && !text.is_char_boundary(at) {
        at += 1;
    }
    at.min(text.len())
}

/// Estimate token count (rough approximation: ~4 chars per token for English)
pub fn estimate_tokens(text: &str) -> u32 {
    let tokens = text.len() / 4;
    if tokens == 0 {
        return 1;
    }
    // Use saturating conversion to avoid overflow for very large strings
    u32::try_from(tokens).unwrap_or(u32::MAX)
}

/// Determine document type from file extension
pub fn detect_document_type(filename: &str) -> &'static str {
    let ext = std::path::Path::new(filename)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();

    match ext.as_str() {
        "md" | "markdown" => "markdown",
        "txt" => "text",
        "rs" => "rust",
        "py" => "python",
        "js" | "ts" => "javascript",
        "json" => "json",
        "yaml" | "yml" => "yaml",
        "toml" => "toml",
        "html" | "htm" => "html",
        "css" => "css",
        "sql" => "sql",
        "sh" | "bash" => "shell",
        _ => "unknown",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_estimate_tokens() {
        assert_eq!(estimate_tokens("hello world"), 2); // 11 chars / 4 ≈ 2
        assert_eq!(estimate_tokens(""), 1); // min 1
    }

    #[test]
    fn test_detect_document_type() {
        assert_eq!(detect_document_type("readme.md"), "markdown");
        assert_eq!(detect_document_type("main.rs"), "rust");
        assert_eq!(detect_document_type("script.py"), "python");
        assert_eq!(detect_document_type("unknown.xyz"), "unknown");
    }

    #[test]
    fn test_chunking() {
        let chunker = Chunker::new();
        let text = "This is the first paragraph.\n\nThis is the second paragraph.\n\nThis is the third paragraph.";

        let chunks = chunker.chunk(text).unwrap();
        assert!(!chunks.is_empty());

        // All text should be covered
        let total_content: String = chunks.iter().map(|c| c.content.as_str()).collect();
        assert!(total_content.contains("first"));
        assert!(total_content.contains("second"));
        assert!(total_content.contains("third"));
    }

    #[test]
    fn test_empty_text() {
        let chunker = Chunker::new();
        let chunks = chunker.chunk("").unwrap();
        assert!(chunks.is_empty());
    }

    #[test]
    fn test_small_text() {
        let chunker = Chunker::with_options(ChunkOptions {
            min_chunk_size: 5,
            ..Default::default()
        });

        let chunks = chunker.chunk("Hello world.").unwrap();
        // Should still create a chunk even if small
        assert!(!chunks.is_empty());
    }
}

#[cfg(test)]
mod coverage {
    use super::*;

    /// Random texts and options, checked byte by byte.
    #[test]
    fn every_character_is_in_some_chunk_and_none_is_too_long() {
        let mut seed = 3u64;
        let mut rand = move |n: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 33) % n
        };
        let pieces = ["a", "word", " ", ". ", "!", "\n\n", "é", "日本", "🦀", "\n"];
        for _ in 0..2000 {
            let text: String = (0..rand(80))
                .map(|_| pieces[rand(pieces.len() as u64) as usize])
                .collect();
            let options = ChunkOptions {
                chunk_size: rand(8) as u32,
                chunk_overlap: rand(12) as u32,
                min_chunk_size: rand(12) as u32,
                respect_sentences: rand(2) == 0,
                respect_paragraphs: rand(2) == 0,
            };
            let max = (options.chunk_size.max(1) * 4) as usize;
            let mut covered = vec![false; text.len()];
            for c in Chunker::with_options(options.clone()).chunk(&text).unwrap() {
                let range = c.start_offset as usize..c.end_offset as usize;
                assert_eq!(&text[range.clone()], c.content, "{text:?} {options:?}");
                assert!(c.content.len() <= max, "{text:?} {options:?}");
                covered[range].fill(true);
            }
            for (i, ch) in text.char_indices() {
                assert!(covered[i] || ch.is_whitespace(), "{i} {text:?} {options:?}");
            }
        }
    }
}
