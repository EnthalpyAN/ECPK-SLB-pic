"""
Semantic text chunking module for RAG system.
Splits markdown documents into semantically meaningful chunks.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional, Tuple

from RAG_main.runtime_settings import ChunkingSettings, get_chunking_settings


class TextChunker:
    """Split text into semantic chunks with overlap."""
    
    def __init__(
        self,
        chunk_size_tokens: Optional[int] = None,
        chunk_overlap_ratio: Optional[float] = None,
        tokenizer: Optional[object] = None,
    ):
        """
        Args:
            chunk_size_tokens: target chunk length in tokens (tokenizer-based if available)
            chunk_overlap_ratio: overlap ratio between chunks (e.g. 0.25)
            tokenizer: a HuggingFace tokenizer-like object with encode()/decode()
        """
        s = get_chunking_settings()
        if chunk_size_tokens is not None:
            s.chunk_size_tokens = int(chunk_size_tokens)
        if chunk_overlap_ratio is not None:
            s.chunk_overlap_ratio = float(chunk_overlap_ratio)
        s = s.normalized()

        self.settings = s
        self.chunk_size_tokens = s.chunk_size_tokens
        self.chunk_overlap_tokens = s.chunk_overlap_tokens
        self._tokenizer = tokenizer  # best-effort; may be None
    
    def _has_tokenizer(self) -> bool:
        return self._tokenizer is not None and hasattr(self._tokenizer, "encode") and hasattr(self._tokenizer, "decode")

    def _encode(self, text: str) -> List[int]:
        if not text:
            return []
        if self._has_tokenizer():
            return list(self._tokenizer.encode(text, add_special_tokens=False))
        # Fallback: approximate tokenization (CJK chars + words + punctuation)
        cjk = re.findall(r"[\u4e00-\u9fff]", text)
        words = re.findall(r"[A-Za-z0-9]+", text)
        punct = re.findall(r"[^\sA-Za-z0-9\u4e00-\u9fff]", text)
        # Represent each approx token as a placeholder int
        return [1] * (len(cjk) + len(words) + len(punct))

    def _decode(self, token_ids: List[int]) -> str:
        if not token_ids:
            return ""
        if self._has_tokenizer():
            return str(self._tokenizer.decode(token_ids))
        # Fallback: we can't decode placeholder ids; return empty overlap
        return ""

    def _split_long_text_by_tokens(self, text: str) -> List[str]:
        """
        Hard-split a very long piece of text into sliding windows by tokens.
        Uses overlap tokens for windowing.
        """
        token_ids = self._encode(text)
        if not token_ids:
            return []

        size = self.chunk_size_tokens
        overlap = min(self.chunk_overlap_tokens, max(0, size - 1))
        step = max(1, size - overlap)

        chunks: List[str] = []
        for start in range(0, len(token_ids), step):
            window = token_ids[start : start + size]
            if not window:
                continue
            if self._has_tokenizer():
                chunk = self._decode(window).strip()
            else:
                # No decode available; fallback to character window approximation
                # Roughly map tokens to characters (4 chars/token is a common heuristic for English; for CJK it's closer to 1)
                approx_chars = max(200, int(size * 3.5))
                chunk = text[max(0, start): max(0, start) + approx_chars].strip()
            if chunk and (not chunks or chunk != chunks[-1]):
                chunks.append(chunk)
            if start + size >= len(token_ids):
                break
        return chunks

    def _split_markdown_fallback_chars(self, text: str) -> List[str]:
        """
        Fallback chunking when no tokenizer is available.
        Approximates token budget with a character budget.
        """
        # Rough heuristic: ~3.5 chars/token for mixed text; clamp to keep reasonable
        chars_per_token = 3.5
        chunk_size_chars = max(300, int(self.chunk_size_tokens * chars_per_token))
        overlap_chars = max(0, int(self.chunk_overlap_tokens * chars_per_token))
        step = max(1, chunk_size_chars - overlap_chars)

        # Keep semantic-ish boundaries by splitting paragraphs first, then sliding if still huge
        paragraphs = [p.strip() for p in re.split(r"\n\n+", text) if p.strip()]
        chunks: List[str] = []
        buf = ""

        for para in paragraphs:
            if not buf:
                buf = para
            elif len(buf) + 2 + len(para) <= chunk_size_chars:
                buf = buf + "\n\n" + para
            else:
                if buf.strip():
                    chunks.append(buf.strip())
                # overlap by tail chars
                tail = buf[-overlap_chars:] if overlap_chars > 0 else ""
                buf = (tail + "\n\n" + para).strip() if tail else para

            # If buffer still too large, hard-split with sliding windows
            if len(buf) > chunk_size_chars * 2:
                for i in range(0, len(buf), step):
                    sub = buf[i : i + chunk_size_chars].strip()
                    if sub and (not chunks or sub != chunks[-1]):
                        chunks.append(sub)
                    if i + chunk_size_chars >= len(buf):
                        break
                buf = ""

        if buf.strip():
            chunks.append(buf.strip())

        return [c for c in chunks if len(c) > 10]

    def split_markdown(self, text: str) -> List[str]:
        """
        Split markdown text into chunks, preserving structure.
        
        Strategy:
        1. Split by double newlines (paragraphs)
        2. Split by single newlines (lines)
        3. Split by sentences if still too long
        4. Combine chunks respecting size limits
        """
        if not self._has_tokenizer():
            return self._split_markdown_fallback_chars(text)

        # Step 1: split into semantic-ish units (paragraphs -> lines -> sentences)
        paragraphs = re.split(r"\n\n+", text)
        units: List[str] = []

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            if len(self._encode(para)) <= self.chunk_size_tokens:
                units.append(para)
                continue

            # Too large: split by lines
            lines = [ln.strip() for ln in para.split("\n") if ln.strip()]
            for line in lines:
                if len(self._encode(line)) <= self.chunk_size_tokens:
                    units.append(line)
                    continue

                # Still too large: split by sentences
                sentences = [s.strip() for s in re.split(r"[.!?。！？]\s*", line) if s.strip()]
                for sent in sentences:
                    if len(self._encode(sent)) <= self.chunk_size_tokens:
                        units.append(sent)
                    else:
                        units.extend(self._split_long_text_by_tokens(sent))

        # Step 2: pack units into chunks with token budget + overlap
        chunks: List[str] = []
        current_tokens: List[int] = []
        sep_tokens = self._encode("\n\n")

        for unit in units:
            unit_tokens = self._encode(unit)
            if not unit_tokens:
                continue

            if not current_tokens:
                # Start fresh
                if len(unit_tokens) <= self.chunk_size_tokens:
                    current_tokens = unit_tokens[:]
                else:
                    # Shouldn't happen due to pre-split, but be safe
                    for sub in self._split_long_text_by_tokens(unit):
                        if sub.strip():
                            chunks.append(sub.strip())
                    current_tokens = []
                continue

            candidate_len = len(current_tokens) + len(sep_tokens) + len(unit_tokens)
            if candidate_len <= self.chunk_size_tokens:
                current_tokens.extend(sep_tokens)
                current_tokens.extend(unit_tokens)
                continue

            # Finalize current chunk
            chunk_text = self._decode(current_tokens).strip()
            if chunk_text and len(chunk_text) > 10:
                chunks.append(chunk_text)

            # Start next chunk with overlap
            if self.chunk_overlap_tokens > 0 and self._has_tokenizer():
                overlap_ids = current_tokens[-self.chunk_overlap_tokens :]
                current_tokens = overlap_ids[:]
            else:
                current_tokens = []

            # Add unit to new chunk
            if current_tokens:
                if len(current_tokens) + len(sep_tokens) + len(unit_tokens) <= self.chunk_size_tokens:
                    current_tokens.extend(sep_tokens)
                    current_tokens.extend(unit_tokens)
                else:
                    # If overlap makes it too big, drop overlap
                    current_tokens = unit_tokens[: self.chunk_size_tokens]
            else:
                current_tokens = unit_tokens[: self.chunk_size_tokens]

        # Add remaining chunk
        if current_tokens:
            chunk_text = self._decode(current_tokens).strip()
            if chunk_text and len(chunk_text) > 10:
                chunks.append(chunk_text)
        
        # Clean up chunks
        cleaned_chunks = []
        for chunk in chunks:
            chunk = chunk.strip()
            if chunk and len(chunk) > 10:  # Minimum chunk size
                cleaned_chunks.append(chunk)
        
        return cleaned_chunks
    
    def chunk_file(self, file_path: Path) -> List[Tuple[str, dict]]:
        """
        Chunk a markdown file and return chunks with metadata.
        
        Returns:
            List of (chunk_text, metadata) tuples
        """
        text = file_path.read_text(encoding='utf-8')
        chunks = self.split_markdown(text)
        
        result = []
        for i, chunk in enumerate(chunks):
            metadata = {
                'source': str(file_path),
                'chunk_id': i,
                'total_chunks': len(chunks),
                'chunk_size': len(chunk)
            }
            result.append((chunk, metadata))
        
        return result


def chunk_all_markdown_files(markdown_dir: Path) -> List[Tuple[str, dict]]:
    """
    Chunk all markdown files in a directory.
    
    Returns:
        List of (chunk_text, metadata) tuples
    """
    chunker = TextChunker()
    all_chunks = []
    
    md_files = sorted(markdown_dir.glob("*.md"))
    total_files = len(md_files)
    
    for idx, md_file in enumerate(md_files, 1):
        try:
            # Process file with progress update
            file_size_mb = md_file.stat().st_size / (1024 * 1024)
            print(f"[INFO] Processing file {idx}/{total_files}: {md_file.name} ({file_size_mb:.2f} MB)")
            
            chunks = chunker.chunk_file(md_file)
            all_chunks.extend(chunks)
            
            print(f"[INFO]   -> Created {len(chunks)} chunks from {md_file.name}")
        except Exception as e:
            print(f"[WARN] Failed to process {md_file.name}: {e}")
            continue
    
    return all_chunks

