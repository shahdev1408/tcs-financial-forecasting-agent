"""Speaker- and paragraph-aware chunking for earnings-call transcripts."""

import math
import re
from dataclasses import dataclass

from app.models.qualitative import (
    ProcessedTranscript,
    TranscriptChunk,
    TranscriptChunkMetadata,
)

# Matches speaker labels like "CEO:", "CFO:", "K Krithivasan:", "Operator:", "Analyst - Morgan Stanley:"
_SPEAKER_ONLY_LINE_RE = re.compile(
    r"^(?P<speaker>[A-Z][A-Za-z0-9 .,'&/\-]{1,50}):\s*$"
)
_SPEAKER_INLINE_RE = re.compile(
    r"^(?P<speaker>[A-Z][A-Za-z0-9 .,'&/\-]{1,50}):\s+(?P<body>.+)$"
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

_NON_SPEAKER_PREFIXES = frozenset(
    {
        "date",
        "quarter",
        "company",
        "subject",
        "title",
        "note",
        "summary",
        "participants",
        "highlights",
        "agenda",
        "disclaimer",
    }
)


@dataclass
class _TranscriptSegment:
    text: str
    speaker: str | None
    source_page: int | None


def estimate_tokens(text: str) -> int:
    """Estimate token count for English transcript text (~1.33 tokens/word)."""
    words = text.split()
    if not words:
        return 0
    return max(1, int(math.ceil(len(words) * 1.33)))


def _is_valid_speaker_label(label: str) -> bool:
    cleaned = label.strip()
    if not cleaned or len(cleaned.split()) > 6:
        return False
    if cleaned.lower() in _NON_SPEAKER_PREFIXES:
        return False
    return not any(ch.isdigit() for ch in cleaned)


def _split_into_segments(
    text: str, source_page: int | None
) -> list[_TranscriptSegment]:
    """Group paragraphs and speaker labels into coherent segments."""
    lines = text.splitlines()
    segments: list[_TranscriptSegment] = []
    current_speaker: str | None = None
    buffer_lines: list[str] = []

    def _flush() -> None:
        if not buffer_lines:
            return
        body = "\n".join(buffer_lines).strip()
        if body:
            segments.append(
                _TranscriptSegment(
                    text=body,
                    speaker=current_speaker,
                    source_page=source_page,
                )
            )
        buffer_lines.clear()

    i = 0
    while i < len(lines):
        raw_line = lines[i].strip()
        if not raw_line:
            _flush()
            i += 1
            continue

        only_match = _SPEAKER_ONLY_LINE_RE.match(raw_line)
        if only_match and _is_valid_speaker_label(only_match.group("speaker")):
            _flush()
            current_speaker = only_match.group("speaker").strip()
            buffer_lines.append(f"{current_speaker}:")
            i += 1
            continue

        inline_match = _SPEAKER_INLINE_RE.match(raw_line)
        if inline_match and _is_valid_speaker_label(inline_match.group("speaker")):
            _flush()
            current_speaker = inline_match.group("speaker").strip()
            buffer_lines.append(raw_line)
            i += 1
            continue

        buffer_lines.append(raw_line)
        i += 1

    _flush()
    return segments


def _split_oversized_segment(
    segment: _TranscriptSegment,
    max_tokens: int,
    overlap_tokens: int,
) -> list[_TranscriptSegment]:
    """Split an unusually long single-speaker segment at sentence boundaries."""
    if estimate_tokens(segment.text) <= max_tokens:
        return [segment]

    sentences = _SENTENCE_SPLIT_RE.split(segment.text)
    if len(sentences) <= 1:
        return [segment]

    prefix = f"{segment.speaker} (cont.): " if segment.speaker else ""
    parts: list[_TranscriptSegment] = []
    current_sents: list[str] = []
    current_tokens = 0

    for sent in sentences:
        sent_tokens = estimate_tokens(sent)
        if current_sents and current_tokens + sent_tokens > max_tokens:
            parts.append(
                _TranscriptSegment(
                    text=" ".join(current_sents),
                    speaker=segment.speaker,
                    source_page=segment.source_page,
                )
            )
            # Overlap trailing sentences up to overlap_tokens
            overlap_sents: list[str] = []
            running = 0
            for prev_sent in reversed(current_sents):
                t = estimate_tokens(prev_sent)
                if running + t > overlap_tokens and overlap_sents:
                    break
                overlap_sents.insert(0, prev_sent)
                running += t
            current_sents = ([prefix.strip()] if prefix else []) + overlap_sents
            current_tokens = estimate_tokens(" ".join(current_sents))

        current_sents.append(sent)
        current_tokens += sent_tokens

    if current_sents:
        parts.append(
            _TranscriptSegment(
                text=" ".join(current_sents),
                speaker=segment.speaker,
                source_page=segment.source_page,
            )
        )
    return parts


class TranscriptChunker:
    """Speaker- and paragraph-aware chunker targeting 500-1000 tokens with overlap."""

    def __init__(
        self,
        target_tokens: int = 650,
        max_tokens: int = 950,
        overlap_tokens: int = 120,
    ) -> None:
        if overlap_tokens >= target_tokens:
            raise ValueError("overlap_tokens must be smaller than target_tokens.")
        self.target_tokens = target_tokens
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens

    def chunk_transcript(
        self, transcript: ProcessedTranscript
    ) -> list[TranscriptChunk]:
        """Split a processed transcript into metadata-rich chunks."""
        raw_segments: list[_TranscriptSegment] = []
        for page in transcript.pages:
            raw_segments.extend(_split_into_segments(page.text, page.page_number))

        segments: list[_TranscriptSegment] = []
        for seg in raw_segments:
            segments.extend(
                _split_oversized_segment(
                    seg, max_tokens=self.max_tokens, overlap_tokens=self.overlap_tokens
                )
            )

        if not segments:
            return []

        chunks: list[TranscriptChunk] = []
        current_segs: list[_TranscriptSegment] = []
        current_tokens = 0
        chunk_idx = 0

        def _emit_chunk(segs: list[_TranscriptSegment], idx: int) -> TranscriptChunk:
            text = "\n\n".join(s.text for s in segs).strip()
            speakers = list(
                dict.fromkeys(s.speaker for s in segs if s.speaker)
            )
            pages = [s.source_page for s in segs if s.source_page is not None]
            source_page = pages[0] if pages else None
            chunk_id = f"{transcript.document_id}::chunk_{idx:04d}"
            metadata = TranscriptChunkMetadata(
                document_id=transcript.document_id,
                source_document=transcript.source_filename,
                source_page=source_page,
                quarter=transcript.metadata.quarter,
                fiscal_year=transcript.metadata.fiscal_year,
                transcript_date=transcript.metadata.transcript_date,
                company=transcript.metadata.company,
                chunk_id=chunk_id,
                chunk_index=idx,
                speakers=speakers,
                token_estimate=estimate_tokens(text),
            )
            return TranscriptChunk(chunk_id=chunk_id, text=text, metadata=metadata)

        for seg in segments:
            seg_tokens = estimate_tokens(seg.text)
            if current_segs and (
                current_tokens + seg_tokens > self.max_tokens
                or (current_tokens >= self.target_tokens)
            ):
                chunks.append(_emit_chunk(current_segs, chunk_idx))
                chunk_idx += 1

                # Retain trailing whole segments up to overlap_tokens; if even the
                # final segment exceeds overlap_tokens, carry over its trailing sentences
                # with speaker attribution so overlap is never silently dropped.
                overlap_segs: list[_TranscriptSegment] = []
                overlap_running = 0
                for prev in reversed(current_segs):
                    t = estimate_tokens(prev.text)
                    if overlap_running + t > self.overlap_tokens:
                        break
                    overlap_segs.insert(0, prev)
                    overlap_running += t

                if not overlap_segs and self.overlap_tokens > 0 and current_segs:
                    last_seg = current_segs[-1]
                    sents = _SENTENCE_SPLIT_RE.split(last_seg.text)
                    tail_sents: list[str] = []
                    tail_tokens = 0
                    for s in reversed(sents):
                        st = estimate_tokens(s)
                        if tail_tokens + st > self.overlap_tokens and tail_sents:
                            break
                        tail_sents.insert(0, s)
                        tail_tokens += st
                    if tail_sents:
                        tail_text = " ".join(tail_sents).strip()
                        if last_seg.speaker and not tail_text.startswith(f"{last_seg.speaker}:"):
                            tail_text = f"{last_seg.speaker} (cont.): {tail_text}"
                        overlap_segs.append(
                            _TranscriptSegment(
                                text=tail_text,
                                speaker=last_seg.speaker,
                                source_page=last_seg.source_page,
                            )
                        )

                current_segs = overlap_segs
                current_tokens = sum(estimate_tokens(s.text) for s in current_segs)

            current_segs.append(seg)
            current_tokens += seg_tokens

        if current_segs:
            chunks.append(_emit_chunk(current_segs, chunk_idx))

        return chunks
