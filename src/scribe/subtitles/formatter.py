"""Broadcast-ready subtitle cue segmentation, line wrapping, and hallucination guards (FR-03.5, FR-03.7)."""

from __future__ import annotations

from dataclasses import dataclass
import re

from scribe.config import SubtitlesConfig
from scribe.subtitles.models import Cue, Segment, WordTimestamp

# Common Whisper hallucination phrases on silence/music/outros (FR-03.7)
_HALLUCINATION_PHRASES = {
    "thanks for watching",
    "thank you for watching",
    "thanks for listening",
    "thank you for listening",
    "please subscribe",
    "like and subscribe",
    "subscribe to my channel",
    "subtitles by the amara.org community",
    "amara.org",
    "mbc news",
    "you",
    "thank you",
    "bye",
    "bye bye",
}

_PUNCT_STRONG = (".", "!", "?", "…")
_PUNCT_SOFT = (",", ";", ":", "—", "–")


def _normalize_for_hallucination(text: str) -> str:
    cleaned = re.sub(r"[^\w\s.]", "", text.lower()).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.rstrip(".")


def is_hallucination_text(
    text: str,
    no_speech_prob: float = 0.0,
    avg_logprob: float = -0.2,
) -> bool:
    """Detect Whisper filler/repetition hallucinations (FR-03.7)."""
    stripped = text.strip()
    if not stripped:
        return True

    norm = _normalize_for_hallucination(stripped)
    if not norm:
        return True

    # Known filler artifacts during non-speech / low-confidence spans
    if norm in _HALLUCINATION_PHRASES and (no_speech_prob >= 0.45 or avg_logprob <= -0.8):
        return True
    if norm in {"thanks for watching", "thank you for watching", "subtitles by the amara.org community"}:
        if no_speech_prob >= 0.25 or len(norm.split()) <= 5 and no_speech_prob >= 0.2:
            return True

    # Repeated token loops (e.g. "yeah yeah yeah yeah" or "thank you thank you thank you")
    tokens = norm.split()
    if len(tokens) >= 4:
        # Single-word repetition >= 4 times in a row
        run = 1
        for i in range(1, len(tokens)):
            if tokens[i] == tokens[i - 1]:
                run += 1
                if run >= 4:
                    return True
            else:
                run = 1
        # Two-word phrase repeated >= 3 times consecutively
        if len(tokens) >= 6:
            bigrams = [(tokens[i], tokens[i + 1]) for i in range(0, len(tokens) - 1, 2)]
            if len(bigrams) >= 3 and len(set(bigrams)) == 1:
                return True

    return False


def filter_hallucinations(
    segments: list[Segment],
    drop: bool = True,
) -> list[Segment]:
    """Drop or flag hallucinated segments per configuration (FR-03.7)."""
    result: list[Segment] = []
    for seg in segments:
        if is_hallucination_text(seg.text, seg.no_speech_prob, seg.avg_logprob):
            if drop:
                continue
            seg.flagged_hallucination = True
        result.append(seg)
    return result


def rewrap_cue_lines(
    text: str,
    max_chars_per_line: int = 42,
    max_lines: int = 2,
) -> list[str]:
    """Wrap cue text to <= max_chars_per_line and <= max_lines, preferring balanced punctuation splits."""
    clean = re.sub(r"\s+", " ", text.strip())
    if not clean:
        return [""]
    if len(clean) <= max_chars_per_line:
        return [clean]

    words = clean.split(" ")
    if max_lines == 1:
        return [clean]

    # For 2 lines, find the most balanced split preferring punctuation boundaries
    if max_lines == 2 and len(clean) <= max_chars_per_line * 2:
        best_split: tuple[float, list[str]] | None = None
        for idx in range(1, len(words)):
            left = " ".join(words[:idx])
            right = " ".join(words[idx:])
            if len(left) <= max_chars_per_line and len(right) <= max_chars_per_line:
                balance_penalty = abs(len(left) - len(right))
                punct_bonus = 0.0
                if left.endswith(_PUNCT_STRONG):
                    punct_bonus = -14.0
                elif left.endswith(_PUNCT_SOFT):
                    punct_bonus = -8.0
                score = balance_penalty + punct_bonus
                if best_split is None or score < best_split[0]:
                    best_split = (score, [left, right])
        if best_split is not None:
            return best_split[1]

    # Greedy wrap up to max_lines
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip() if current else word
        if len(candidate) <= max_chars_per_line or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)

    if len(lines) <= max_lines:
        return lines

    # Merge overflow into last allowed line (caller splits cues if total exceeds capacity)
    head = lines[: max_lines - 1]
    tail = " ".join(lines[max_lines - 1 :])
    return head + [tail]


@dataclass
class _TimedWord:
    start_ms: int
    end_ms: int
    text: str


def _segment_to_timed_words(seg: Segment) -> list[_TimedWord]:
    if seg.words:
        out: list[_TimedWord] = []
        for w in seg.words:
            token = w.word.strip()
            if not token:
                continue
            s_ms = max(0, int(round(w.start * 1000)))
            e_ms = max(s_ms + 40, int(round(w.end * 1000)))
            out.append(_TimedWord(s_ms, e_ms, token))
        if out:
            return out

    # Synthesize proportional word timings when word-level timestamps are absent
    tokens = re.sub(r"\s+", " ", seg.text.strip()).split(" ")
    tokens = [t for t in tokens if t]
    if not tokens:
        return []
    start_ms = max(0, int(round(seg.start * 1000)))
    end_ms = max(start_ms + 200, int(round(seg.end * 1000)))
    total_chars = sum(max(1, len(t)) for t in tokens)
    total_dur = end_ms - start_ms

    out = []
    cursor = start_ms
    for idx, tok in enumerate(tokens):
        weight = max(1, len(tok)) / total_chars
        w_dur = max(40, int(round(total_dur * weight)))
        w_end = end_ms if idx == len(tokens) - 1 else min(end_ms, cursor + w_dur)
        if w_end <= cursor:
            w_end = cursor + 40
        out.append(_TimedWord(cursor, w_end, tok))
        cursor = w_end
    return out


def _choose_split_index(words: list[_TimedWord], max_chars: int) -> int:
    """Choose best split index in `words` preferring sentence/punctuation boundaries."""
    mid = max(1, len(words) // 2)
    best_idx = mid
    best_score = float("inf")

    for i in range(1, len(words)):
        left_text = " ".join(w.text for w in words[:i])
        right_text = " ".join(w.text for w in words[i:])
        if len(left_text) > max_chars:
            break
        dist = abs(len(left_text) - len(right_text))
        bonus = 0.0
        if words[i - 1].text.endswith(_PUNCT_STRONG):
            bonus = -30.0
        elif words[i - 1].text.endswith(_PUNCT_SOFT):
            bonus = -15.0
        # Slight preference for splitting on speech pauses
        gap = words[i].start_ms - words[i - 1].end_ms
        if gap >= 250:
            bonus -= 10.0
        score = dist + bonus
        if score < best_score:
            best_score = score
            best_idx = i

    return max(1, min(best_idx, len(words) - 1))


def _chunk_words_into_cues(
    words: list[_TimedWord],
    cfg: SubtitlesConfig,
) -> list[Cue]:
    if not words:
        return []

    max_cue_chars = cfg.max_chars_per_line * cfg.max_lines
    max_dur_ms = int(round(cfg.max_duration_seconds * 1000))

    cues: list[Cue] = []
    pending: list[_TimedWord] = []

    def emit_group(group: list[_TimedWord]) -> None:
        if not group:
            return
        text = " ".join(w.text for w in group)
        dur_ms = max(1, group[-1].end_ms - group[0].start_ms)
        cps = len(text) / (dur_ms / 1000.0)
        lines = rewrap_cue_lines(text, cfg.max_chars_per_line, cfg.max_lines)
        line_too_long = any(len(ln) > cfg.max_chars_per_line for ln in lines)

        needs_split = len(group) > 1 and (
            len(text) > max_cue_chars
            or line_too_long
            or dur_ms > max_dur_ms
            or (cps > cfg.max_cps and dur_ms > int(cfg.min_duration_seconds * 1000) * 1.5)
        )
        if needs_split:
            split_at = _choose_split_index(group, max_cue_chars)
            emit_group(group[:split_at])
            emit_group(group[split_at:])
            return

        cues.append(
            Cue(
                start_ms=group[0].start_ms,
                end_ms=group[-1].end_ms,
                lines=lines,
            )
        )

    for word in words:
        if not pending:
            pending.append(word)
            continue

        candidate = pending + [word]
        cand_text = " ".join(w.text for w in candidate)
        cand_dur = candidate[-1].end_ms - candidate[0].start_ms
        pause_before = word.start_ms - pending[-1].end_ms
        ends_sentence = pending[-1].text.endswith(_PUNCT_STRONG)

        # Break early on natural sentence boundary or long pause, or if limits exceeded
        if (
            len(cand_text) > max_cue_chars
            or cand_dur > max_dur_ms
            or pause_before >= 700
            or (ends_sentence and len(" ".join(w.text for w in pending)) >= cfg.max_chars_per_line // 2)
        ):
            emit_group(pending)
            pending = [word]
        else:
            pending.append(word)

    emit_group(pending)
    return cues


def format_segments_to_cues(
    segments: list[Segment],
    cfg: SubtitlesConfig | None = None,
) -> list[Cue]:
    """Convert raw Whisper segments into validated, broadcast-ready Cues (FR-03.5, FR-03.7)."""
    cfg = cfg or SubtitlesConfig()
    filtered = filter_hallucinations(segments, drop=cfg.drop_hallucinations)

    raw_cues: list[Cue] = []
    for seg in filtered:
        words = _segment_to_timed_words(seg)
        raw_cues.extend(_chunk_words_into_cues(words, cfg))

    if not raw_cues:
        return []

    min_dur_ms = int(round(cfg.min_duration_seconds * 1000))
    max_dur_ms = int(round(cfg.max_duration_seconds * 1000))
    min_gap_ms = cfg.min_gap_ms

    # Enforce min/max duration, reading speed padding where room exists, and non-overlapping min_gap_ms
    raw_cues.sort(key=lambda c: (c.start_ms, c.end_ms))
    adjusted: list[Cue] = []
    for idx, cue in enumerate(raw_cues):
        start_ms = cue.start_ms
        end_ms = cue.end_ms
        if adjusted:
            earliest_start = adjusted[-1].end_ms + min_gap_ms
            if start_ms < earliest_start:
                start_ms = earliest_start
                if end_ms <= start_ms:
                    end_ms = start_ms + min_dur_ms

        # Desired duration for min_duration and reading speed (CPS)
        text_len = sum(len(ln) for ln in cue.lines)
        cps_needed_ms = int(round((text_len / max(1.0, cfg.max_cps)) * 1000))
        target_dur = max(end_ms - start_ms, min_dur_ms, cps_needed_ms)
        target_dur = min(target_dur, max_dur_ms)
        desired_end = start_ms + target_dur

        # Clamp against next cue's start minus min_gap_ms (never overlap)
        if idx + 1 < len(raw_cues):
            next_start = raw_cues[idx + 1].start_ms
            max_allowed_end = next_start - min_gap_ms
            if max_allowed_end > start_ms + 200:
                end_ms = min(desired_end, max_allowed_end)
            else:
                # Keep non-overlapping and let next cue shift cleanly
                end_ms = min(desired_end, max(start_ms + min_dur_ms, end_ms))
        else:
            end_ms = desired_end

        if end_ms <= start_ms:
            end_ms = start_ms + max(200, min_dur_ms)

        adjusted.append(
            Cue(
                start_ms=start_ms,
                end_ms=end_ms,
                lines=cue.lines,
                index=idx + 1,
            )
        )

    return adjusted
