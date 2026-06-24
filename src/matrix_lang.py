"""Per-sentence matrix language frame features."""

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class SentenceFrame:
    words: List[str]
    tags: List[str]
    en_count: int = 0
    te_count: int = 0
    ne_count: int = 0
    univ_count: int = 0
    en_ratio: float = 0.0
    te_ratio: float = 0.0
    matrix_lang: str = "balanced"      # 'EN-dominant' | 'TE-dominant' | 'balanced'
    is_mixed: bool = False
    switch_count: int = 0
    switch_positions: List[int] = field(default_factory=list)
    switch_depths: List[float] = field(default_factory=list)  # fractional position 0-1


def compute_frame(sentence: List[Tuple[str, str]], en_thresh=0.6, te_thresh=0.6) -> SentenceFrame:
    """Compute matrix language frame for one sentence."""
    words = [w for w, _ in sentence]
    tags  = [t for _, t in sentence]
    n = len(tags)

    counts = {"EN": 0, "TE": 0, "NE": 0, "UNIV": 0}
    for t in tags:
        counts[t] = counts.get(t, 0) + 1

    content = counts["EN"] + counts["TE"]
    en_ratio = counts["EN"] / content if content > 0 else 0.0
    te_ratio = counts["TE"] / content if content > 0 else 0.0

    if en_ratio > en_thresh:
        matrix = "EN-dominant"
    elif te_ratio > te_thresh:
        matrix = "TE-dominant"
    else:
        matrix = "balanced"

    is_mixed = counts["EN"] > 0 and counts["TE"] > 0

    switch_positions = []
    switch_depths = []
    content_tags = [t for t in tags if t in ("EN", "TE")]
    content_idxs = [i for i, t in enumerate(tags) if t in ("EN", "TE")]
    for j in range(len(content_tags) - 1):
        if content_tags[j] != content_tags[j + 1]:
            pos = content_idxs[j]
            switch_positions.append(pos)
            switch_depths.append(pos / (n - 1) if n > 1 else 0.0)

    return SentenceFrame(
        words=words,
        tags=tags,
        en_count=counts["EN"],
        te_count=counts["TE"],
        ne_count=counts["NE"],
        univ_count=counts.get("UNIV", 0),
        en_ratio=en_ratio,
        te_ratio=te_ratio,
        matrix_lang=matrix,
        is_mixed=is_mixed,
        switch_count=len(switch_positions),
        switch_positions=switch_positions,
        switch_depths=switch_depths,
    )


def compute_frames(sentences):
    """Return list of SentenceFrame for all sentences."""
    return [compute_frame(s) for s in sentences]


def frame_violation_mask(sentence: List[Tuple[str, str]], frame: SentenceFrame):
    """Return boolean list: True where token tag differs from dominant matrix language."""
    dom = frame.matrix_lang
    if dom == "balanced":
        return [False] * len(sentence)
    dominant_tag = "EN" if dom == "EN-dominant" else "TE"
    return [tag != dominant_tag and tag in ("EN", "TE") for _, tag in sentence]


def get_switch_depth_at_position(frame: SentenceFrame, pos: int) -> float:
    """Cumulative switch depth up to position pos (normalised 0-1 by sentence length)."""
    n = len(frame.tags)
    switches_before = sum(1 for p in frame.switch_positions if p <= pos)
    return switches_before / (frame.switch_count + 1)
