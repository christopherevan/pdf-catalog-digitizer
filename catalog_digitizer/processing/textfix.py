"""Deterministic spacing repair for OCR text - no LLM required.

OCR of catalogs with broken embedded fonts frequently glues words together
("Standardbelt", "Pleasecontactwithcustomerservice"). A dictionary-based
word segmenter fixes exactly that, deterministically and instantly, and is
*inherently* data-safe: it only ever inserts spaces, so no letter, digit or
unit can change. That makes it a reliable complement to the LLM proofread,
which is context-aware but inconsistent on long glued runs.

Guards against over-splitting:
  - runs shorter than MIN_RUN are left alone
  - ALL-CAPS runs (POM, FDA, part codes) are left alone
  - runs that are themselves dictionary words are left alone
  - every resulting part must be a known word of >= MIN_PART chars
    (rejects "Proofer" -> "Proof"+"er" and "Modutech" -> "Mod"+"u"+"tech")
  - PROTECTED holds catalog/brand compounds the dictionary doesn't know
    ("cleanability", "flushgrid") so they survive intact

wordninja is optional; without it this module is a no-op.
"""

from __future__ import annotations

import re

MIN_RUN = 6      # don't touch short runs
MIN_PART = 4     # a split piece must be this long, unless in SHORT_OK

# A run this common in real English is a WORD, not glued text - never split
# it. Calibrated on real catalog data: acetal 1.73, infeed 1.47, stackers
# 1.87, airflow 3.08 (all real) vs customerservice 1.33, widerbelts 0.00
# (all glued).
WORD_ZIPF = 1.4
# A split piece must be at least this common, which rejects junk fragments
# the segmenter's raw word list contains: bord 2.39, vali 2.28.
PART_ZIPF = 2.5

# Short function words that legitimately appear inside a glued run
# ("onrequest", "ofproducts", "...forprecise..."). Deliberately excludes
# domain-ish fragments like "out"/"air"/"pre" that would break real
# compounds (Outfeed, airflow, Prewashing).
SHORT_OK = {"of", "in", "to", "or", "on", "at", "by", "is", "it", "as", "be",
            "an", "no", "up", "we", "do", "if", "so", "for", "and", "the",
            "are", "not", "all", "can", "may", "per", "its", "has", "was",
            "use", "new", "one", "two", "non", "raw"}

# Compounds/brands the dictionary does not know, which must NOT be split.
# Extend per project via the "protected_words" setting.
PROTECTED = {
    "modutech", "movex", "cleanability", "proofer", "flushgrid",
    "modubelt", "intralox", "ashworth", "nosebar", "nosebars",
    # conveyor-domain compounds that are too rare for the frequency test
    "infeed", "outfeed", "sidewall", "sidewalls", "underside", "wearstrip",
    "sprocket", "sprockets", "acetal", "prewashing", "debonning",
}

_LETTER_RUN = re.compile(r"[A-Za-z]+")
_ws = re.compile(r"\s+")

# digit immediately followed by a unit ("25,4mm", "0.315inch", "200mm")
_DIGIT_UNIT = re.compile(
    r"(?<=\d)(mm2|mm²|cm|mm|km|kg|lbs|lb|inches|inch|sqft|ft)\b")

_wordninja = None
_zipf_fn = None
_load_failed = False


def _lm():
    """Lazy wordninja (segmentation) + wordfreq (validation). Both are
    required: without real frequency data the segmenter mis-splits real
    words like 'Acetal' into 'Ace tal'."""
    global _wordninja, _zipf_fn, _load_failed
    if _wordninja is None and not _load_failed:
        try:
            import wordninja
            from wordfreq import zipf_frequency
            _wordninja = wordninja
            _zipf_fn = zipf_frequency
        except Exception:
            _load_failed = True
    return _wordninja


def _zipf(word: str) -> float:
    if _lm() is None:
        return 0.0
    try:
        return _zipf_fn(word.lower(), "en")
    except Exception:
        return 0.0


def _known(word: str) -> bool:
    wn = _lm()
    if wn is None:
        return False
    return word.lower() in wn.DEFAULT_LANGUAGE_MODEL._wordcost


def _skeleton(text: str) -> str:
    return _ws.sub("", text).lower()


def split_run(run: str, protected: set | None = None) -> list | None:
    """Return the word pieces of a glued run, or None to leave it alone."""
    wn = _lm()
    if wn is None or len(run) < MIN_RUN or run.isupper():
        return None
    low = run.lower()
    guard = PROTECTED if not protected else PROTECTED | {p.lower() for p in protected}
    if low in guard or _known(low):
        return None
    # A run that is itself a reasonably common English word is a real word
    # (Acetal, Infeed, airflow, Takeaway) - never take it apart.
    if _zipf(low) >= WORD_ZIPF:
        return None
    parts = wn.split(run)
    if len(parts) < 2:
        return None
    for part in parts:
        pl = part.lower()
        if not _known(pl):
            return None
        if len(part) < MIN_PART and pl not in SHORT_OK:
            return None
        # Reject rare fragments ("bord", "vali") that are only in the raw
        # word list; genuine words clear this easily.
        if pl not in SHORT_OK and _zipf(pl) < PART_ZIPF:
            return None
    return parts


def segment_glued(text: str, protected: set | None = None) -> str:
    """Insert spaces inside glued word runs, preserving every other char."""
    out, last = [], 0
    for m in _LETTER_RUN.finditer(text):
        out.append(text[last:m.start()])
        run = m.group()
        parts = split_run(run, protected)
        out.append(" ".join(parts) if parts else run)
        last = m.end()
    out.append(text[last:])
    return "".join(out)


def space_units(text: str) -> str:
    """'25,4mm' -> '25,4 mm'. Whitespace-only, like everything else here."""
    return _DIGIT_UNIT.sub(r" \1", text)


def repair_spacing(text: str, protected: set | None = None) -> tuple:
    """Returns (fixed_text, changed). Guaranteed to differ from the input in
    whitespace only - the skeleton is re-checked before returning."""
    if not text or not text.strip():
        return text, False
    fixed = space_units(segment_glued(text, protected))
    if _skeleton(fixed) != _skeleton(text):
        return text, False   # defensive: never return altered content
    return fixed, fixed != text


def spacing_changes(text: str, protected: set | None = None) -> list:
    """The individual repairs repair_spacing() would make, as
    "before -> after" strings. Used for reviewable reports."""
    if not text:
        return []
    changes = []
    for m in _LETTER_RUN.finditer(text):
        parts = split_run(m.group(), protected)
        if parts:
            changes.append(f"{m.group()} -> {' '.join(parts)}")
    for m in _DIGIT_UNIT.finditer(segment_glued(text, protected)):
        unit = m.group(1)
        changes.append(f"<num>{unit} -> <num> {unit}")
    return changes


def available() -> bool:
    return _lm() is not None
