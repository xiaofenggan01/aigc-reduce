#!/usr/bin/env python3
"""English AIGC feature scanner: locates edit targets in English academic text.

Background
----------
The Chinese scanner in this skill, aigc_scan.py, measures Chinese sentence
templates and Chinese punctuation habits. None of its nine dimensions fires on
English text, and three of its rules are inverted for English. This script is
the English counterpart.

Design intent
-------------
Report a feature profile with directions and human reference bands, never a
single "AI score". Every threshold is a measured human percentile from the
calibration described in references/en/wordlists.md, so each flag carries
roughly a 10 percent false-positive rate on human text of the same genre. The
scanner tells an editor where to look. It does not judge authorship.

Constraints
-----------
Python standard library only. No POS tagger, no language model, no network.
Reads the input file, never writes it. Python 3.9 or newer.

Usage
-----
    python3 scripts/aigc_scan_en.py <file.txt> [--json] [--genre auto|abstract|full|block]
"""

import argparse
import json
import re
import statistics
import sys
import unicodedata
from collections import Counter
from pathlib import Path

VERSION = "1.0.0"

NOTICE = (
    "This is a locator, not a detector. It reports textual features that "
    "published research has linked to AI-generated or AI-rewritten English, "
    "each with its direction and a human reference band. None of these "
    "features is a probability of authorship, and every threshold carries "
    "about a 10 percent false-positive rate on human text of the same genre."
)

CALIBRATION_CAVEAT = (
    "Abstract thresholds were calibrated on 1,636 human RAID abstracts. "
    "Full-paper thresholds were calibrated on 25 arXiv cs.CL papers from one "
    "field. Treat a flag outside those fields as a prompt to look, not a "
    "verdict."
)


# ─── Sentence splitting ────────────────────────────────────────────────────
#
# Background: the Chinese splitter splits on every period that is not part of
# a decimal, so "et al.", "e.g." and "Fig. 1" each cut a sentence in half and
# the sentence-length statistics become meaningless on citation-dense text.
#
# Design intent: protect the period of a known abbreviation, acronym, initial
# or decimal, then split. An abbreviation that genuinely ends a sentence, as
# in "and so on. The next step", must still split, so the period is restored
# when the next word is a common sentence opener followed by an ordinary
# lowercase word.
#
# Constraints: regex only, no tokenizer. The abbreviation list is academic
# English; journal-title abbreviations in a reference list are handled by
# dropping the reference section before measurement, not by the splitter.

ABBREVIATIONS = [
    "et al", "e.g", "i.e", "vs", "cf", "viz", "etc", "al", "resp", "incl",
    "excl", "approx", "ca", "est", "min", "max", "ref", "refs", "ver", "ed",
    "eds", "trans", "n.d", "a.k.a", "i.i.d", "s.d", "std", "eq", "eqs",
    "fig", "figs", "sec", "sect", "secs", "tab", "tabs", "no", "nos", "vol",
    "vols", "pp", "ch", "chap", "dr", "prof", "mr", "mrs", "ms", "jr", "sr",
    "st", "ave", "blvd", "inc", "ltd", "co", "corp", "assn", "govt", "dept",
    "univ", "bros", "ph.d", "m.d", "b.sc", "m.sc", "d.phil", "b.a", "m.a",
    "u.s", "u.k", "u.s.a", "e.u", "u.n", "a.i", "et seq",
    "p", "para", "paras", "ibid", "passim", "ff", "col", "cols", "fol",
    "fols", "ll", "art", "supp", "app", "pt", "bk", "ser", "mss", "esp",
    "loc", "op", "cit", "orig", "repr", "jan", "feb", "mar", "apr", "jun",
    "jul", "aug", "sep", "sept", "oct", "nov", "dec",
]

_ABBREV_RE = re.compile(
    r"(?<![A-Za-z0-9])("
    + "|".join(sorted((re.escape(a) for a in ABBREVIATIONS), key=len, reverse=True))
    + r")\.",
    re.IGNORECASE,
)
# Acronyms written with internal periods: U.S., a.k.a., i.e.
_ACRONYM_RE = re.compile(r"(?<![A-Za-z0-9])(?:[A-Za-z]\.){2,}")
# Single capital initial followed by a space and a capital: "J. Smith"
_INITIAL_RE = re.compile(r"(?<![A-Za-z0-9])([A-Z])\.(?=\s+[A-Z])")
# Decimal and section numbers: 3.14, 2.1
_DECIMAL_RE = re.compile(r"(?<=\d)\.(?=\d)")
_ELLIPSIS_RE = re.compile(r"\.{3,}")

_PROTECT = "\ue000"

_STARTERS = (
    "The This These Those It They We In On At However Moreover Furthermore "
    "Therefore Thus Hence For As But Yet While Although Though Because Since "
    "If When Where Such Our Their Its His Her One There Here A I He She You "
    "Each Both Many Most Some All None Neither Either Instead Meanwhile "
    "Consequently Nevertheless Nonetheless Overall Ultimately Finally First "
    "Second Third To By From With Without Under Over Between Among During "
    "After Before Until Unless Whereas Despite"
).split()

_RESTORE_RE = re.compile(
    r"(?<=[A-Za-z])" + _PROTECT
    + r"(?=\s+(?:" + "|".join(_STARTERS) + r")\b(?:\s+[a-z]|\s*,\s*[a-z]))"
)

_RESTORE_ELLIPSIS_RE = re.compile(
    _PROTECT + r"{3}(?=\s+(?:" + "|".join(_STARTERS)
    + r")\b(?:\s+[a-z]|\s*,\s*[a-z]))"
)

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])([\"'”’)\]]*)\s+(?=[A-Z0-9\"'“‘(\[])")

WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[-'’][A-Za-z0-9]+)*")
ALPHA_WORD_RE = re.compile(r"[A-Za-z]+(?:[-'’][A-Za-z]+)*")


def protect(text):
    """Replace periods that must not end a sentence with a private-use char.

    Background: see the section comment above.
    Design intent: every protection is a pure regex substitution, so the
    function is reversible by replacing the placeholder with a period.
    Constraints: the placeholder is U+E000, which does not occur in academic
    text; a text that already contains it would be corrupted, which is why
    the sanitization check reports it.
    """
    text = _ELLIPSIS_RE.sub(lambda m: _PROTECT * len(m.group(0)), text)
    text = _ABBREV_RE.sub(lambda m: m.group(1) + _PROTECT, text)
    text = _ACRONYM_RE.sub(lambda m: m.group(0)[:-1] + _PROTECT, text)
    text = _INITIAL_RE.sub(lambda m: m.group(1) + _PROTECT, text)
    text = _DECIMAL_RE.sub(_PROTECT, text)
    text = _RESTORE_RE.sub(".", text)
    return _RESTORE_ELLIPSIS_RE.sub("...", text)


def split_sentences(text, min_words=3):
    """Split English text into sentences.

    Background: sentence-length distribution is the strongest dimension in
    this scanner, so the splitter is the part most worth getting right.
    Design intent: split on terminal punctuation followed by whitespace and
    an opening character, after protecting abbreviations.
    Constraints: a fragment shorter than min_words is dropped, which removes
    headings and list items. Lowercase text after a period is not treated as
    a new sentence.
    """
    flat = re.sub(r"\s+", " ", text).strip()
    if not flat:
        return []
    protected = protect(flat)
    parts = []
    start = 0
    # Closing quotes and brackets are captured, not consumed: they belong to
    # the sentence that ends at this boundary. A plain re.split would drop
    # the closing quote of 'He called it "robust." The editor disagreed.'
    for m in _SENT_SPLIT_RE.finditer(protected):
        parts.append(protected[start:m.start()] + m.group(1))
        start = m.end()
    parts.append(protected[start:])
    out = []
    for part in parts:
        s = part.replace(_PROTECT, ".").strip()
        if not s:
            continue
        if min_words and len(WORD_RE.findall(s)) < min_words:
            continue
        out.append(s)
    return out


def split_paragraphs(text):
    """Split on blank lines. A hard-wrapped file yields one paragraph."""
    paras = re.split(r"\n\s*\n", text.strip())
    return [p.strip() for p in paras if p.strip()]


def words(text):
    return WORD_RE.findall(text)


def n_words(text):
    return len(WORD_RE.findall(text))


def detect_language(text):
    """Route by CJK ratio, the same rule the Chinese scanner uses."""
    cjk = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    alpha_num = sum(1 for c in text if c.isalnum())
    if alpha_num == 0:
        return "zh"
    return "zh" if cjk / alpha_num > 0.1 else "en"


# ─── Structural views ──────────────────────────────────────────────────────

_REF_HEADING_RE = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*\.?\s+)?"
    r"(?:references|bibliography|works cited|literature cited)\s*:?\s*$",
    re.IGNORECASE,
)
_BULLET_RE = re.compile(r"^\s*(?:[-*•▪‣]|\d{1,2}[.)])\s+\S")
_CAPTION_RE = re.compile(
    r"^\s*(?:table|figure|fig\.|appendix|box|plate)\s+\d+[.:)]?\s",
    re.IGNORECASE,
)
_HEADING_RE = re.compile(r"^\s*(?:\d+(?:\.\d+)*\.?\s+)?[A-Z][^\n]{1,90}$")
_TERMINAL_RE = re.compile(r"[.!?][\"'”’)]?\s*$")


def strip_reference_section(text):
    """Drop a trailing reference list.

    Background: Turnitin removes reference lists from scoring; journal-title
    abbreviations and author initials in a bibliography would otherwise
    dominate the sentence splitter and the punctuation counts.
    Design intent: find the last standalone References heading and return
    everything before it.
    Constraints: a heading must be alone on its line. A reference list with
    no heading is not detected; the caller reports the word count dropped so
    the omission is visible.
    """
    lines = text.split("\n")
    for i in range(len(lines) - 1, -1, -1):
        if _REF_HEADING_RE.match(lines[i]):
            return "\n".join(lines[:i]), n_words("\n".join(lines[i + 1:]))
    return text, 0


def prose_view(text):
    """Remove headings, list items and captions, keeping prose paragraphs.

    Background: a heading is not a sentence, and counting it as a five-word
    sentence drags the 10th-percentile sentence length down.
    Design intent: a line is a heading only when it stands alone between
    blank lines, starts with a capital or a section number, is at most 90
    characters and does not end with terminal punctuation. Hard-wrapped
    prose lines fail the blank-line test, so they are kept.
    Constraints: returns counts so the report can show what was removed.
    """
    lines = text.split("\n")
    keep = []
    n_head = n_list = n_cap = 0
    for i, line in enumerate(lines):
        s = line.strip()
        if not s:
            keep.append("")
            continue
        if _BULLET_RE.match(line):
            n_list += 1
            keep.append("")
            continue
        if _CAPTION_RE.match(s):
            n_cap += 1
            keep.append("")
            continue
        prev_blank = i == 0 or not lines[i - 1].strip()
        next_blank = i == len(lines) - 1 or not lines[i + 1].strip()
        if (prev_blank and next_blank and _HEADING_RE.match(s)
                and not _TERMINAL_RE.search(s)):
            n_head += 1
            keep.append("")
            continue
        keep.append(line)
    return "\n".join(keep), n_head, n_list, n_cap


def count_sym_runs(lengths, tolerance=0.2):
    """Count runs of three or more consecutive paragraphs of similar length."""
    runs = 0
    current = 0
    for i in range(1, len(lengths)):
        deviation = abs(lengths[i] - lengths[i - 1]) / max(lengths[i - 1], 1)
        if deviation < tolerance:
            current += 1
        else:
            if current >= 2:
                runs += 1
            current = 0
    if current >= 2:
        runs += 1
    return runs


def mattr(tokens, window=100):
    """Moving-average type-token ratio.

    Background: plain type-token ratio falls with text length, so it cannot
    be compared across documents of different sizes.
    Design intent: average the ratio over sliding windows of fixed size.
    Constraints: below one window it degrades to plain TTR, which is why the
    caller reports the word count alongside it.
    """
    if len(tokens) < window:
        return len(set(tokens)) / max(len(tokens), 1)
    vals = []
    for i in range(0, len(tokens) - window + 1, 10):
        vals.append(len(set(tokens[i:i + window])) / window)
    return sum(vals) / len(vals)


# ─── Word lists ────────────────────────────────────────────────────────────
#
# Sources and tiering are documented in references/en/wordlists.md. The
# three lists used by flagged dimensions were calibrated against the
# thresholds below; changing them invalidates the thresholds.

AI_VOCAB_HIGH = [
    "delve", "delves", "delved", "delving", "tapestry", "testament",
    "underscore", "underscores", "underscored", "underscoring",
    "showcase", "showcases", "showcased", "showcasing",
    "intricate", "intricacies", "intricacy", "intricately",
    "meticulous", "meticulously", "meticulousness",
    "commendable", "commendably", "multifaceted", "nuanced", "nuances",
    "seamless", "seamlessly", "unparalleled", "garner", "garnered",
    "garnering", "bolster", "bolstered", "bolstering", "interplay",
    "elucidate", "elucidates", "elucidating", "elucidation",
    "noteworthy", "invaluable", "vibrant", "pivotal", "realm", "realms",
    "myriad", "plethora", "holistic", "transformative", "groundbreaking",
    "poised", "burgeoning",
]
AI_VOCAB_MID = [
    "foster", "fosters", "fostering", "harness", "harnesses", "harnessing",
    "leverage", "leverages", "leveraging", "leveraged", "crucial",
    "comprehensive", "notable", "notably", "utilize", "utilizes", "utilized",
    "utilizing", "utilization", "cutting-edge", "enhance", "enhances",
    "enhanced", "enhancing", "facilitate", "facilitates", "facilitating",
    "streamline", "streamlined", "streamlining", "robust", "vital",
    "paramount", "synergy", "empower", "empowers", "elevate", "elevates",
    "unlock", "unlocks", "unlocking", "landscape", "navigate", "navigating",
    "journey", "endeavor", "endeavors", "endeavour", "endeavours",
]

AI_PHRASES = [
    "it is important to note", "it is worth noting", "it is worth mentioning",
    "it should be noted", "it is crucial to", "it is essential to",
    "it is clear that", "it is evident that", "it is obvious that",
    "in today's fast-paced world", "in today's digital age",
    "in the ever-evolving", "in the ever-changing", "when it comes to",
    "navigating the landscape", "navigate the complexities",
    "a testament to", "plays a pivotal role", "plays a crucial role",
    "plays a key role", "plays an important role",
    "underscore the importance", "underscores the importance",
    "the transformative power of", "seamless integration",
    "rich tapestry", "treasure trove", "embark on a journey",
    "setting the stage for", "left an indelible mark",
    "stands as a", "serves as a", "acts as a", "functions as a",
    "a wide range of", "a broad range of", "a variety of",
    "in conclusion", "in summary", "in essence", "to summarize",
    "in the realm of", "in the landscape of", "the landscape of",
    "at the forefront of", "a double-edged sword", "paradigm shift",
    "shed light on", "sheds light on", "pave the way for",
    "paves the way for", "paving the way for", "open up new avenues",
    "new avenues for", "hold great promise", "holds great promise",
    "has garnered significant attention", "garnered significant attention",
    "has attracted considerable attention", "of paramount importance",
    "is of great significance", "has profound implications",
    "a comprehensive understanding", "a holistic approach",
    "an integral part of", "an indispensable part of",
    "in light of these findings", "taken together, these",
    "collectively, these findings", "these findings suggest that",
    "further research is needed", "future research should",
    "more research is needed", "warrants further investigation",
    "remains an open question", "remains poorly understood",
    "little is known about", "has been widely used",
    "has been extensively studied", "has attracted much attention",
    "as a result", "as a consequence", "in addition to",
    "on the other hand", "by contrast", "in contrast to",
]

# Sentence-initial connectives that are specifically flagged as LLM habits.
INITIAL_ADVERBS_AI = [
    "moreover", "furthermore", "additionally", "notably", "importantly",
    "crucially", "interestingly", "ultimately", "consequently", "overall",
    "in addition", "in conclusion", "in summary", "in essence",
    "significantly", "remarkably", "surprisingly", "in fact", "indeed",
]
# Ordinary academic connectives, not LLM-specific.
INITIAL_ADVERBS_GEN = [
    "therefore", "thus", "hence", "however", "nevertheless", "nonetheless",
    "meanwhile", "subsequently", "specifically", "particularly", "firstly",
    "secondly", "thirdly", "finally", "lastly", "similarly", "likewise",
    "correspondingly", "conversely", "instead", "further", "also",
    "in contrast", "by contrast", "as a result", "as a consequence",
    "on the other hand", "that is", "for example", "for instance",
    "in other words", "in general", "in practice", "in turn",
    "in particular", "in short",
]

HEDGES = [
    "may", "might", "could", "would", "possibly", "perhaps", "likely",
    "unlikely", "probably", "appear", "appears", "appeared", "seem",
    "seems", "seemed", "suggest", "suggests", "suggested", "indicate",
    "indicates", "indicated", "tend", "tends", "tended", "assume",
    "assumes", "assumed", "estimate", "estimates", "estimated",
    "generally", "typically", "usually", "relatively", "somewhat",
    "slightly", "approximately", "roughly", "almost", "nearly",
    "arguably", "presumably", "plausibly", "conceivably", "potentially",
    "possible", "probable", "presumable", "in general", "in most cases",
    "to some extent", "in part", "partly", "it seems", "it appears",
    "to a certain extent", "broadly", "largely", "mostly", "often",
    "sometimes", "occasionally", "rarely", "seldom",
]

META_FRAMES = [
    "it is important to note", "it is worth noting", "it should be noted",
    "it is worth mentioning", "it is interesting to note",
    "it must be emphasized", "it is necessary to", "it is essential to",
    "it is crucial to", "it is critical to", "it is useful to",
    "it is helpful to", "it is appropriate to", "it is reasonable to",
    "in conclusion", "in summary", "to summarize", "to conclude",
    "in essence", "overall", "ultimately", "all in all", "in short",
    "taken together", "collectively", "in light of these findings",
    "these findings suggest", "these results suggest",
    "these results indicate", "our findings suggest",
]

VAGUE_ATTRIBUTION = [
    "studies show", "studies have shown", "research shows",
    "research suggests", "research indicates", "experts say",
    "experts agree", "experts believe", "it is widely believed",
    "it is generally believed", "it is commonly believed",
    "it is widely accepted", "it is generally accepted",
    "some argue", "some researchers argue", "many believe",
    "many researchers believe", "it has been suggested that",
    "it has been argued that", "it is well known that",
    "it is known that", "there is evidence that",
    "a growing body of", "considerable attention has been",
]

DOWNTONERS = ["barely", "nearly", "hardly", "scarcely", "almost"]

# Kobak et al. 2025, ratio tier r >= 5: rare, high-ratio, decaying.
KOBAK_R1 = [
    "delves", "underscores", "delved", "showcasing", "meticulously", "delve",
    "intricacies", "underscoring", "intricate", "surpassing", "delving",
    "commendable", "underscore", "excels", "garnered", "underscored",
    "intricately", "realm",
]
# Kobak et al. 2025, ratio tier 3 <= r < 5.
KOBAK_R2 = [
    "encompassed", "renowned", "grappling", "groundbreaking", "emphasizing",
    "encompassing", "necessitating", "offering", "revolutionizing",
    "aligning", "revolutionize", "formidable", "showcases", "consolidates",
    "emphasising", "showcased", "surpasses", "bolstering", "comprehending",
    "endeavors", "advancements", "heightened", "expediting", "overlooking",
    "escalating", "notable", "unveiled", "stands", "aiding", "holds",
    "pioneers", "scrutinizing", "emerges", "pinpointed", "fostering",
    "meticulous", "advocating", "adept", "discernible", "leveraging",
    "seamlessly", "encompass", "pivotal",
]
# Kobak et al. 2025, the authors' own ten-word common set.
KOBAK_D1 = [
    "across", "additionally", "comprehensive", "crucial", "enhancing",
    "exhibited", "insights", "notably", "particularly", "within",
]
# Kobak et al. 2025, delta >= 0.010 and replaceable without meaning loss.
KOBAK_D2 = [
    "additionally", "crucial", "exhibited", "insights", "particularly",
    "across", "comprehensive", "enhance", "challenges", "notably",
    "enhancing", "employed", "valuable", "strategies", "remains",
    "highlights", "diverse", "offering", "highlighting", "despite",
    "offers", "promising", "address", "utilizing", "thereby", "aims",
    "distinct", "pivotal", "primarily", "substantial", "effectively",
    "specifically", "potentially", "techniques", "innovative", "elevated",
    "precise", "employing", "enhances", "subsequently", "contributes",
    "prevalent", "facilitating", "poses", "enabling", "elucidate",
    "incorporating", "limitations", "encompassing", "assessments",
    "integrating", "capabilities", "ultimately", "conversely",
    "predominantly", "consequently", "advancing", "leveraging",
    "emphasizes",
]
# Style words from Wikipedia's guide and Liang et al. 2024 that are not in
# Kobak's excess-vocabulary list.
OTHER_SOURCE_WORDS = [
    "tapestry", "testament", "vibrant", "showcase", "intricacy",
    "meticulousness", "commendably", "garner", "elucidation", "foster",
    "fosters", "leverage", "leverages", "leveraged", "myriad", "plethora",
    "holistic", "utilize", "utilizes", "utilization", "cutting-edge",
    "navigate", "navigating", "journey", "bolster", "bolstered",
    "bolstering", "interplay", "multifaceted", "nuanced", "nuance",
    "noteworthy", "invaluable", "unparalleled", "poised", "transformative",
    "harness", "harnesses", "harnessing", "seamless", "burgeoning",
    "paramount", "synergy", "empower", "elevate", "unlock", "streamline",
    "endeavor", "endeavours", "vital", "robust",
]

# Register gates. Kept identical to COLLOQUIAL_TERMS_EN in aigc_scan.py;
# tests assert that the two lists have not drifted apart.
COLLOQUIAL_TERMS_EN = {
    "slang": [
        "gonna", "wanna", "kinda", "gotta", "lemme", "dunno", "y'all", "outta",
        "lotta", "lol", "lmao", "omg", "tbh", "imo", "imho", "btw", "fyi",
        "sus", "lit", "no cap", "cringe", "vibes", "low-key", "lowkey",
        "level up", "bounce ideas", "hit the books", "all-nighter",
        "went nuts",
    ],
    "exclamation": [
        "ugh", "yikes", "oof", "sheesh", "duh", "ouch", "wow", "huh",
    ],
    "conversational": [
        "to be honest", "frankly speaking", "at the end of the day",
        "the thing is", "when it comes to", "long story short",
        "pretty much", "you know", "i mean", "let's wrap this up",
        "that checks out", "think outside the box", "the bottom line is",
        "hands down", "no-brainer", "game changer", "game-changer",
        "comes down to", "a whole nother", "mind you", "go-to",
    ],
    "light": [
        "a lot of", "lots of", "kind of", "sort of", "stuff", "things",
        "really", "basically", "literally", "quite", "huge", "big deal",
        "super", "totally", "definitely", "actually", "figure out",
    ],
}

CONTRACTION_RE = re.compile(
    r"\b\w+n't\b|\b\w+'(?:re|ve|ll)\b|"
    r"\b(?:it|that|there|here|what|let|he|she|who)'s\b|\bi'm\b",
    re.IGNORECASE,
)

LEAKAGE_PATTERNS = [
    ("vendor citation marker",
     r"\boaicite\b|\bturn\d+(?:search|file|news|image|view)\d+\b"
     r"|\bcontentReference\b|\battributableIndex\b|\[cite:\s*\d+\]"
     r"|\[span_\d+\]|\bgrok_card\b|【\d+†[^】]*】|\[attached_file:\d+\]"
     r"|\[web:\d+\]"),
    ("chatbot tracking parameter",
     r"utm_source=(?:openai|chatgpt\.com|copilot\.com)|referrer=grok\.com"),
    ("chatbot leakage phrase",
     r"\bI hope this helps\b|\bCertainly!\s|\bLet me know if\b"
     r"|\bas of my last update\b|\bAs an AI\b|\bI'm sorry, but\b"
     r"|\bI don't have access to\b|\bSure, here's\b"
     r"|\bHere is a comprehensive\b|\bHere's a comprehensive\b"
     r"|\bGreat question\b"),
]
PLACEHOLDER_PATTERNS = [
    ("placeholder citation",
     r"\[(?:insert\s+citation|citation needed|Source|Year|reference|TODO"
     r"|PLACEHOLDER|Name|Author|Title|date|X+)\]"),
    ("placeholder date or URL",
     r"\b20\d\d-xx-xx\b|\bexample\.com/source\d+\b"),
    ("lorem ipsum", r"\blorem ipsum\b"),
]


# ─── Patterns for calibrated dimensions ────────────────────────────────────

IRREGULAR_PARTICIPLES = {
    "been", "borne", "born", "built", "bought", "brought", "caught",
    "chosen", "come", "cut", "dealt", "done", "drawn", "driven", "eaten",
    "fallen", "felt", "fought", "found", "given", "gone", "grown", "heard",
    "held", "hidden", "hit", "hurt", "kept", "known", "laid", "led",
    "left", "lost", "made", "meant", "met", "paid", "put", "read", "run",
    "said", "seen", "sent", "set", "shown", "sold", "spent", "spoken",
    "taken", "taught", "told", "thought", "understood", "won", "worn",
    "written", "withdrawn", "undergone", "undertaken", "overcome",
    "overtaken", "become", "begun", "broken", "frozen", "forgotten",
    "gotten", "risen", "shaken", "stolen", "struck", "sworn", "torn",
    "thrown", "woven", "bitten", "blown", "flown", "forbidden", "forgiven",
    "mistaken", "proven", "ridden", "sunken", "woken", "hung", "sung",
    "spun", "stung", "swung", "clung", "flung", "slung", "strung", "wrung",
    "wound", "bound", "ground", "lit", "quit", "split", "spread", "shed",
    "shut", "burst", "cast", "broadcast", "forecast", "cost", "let", "bet",
    "bid", "wed", "wet", "rid", "slid", "sped", "bled", "bred", "fled",
    "fed", "sat", "stood",
}
# Stative and adjectival participles that follow "be" but are copular rather
# than passive in academic prose. This list is deliberately large and its
# size is baked into the calibrated thresholds; see wordlists.md.
ADJECTIVAL_PARTICIPLES = {
    "based", "interested", "concerned", "involved", "located", "situated",
    "positioned", "oriented", "related", "associated", "correlated",
    "coupled", "aligned", "dedicated", "devoted", "committed", "opposed",
    "accustomed", "pleased", "satisfied", "convinced", "surprised",
    "worried", "confused", "puzzled", "excited", "bored", "tired",
    "married", "alleged", "reputed", "supposed", "aware", "afraid", "sure",
    "certain", "likely", "unlikely", "able", "unable", "willing",
    "unwilling", "ready", "free", "capable", "incapable", "subject",
    "liable", "responsible", "similar", "different", "equal", "equivalent",
    "comparable", "consistent", "compatible", "incompatible", "dependent",
    "independent", "available", "unavailable", "present", "absent",
    "necessary", "possible", "impossible", "difficult", "easy", "hard",
    "true", "false", "clear", "evident", "obvious", "apparent",
    "important", "crucial", "essential", "critical", "vital", "useful",
    "helpful", "relevant", "appropriate", "suitable", "sufficient",
    "adequate", "inadequate", "limited", "unlimited", "bound", "unbound",
    "over", "finished", "completed", "exhausted", "reserved", "detailed",
    "sophisticated", "advanced", "established", "recognized",
    "acknowledged", "accepted", "adopted", "armed", "ashamed", "delighted",
    "disappointed", "embarrassed", "frightened", "frustrated", "honored",
    "honoured", "impressed", "informed", "inspired", "motivated",
    "organized", "organised", "overwhelmed", "prepared", "qualified",
    "relieved", "shocked", "skilled", "talented", "threatened", "united",
    "used", "unaccustomed", "unknown", "well-known", "noted", "stated",
}
# "be + participle + to/as" frames that are copular rather than passive.
COPULAR_FOLLOW = re.compile(r"^\s*(?:to\s+be\b|as\b)", re.IGNORECASE)

# Words ending in -ed that are not participles of a verb in this context.
NON_PARTICIPLE_ED = {
    "bed", "red", "shed", "sled", "speed", "need", "feed", "seed", "weed",
    "bleed", "breed", "creed", "deed", "indeed", "reed", "steed", "hundred",
    "sacred", "wicked", "naked", "ragged", "dogged", "learned", "aged",
    "blessed", "cursed", "beloved", "wretched", "crooked", "jagged",
    "rugged", "kindred", "hatred", "greed", "tweed", "succeed", "proceed",
    "exceed", "screed", "embed", "imbed", "shredded", "unneeded",
}

PASSIVE_RE = re.compile(
    r"\b(am|is|are|was|were|be|been|being)\s+"
    r"(?:(?:not|also|often|always|usually|typically|generally|commonly|"
    r"already|still|only|just|even|then|thus|therefore|however|widely|"
    r"previously|further|directly|carefully|systematically|randomly|"
    r"manually|automatically|explicitly|implicitly|formally|informally|"
    r"subsequently|initially|finally|recently|currently|"
    r"increasingly|frequently|rarely|seldom|never|ever|"
    r"largely|mostly|mainly|partly|fully|completely|entirely|partially|"
    r"well|best|better|far|much|more|less|most|least)\s+)?"
    r"([a-z]+(?:ed|en))\b",
    re.IGNORECASE,
)

NOMINALIZATION_RE = re.compile(
    r"\b[a-z]{3,}(?:tion|sion|ment|ity|ance|ence|ness|ism|ization|isation|"
    r"ability|ibility|ship|dom|age|ure|ings)\b",
    re.IGNORECASE,
)

RULE_OF_THREE_RE = re.compile(
    r"\b[^,;:.!?()\[\]]{2,60},\s+[^,;:.!?()\[\]]{2,60},?\s+(?:and|or)\s+"
    r"[^,;:.!?()\[\]]{2,60}"
)
BALANCED_TRIPLE_RE = re.compile(
    r"\b(\w+(?:\s\w+){0,4}),\s+(\w+(?:\s\w+){0,4}),\s+(?:and|or)\s+"
    r"(\w+(?:\s\w+){0,4})\b"
)

COPULA_AVOID_RE = re.compile(
    r"\b(?:serves?|stands?|acts?|functions?|operates?)\s+as\s+(?:a|an|the)\b|"
    r"\b(?:boasts?|features?|offers?|houses?|showcases?|represents?|marks?)"
    r"\s+(?:a|an|the)\b",
    re.IGNORECASE,
)

NEG_PARALLEL_RE = re.compile(
    r"\bnot\s+(?:just|only|merely|simply)\b[^.!?\n]{0,80}?"
    r"\b(?:but|it'?s|it\s+is)\b|"
    r"\bno\s+[^,.!?\n]{2,40},\s*no\s+[^,.!?\n]{2,40},\s*(?:just|only)\b",
    re.IGNORECASE,
)

FALSE_RANGE_RE = re.compile(
    r"\bfrom\s+(?!\d)([a-z][a-z\s-]{2,30}?)\s+to\s+(?!\d)([a-z][a-z\s-]{2,30}?)\b",
    re.IGNORECASE,
)

IT_CLEFT_RE = re.compile(
    r"\bit\s+(?:is|was|would\s+be|remains|seems|appears)\s+"
    r"(?:important|worth|essential|crucial|necessary|interesting|notable|"
    r"noteworthy|critical|key|clear|evident|obvious|useful|helpful|"
    r"relevant|appropriate|possible|impossible|likely|unlikely|expected|"
    r"surprising|remarkable|significant|vital|imperative|worthwhile|"
    r"arguable|reasonable|fair|plausible|advisable|desirable|beneficial|"
    r"difficult|easy|hard|common|rare|typical|unclear|uncertain)\s+"
    r"(?:to|that|for)\b",
    re.IGNORECASE,
)

ING_TAIL_RE = re.compile(
    r",\s+(?:thus\s+|thereby\s+|ultimately\s+|further\s+)?"
    r"(highlighting|underscoring|emphasizing|emphasising|showcasing|"
    r"demonstrating|indicating|suggesting|revealing|illustrating|"
    r"reinforcing|supporting|contributing\s+to|leading\s+to|resulting\s+in|"
    r"enabling|facilitating|driving|fostering|paving\s+the\s+way\s+for|"
    r"marking|signaling|signalling|reflecting|cementing|solidifying|"
    r"positioning|offering|providing|ensuring|allowing|making\s+it|"
    r"opening\s+up|spurring|bolstering|propelling|catalyzing|catalysing)\b"
    r"[^.!?]*[.!?]?[\"'”’)]?\s*$",
    re.IGNORECASE,
)
ING_TAIL_BROAD_RE = re.compile(r",\s+[a-z]+ing\b[^.!?]*[.!?]?[\"'”’)]?\s*$")

EM_DASH = "—"
EN_DASH = "–"

ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
BIDI_RE = re.compile(r"[\u202a-\u202e\u2066-\u2069]")
SOFT_HYPHEN_RE = re.compile(r"\u00ad")
VARIATION_RE = re.compile(r"[\ufe00-\ufe0f]")
MIXED_TOKEN_RE = re.compile(r"[A-Za-z\u0400-\u04ff\u0370-\u03ff]+")
REPEATED_SPACE_RE = re.compile(r"[^\S\n]{3,}")
TRAILING_SPACE_RE = re.compile(r"[ \t]+$", re.MULTILINE)


def _term_pattern(terms):
    esc = sorted({re.escape(t) for t in terms}, key=len, reverse=True)
    return re.compile(r"\b(?:" + "|".join(esc) + r")\b", re.IGNORECASE)


P_HIGH = _term_pattern(AI_VOCAB_HIGH)
P_MID = _term_pattern(AI_VOCAB_MID)
P_PHRASE = _term_pattern(AI_PHRASES)
P_HEDGE = _term_pattern(HEDGES)
P_META = _term_pattern(META_FRAMES)
P_VAGUE = _term_pattern(VAGUE_ATTRIBUTION)
P_INIT_ADV_AI = _term_pattern(INITIAL_ADVERBS_AI)
P_INIT_ADV_GEN = _term_pattern(INITIAL_ADVERBS_GEN)
P_R_MARK = _term_pattern(KOBAK_R1 + KOBAK_R2)
P_D_MARK = _term_pattern(KOBAK_D1 + KOBAK_D2)
P_OTHER = _term_pattern(OTHER_SOURCE_WORDS)
P_DOWNTONER = _term_pattern(DOWNTONERS)


def _per_1000(count, nw):
    return count / max(nw, 1) * 1000.0


def _unique_hits(pattern, text, limit=25):
    return sorted({h.lower() for h in pattern.findall(text)})[:limit]


def passive_hits(text):
    """Heuristic passive count: be + optional adverb + past participle.

    Background: the measured direction for English is that human academic
    text uses MORE agentless passive than instruction-tuned models, the
    opposite of the Chinese scanner's assumption.
    Design intent: no POS tagger, so the heuristic subtracts a curated list
    of stative participles and copular frames.
    Constraints: the heuristic and its exclusion lists are exactly the ones
    the thresholds were calibrated with. Known false positives include
    "is often the case" and "is even", where the adverb is mistaken for a
    participle. Do not tighten it without recalibrating; see wordlists.md.
    """
    hits = []
    by_agent = 0
    for m in PASSIVE_RE.finditer(text):
        w = m.group(2).lower()
        if w in ADJECTIVAL_PARTICIPLES or w in NON_PARTICIPLE_ED:
            continue
        tail = text[m.end():m.end() + 12]
        if COPULAR_FOLLOW.match(tail) and w in {
                "known", "considered", "regarded", "viewed", "seen", "called",
                "named", "labeled", "labelled", "termed", "defined",
                "described", "classified", "categorized", "used", "thought"}:
            continue
        if w.endswith("ed"):
            stem = w[:-2] if not w.endswith("eed") else w[:-1]
            if len(stem) < 3:
                continue
        hits.append(m.group(0))
        if re.match(r"^\s+by\b", tail):
            by_agent += 1
    return hits, by_agent


def sanitize_check(text):
    """Look for characters that no author types on purpose.

    Background: zero-width characters, homoglyphs and padding are the
    cheapest way to move a detector score, and the literature reports that
    sanitizing them restores detection completely.
    Design intent: this is a defensive check, not an attack. A document that
    changes after sanitization has been tampered with, and the author should
    know.
    Constraints: detection is by regex and Unicode normalization only.
    """
    findings = []
    checks = [
        ("zero-width character", len(ZERO_WIDTH_RE.findall(text))),
        ("bidirectional control character", len(BIDI_RE.findall(text))),
        ("soft hyphen", len(SOFT_HYPHEN_RE.findall(text))),
        ("variation selector", len(VARIATION_RE.findall(text))),
        ("repeated whitespace run", len(REPEATED_SPACE_RE.findall(text))),
        ("trailing whitespace", len(TRAILING_SPACE_RE.findall(text))),
    ]
    mixed = []
    for token in MIXED_TOKEN_RE.findall(text):
        has_latin = any("A" <= c <= "z" for c in token)
        has_other = any(not ("A" <= c <= "z") for c in token)
        if has_latin and has_other:
            mixed.append(token)
    checks.append(("mixed-script word, possible homoglyph", len(mixed)))
    nfkc = unicodedata.normalize("NFKC", text)
    checks.append(("character changed by NFKC normalization",
                   sum(1 for a, b in zip(text, nfkc) if a != b)
                   if len(text) == len(nfkc) else -1))
    for kind, count in checks:
        if count:
            findings.append({"kind": kind, "count": count})
    if mixed:
        findings.append({"kind": "mixed-script samples",
                         "samples": sorted(set(mixed))[:10]})
    return findings


def compute_features(prose, sentences, paragraphs, body, blocks):
    """Compute every raw feature on the prose view of the document.

    Background: the scanner reports a profile, so the raw numbers have to be
    kept separate from the threshold logic.
    Design intent: one pass over the text per pattern family, returning a
    flat dict plus the matched terms for the report.
    Constraints: densities are per 1,000 words of prose, matching the
    calibration. None marks a feature that needs more text than is present.
    """
    nw = max(n_words(prose), 1)
    ns = max(len(sentences), 1)
    f = {
        "words": n_words(prose),
        "sentences": len(sentences),
        "paragraphs": len(paragraphs),
    }
    hits = {}

    lens = [n_words(s) for s in sentences]
    f["sent_mean"] = statistics.mean(lens) if lens else 0.0
    if len(lens) >= 3:
        m = f["sent_mean"]
        sd = statistics.pstdev(lens)
        f["sent_sd"] = sd
        f["sent_cv"] = sd / m if m else 0.0
        srt = sorted(lens)
        f["sent_median"] = statistics.median(lens)
        f["sent_p10"] = srt[int(0.10 * (len(srt) - 1))]
        f["sent_p90"] = srt[int(0.90 * (len(srt) - 1))]
        f["sent_p90_p10"] = f["sent_p90"] / max(f["sent_p10"], 1)
        f["sent_min"] = srt[0]
        f["sent_max"] = srt[-1]
        f["pct_short5"] = sum(1 for x in lens if x < 5) / len(lens)
        f["pct_short8"] = sum(1 for x in lens if x < 8) / len(lens)
        f["pct_long35"] = sum(1 for x in lens if x > 35) / len(lens)
        diffs = [abs(lens[i] - lens[i - 1]) for i in range(1, len(lens))]
        f["adj_diff_mean"] = statistics.mean(diffs)
        f["adj_diff_rel"] = f["adj_diff_mean"] / m if m else 0.0
    else:
        for k in ("sent_sd", "sent_cv", "sent_median", "sent_p10", "sent_p90",
                  "sent_p90_p10", "sent_min", "sent_max", "pct_short5",
                  "pct_short8", "pct_long35", "adj_diff_mean", "adj_diff_rel"):
            f[k] = None

    plens = [n_words(p) for p in paragraphs]
    if len(plens) >= 3:
        pm = statistics.mean(plens)
        f["para_mean"] = pm
        f["para_sd"] = statistics.pstdev(plens)
        f["para_cv"] = f["para_sd"] / pm if pm else 0.0
        f["para_sym_runs"] = count_sym_runs(plens)
    else:
        for k in ("para_mean", "para_sd", "para_cv", "para_sym_runs"):
            f[k] = None

    f["comma_per_sent"] = prose.count(",") / ns
    f["semicolon_per_1000"] = _per_1000(prose.count(";"), nw)
    f["colon_per_1000"] = _per_1000(prose.count(":"), nw)
    f["paren_per_1000"] = _per_1000(prose.count("("), nw)
    f["question_per_1000"] = _per_1000(prose.count("?"), nw)
    f["exclamation_hits"] = prose.count("!")
    f["whitespace_ratio"] = (
        sum(1 for c in body if c.isspace()) / max(len(body), 1)
    )

    em = prose.count(EM_DASH)
    spaced = len(re.findall(r"\s" + EM_DASH + r"\s", prose))
    f["emdash_per_1000"] = _per_1000(em, nw)
    f["spaced_emdash_share"] = spaced / em if em else 0.0
    f["endash_per_1000"] = _per_1000(prose.count(EN_DASH), nw)

    init_ai = init_gen = 0
    for s in sentences:
        head = s.lstrip("\"'(“‘[")
        if P_INIT_ADV_AI.match(head):
            init_ai += 1
        if P_INIT_ADV_GEN.match(head):
            init_gen += 1
    f["init_adv_ai_per_1000"] = _per_1000(init_ai, nw)
    f["init_adv_gen_per_1000"] = _per_1000(init_gen, nw)

    f["ai_high_hits"] = len(P_HIGH.findall(prose))
    f["ai_high_per_1000"] = _per_1000(f["ai_high_hits"], nw)
    f["ai_mid_per_1000"] = _per_1000(len(P_MID.findall(prose)), nw)
    f["ai_phrase_per_1000"] = _per_1000(len(P_PHRASE.findall(prose)), nw)
    f["hedge_per_1000"] = _per_1000(len(P_HEDGE.findall(prose)), nw)
    f["meta_hits"] = len(P_META.findall(prose))
    f["meta_per_1000"] = _per_1000(f["meta_hits"], nw)
    f["vague_per_1000"] = _per_1000(len(P_VAGUE.findall(prose)), nw)
    f["r_markers_per_1000"] = _per_1000(len(P_R_MARK.findall(prose)), nw)
    f["delta_markers_per_1000"] = _per_1000(len(P_D_MARK.findall(prose)), nw)
    f["other_markers_per_1000"] = _per_1000(len(P_OTHER.findall(prose)), nw)
    f["downtoner_per_1000"] = _per_1000(len(P_DOWNTONER.findall(prose)), nw)
    f["contraction_hits"] = len(CONTRACTION_RE.findall(prose))

    ph, ph_by = passive_hits(prose)
    f["passive_per_1000"] = _per_1000(len(ph), nw)
    f["passive_by_per_1000"] = _per_1000(ph_by, nw)

    f["nominal_per_1000"] = _per_1000(len(NOMINALIZATION_RE.findall(prose)), nw)
    f["r3_per_1000"] = _per_1000(len(RULE_OF_THREE_RE.findall(prose)), nw)
    f["r3_balanced_per_1000"] = _per_1000(
        len(BALANCED_TRIPLE_RE.findall(prose)), nw)
    f["copula_avoid_per_1000"] = _per_1000(
        len(COPULA_AVOID_RE.findall(prose)), nw)
    f["neg_parallel_per_1000"] = _per_1000(
        len(NEG_PARALLEL_RE.findall(prose)), nw)
    f["false_range_per_1000"] = _per_1000(
        len(FALSE_RANGE_RE.findall(prose)), nw)
    f["it_cleft_per_1000"] = _per_1000(len(IT_CLEFT_RE.findall(prose)), nw)

    f["ing_tail_per_sent"] = (
        sum(1 for s in sentences if ING_TAIL_RE.search(s)) / ns
    )
    f["ing_tail_broad_per_sent"] = (
        sum(1 for s in sentences if ING_TAIL_BROAD_RE.search(s)) / ns
    )
    f["that_subject_per_1000"] = _per_1000(
        sum(1 for s in sentences if re.match(r"^That\s+[a-z]", s)), nw)

    toks = [t.lower() for t in ALPHA_WORD_RE.findall(prose)]
    f["ttr"] = len(set(toks)) / max(len(toks), 1)
    f["mattr100"] = mattr(toks, 100)
    f["mattr50"] = mattr(toks, 50)
    f["hapax_ratio"] = (
        sum(1 for _, c in Counter(toks).items() if c == 1) / max(len(toks), 1)
    )
    tri = Counter(tuple(toks[i:i + 3]) for i in range(len(toks) - 2))
    f["trigram_top5_share"] = (
        sum(c for _, c in tri.most_common(5)) / max(len(toks), 1)
    )
    f["long_token_ratio"] = (
        sum(1 for t in toks if len(t) >= 10) / max(len(toks), 1)
    )

    wtoks = WORD_RE.findall(prose)
    f["numeric_token_ratio"] = (
        sum(1 for t in wtoks if any(c.isdigit() for c in t))
        / max(len(wtoks), 1)
    )
    f["first_person_per_1000"] = _per_1000(
        len(re.findall(r"\b(?:we|our|us|i|my)\b", prose, re.IGNORECASE)), nw)

    n_head, n_list, n_cap = blocks
    body_words = max(n_words(body), 1)
    f["headings_per_1000"] = _per_1000(n_head, body_words)
    f["list_items_per_1000"] = _per_1000(n_list, body_words)
    f["captions_per_1000"] = _per_1000(n_cap, body_words)

    leakage = []
    for kind, pattern in LEAKAGE_PATTERNS:
        for m in re.finditer(pattern, prose, re.IGNORECASE):
            leakage.append({"kind": kind, "text": m.group(0)[:80]})
    placeholders = []
    for kind, pattern in PLACEHOLDER_PATTERNS:
        for m in re.finditer(pattern, prose, re.IGNORECASE):
            placeholders.append({"kind": kind, "text": m.group(0)[:80]})
    f["leakage_hits"] = len(leakage)
    f["placeholder_hits"] = len(placeholders)

    colloquial = {}
    hard = light = 0
    for tier, terms in COLLOQUIAL_TERMS_EN.items():
        found = _term_pattern(terms).findall(prose)
        colloquial[tier] = sorted({h.lower() for h in found})
        if tier == "light":
            light += len(found)
        else:
            hard += len(found)
    f["colloquial_hard_hits"] = hard
    f["colloquial_light_hits"] = light

    hits["ai_high"] = _unique_hits(P_HIGH, prose)
    hits["ai_mid"] = _unique_hits(P_MID, prose)
    hits["ai_phrases"] = _unique_hits(P_PHRASE, prose)
    hits["meta_frames"] = _unique_hits(P_META, prose)
    hits["vague_attribution"] = _unique_hits(P_VAGUE, prose)
    hits["r_markers"] = _unique_hits(P_R_MARK, prose)
    hits["delta_markers"] = _unique_hits(P_D_MARK, prose)
    hits["other_markers"] = _unique_hits(P_OTHER, prose)
    hits["contractions"] = sorted(
        {m.group(0).lower() for m in CONTRACTION_RE.finditer(prose)})[:25]
    hits["colloquial"] = colloquial
    hits["leakage"] = leakage[:20]
    hits["placeholders"] = placeholders[:20]
    return f, hits


# ─── Dimension registry ────────────────────────────────────────────────────

GROUPS = {
    "A": "Sentence-length distribution",
    "B": "Paragraph structure",
    "C": "Structural density",
    "D": "Lexical and syntactic",
    "E": "Leakage and placeholders",
    "F": "Register gates",
    "X": "Context, never flagged",
}

# thr maps a genre to (operator, value). "abs" serves abstracts and blocks.
# severity: flag, soft, violation, advisory, context.
DIMENSIONS = [
    dict(key="sent_cv", group="A", label="Sentence-length CV", unit="ratio",
         direction="AI text lower", severity="flag", needs="sent12",
         thr={"abs": ("lt", 0.21), "full": ("lt", 0.40)},
         ref="human p10: abstracts 0.21, full papers 0.40",
         basis="1,636 human RAID abstracts; 25 arXiv cs.CL full papers",
         edit="Vary sentence length. Merge some short sentences and split some "
              "long ones at a clause boundary. Aim for 0.45 to 0.55, not higher."),
    dict(key="sent_p10", group="A", label="10th-percentile sentence length",
         unit="words", direction="AI text higher", severity="flag",
         needs="sent12",
         thr={"abs": ("gt", 18), "full": ("gt", 13)},
         ref="human p90: abstracts 18 words, full papers 13 words",
         basis="same corpora",
         edit="Short sentences are missing. Break a few long sentences at a "
              "clause boundary so the text has some 6 to 10 word sentences."),
    dict(key="sent_p90_p10", group="A", label="Sentence-length spread p90/p10",
         unit="ratio", direction="AI text narrower", severity="flag",
         needs="sent12",
         thr={"abs": ("lt", 1.61), "full": ("lt", 2.80)},
         ref="human p10: abstracts 1.61, full papers 2.80",
         basis="same corpora",
         edit="The shortest and longest sentences are too close in length. "
              "Add a short sentence where the argument lands, and let one "
              "sentence run long where the qualification is complex."),
    dict(key="adj_diff_rel", group="A", label="Adjacent-sentence length change",
         unit="ratio", direction="AI text lower", severity="flag",
         needs="sent12",
         thr={"abs": ("lt", 0.233), "full": ("lt", 0.441)},
         ref="human p10: abstracts 0.233, full papers 0.441",
         basis="same corpora",
         edit="Consecutive sentences have nearly the same length. Alternate: "
              "a long sentence, then a short one, then a medium one."),
    dict(key="sent_mean", group="A", label="Mean sentence length",
         unit="words", direction="genre dependent", severity="context",
         thr={}, ref="journal articles average 30.5 words; writing guides "
         "recommend 15 to 20",
         basis="2026 Frontiers corpus of research articles"),

    dict(key="para_cv", group="B", label="Paragraph-length CV", unit="ratio",
         direction="AI text lower", severity="flag", needs="para5",
         thr={"full": ("lt", 0.47)},
         ref="human full papers p10 0.47", basis="25 arXiv cs.CL full papers",
         edit="Paragraphs are too similar in length. Expand the one with the "
              "most to say and compress the one with the least."),
    dict(key="para_sym_runs", group="B",
         label="Runs of 3+ similar-length paragraphs", unit="count",
         direction="AI text more", severity="flag", needs="para5",
         thr={"full": ("ge", 5)},
         ref="human full papers p50 2 runs, p90 4", basis="same corpus",
         edit="Break the symmetry: split one paragraph into two and merge "
              "two others."),
    dict(key="para_mean", group="B", label="Mean paragraph length",
         unit="words", direction="surface feature", severity="context",
         thr={}, ref="paragraph count and length are top surface features "
         "in the EMNLP 2026 formatting study", basis="surface-form block"),

    dict(key="meta_per_1000", group="C", label="Meta-discourse frames",
         unit="per 1000 words", direction="AI text higher", severity="flag",
         count_key="meta_hits",
         thr={"abs": ("ge", 1), "full": ("gt", 1.0)},
         ref="fires in 5% of human abstracts against 24% of machine abstracts",
         basis="RAID abstracts",
         edit="Delete the frame and keep the claim. 'It is important to note "
              "that X' becomes 'X'. Keep signposting only where it tells the "
              "reader what is coming."),
    dict(key="init_adv_ai_per_1000", group="C",
         label="Sentence-initial LLM connectives", unit="per 1000 words",
         direction="AI text higher", severity="flag",
         thr={"abs": ("gt", 5.9), "full": ("gt", 2.0)},
         ref="human p90: abstracts 5.9, full papers 2.0", basis="same corpora",
         edit="Vary the openers. Replace 'Moreover', 'Furthermore', "
              "'Additionally', 'Notably', 'Crucially', 'Ultimately' and "
              "'In conclusion' with the logical relation the sentence "
              "actually has, or start with the subject."),
    dict(key="init_adv_gen_per_1000", group="C",
         label="Sentence-initial ordinary connectives", unit="per 1000 words",
         direction="AI text lower", severity="soft",
         thr={"abs": ("lt", 1.0), "full": ("lt", 0.4)},
         ref="human p10: abstracts 1.0, full papers 0.4", basis="same corpora",
         edit="The text has almost no ordinary transitions. Where the logic "
              "turns, use 'however', 'therefore', 'for example' or "
              "'in contrast'."),
    dict(key="ing_tail_per_sent", group="C",
         label="Sentence-final participial tails", unit="share of sentences",
         direction="AI text higher", severity="flag",
         thr={"abs": ("gt", 0.03), "full": ("gt", 0.031)},
         ref="fires in 7% of human abstracts against 19% of machine abstracts",
         basis="RAID abstracts; Reinhart et al. 2025 measured participial "
               "clauses at 2 to 5 times the human rate",
         edit="Turn the tail into its own sentence or delete it. "
              "', highlighting the importance of X' becomes 'This shows X.' "
              "or nothing."),
    dict(key="colon_per_1000", group="C", label="Colons",
         unit="per 1000 words", direction="AI text higher", severity="flag",
         thr={"abs": ("gt", 6.4), "full": ("gt", 9.8)},
         ref="human p90: abstracts 6.4, full papers 9.8", basis="same corpora",
         edit="Break up colon enumerations. Write the items as a sentence, "
              "or split the list across two sentences."),
    dict(key="r3_per_1000", group="C", label="'A, B, and C' triples",
         unit="per 1000 words", direction="AI text higher", severity="flag",
         thr={"abs": ("gt", 16.1), "full": ("gt", 14.8)},
         ref="human p90: abstracts 16.1, full papers 14.8", basis="same corpora",
         edit="Break symmetric triples into two items or four, or drop the "
              "conjunction and write the items as separate clauses."),
    dict(key="r3_balanced_per_1000", group="C",
         label="Balanced triples", unit="per 1000 words",
         direction="AI text higher", severity="flag",
         thr={"abs": ("gt", 5.5), "full": ("gt", 8.3)},
         ref="human p90: abstracts 5.5, full papers 8.3", basis="same corpora",
         edit="The three items have the same shape. Make one item a clause "
              "and the others phrases, or cut one."),
    dict(key="copula_avoid_per_1000", group="C", label="Copula avoidance",
         unit="per 1000 words", direction="AI text higher", severity="flag",
         thr={"abs": ("gt", 0.7), "full": ("gt", 0.68)},
         ref="human p90: abstracts 0.7, full papers 0.68", basis="same corpora",
         edit="Use 'is', 'are' and 'has' where the sentence means it. "
              "'serves as a bridge' becomes 'is a bridge'."),
    dict(key="neg_parallel_per_1000", group="C", label="Negative parallelism",
         unit="per 1000 words", direction="AI text higher", severity="flag",
         thr={"abs": ("gt", 0.5), "full": ("gt", 0.26)},
         ref="human p90: abstracts 0.5, full papers 0.26", basis="same corpora",
         edit="State the positive claim directly. 'Not only X but also Y' "
              "becomes two sentences, or 'X and Y'."),
    dict(key="false_range_per_1000", group="C", label="False ranges",
         unit="per 1000 words", direction="AI text higher", severity="flag",
         thr={"abs": ("gt", 1.0), "full": ("gt", 0.85)},
         ref="human p90: abstracts 1.0, full papers 0.85", basis="same corpora",
         edit="Replace 'from X to Y' with the actual scope, or list the "
              "items."),
    dict(key="it_cleft_per_1000", group="C", label="'It is ADJ to/that' frames",
         unit="per 1000 words", direction="AI text higher", severity="soft",
         thr={"abs": ("any", 1), "full": ("any", 1)},
         ref="essentially absent in both classes", basis="same corpora",
         edit="Delete the frame and keep the claim."),
    dict(key="comma_per_sent", group="C", label="Commas per sentence",
         unit="per sentence", direction="AI text lower in abstracts, higher "
         "in full papers", severity="flag",
         thr={"abs": ("lt", 0.43), "full": ("gt", 2.13)},
         ref="human p10 abstracts 0.43; human p90 full papers 2.13",
         basis="same corpora",
         edit="In an abstract this means sentences are unusually short and "
              "comma-free. In a full paper it means sentences carry too many "
              "commas; split at clause boundaries."),
    dict(key="paren_per_1000", group="C", label="Parentheses",
         unit="per 1000 words", direction="AI text lower", severity="soft",
         thr={"abs": ("lt", 1.0)},
         ref="human p10 abstracts 1.0", basis="RAID abstracts",
         edit="Parentheses are nearly absent. Use them for a citation, a "
              "statistic or an aside where one belongs."),
    dict(key="semicolon_per_1000", group="C", label="Semicolons",
         unit="per 1000 words", direction="no signal", severity="context",
         thr={}, ref="human full papers p50 4.0, p90 9.5",
         basis="25 arXiv cs.CL full papers"),

    dict(key="passive_per_1000", group="D", label="Passive constructions",
         unit="per 1000 words", direction="AI text lower", severity="flag",
         thr={"abs": ("lt", 4.2), "full": ("lt", 3.4)},
         ref="human p25 abstracts 4.2; human p10 full papers 3.4",
         basis="RAID abstracts; Reinhart et al. 2025 measured GPT-4o's "
               "agentless passive at about half the human rate",
         edit="Low passive density is only a signal outside Methods. Check "
              "the section first: Methods passive is conventional and must "
              "stay."),
    dict(key="hedge_per_1000", group="D", label="Hedging devices",
         unit="per 1000 words", direction="AI text lower", severity="flag",
         thr={"abs": ("lt", 2.0), "full": ("lt", 2.0)},
         ref="human p10 2.0", basis="RAID abstracts",
         edit="Add precise hedges where a claim is stronger than its "
              "evidence: 'may', 'suggests', 'in these conditions'. Do not "
              "add generic ones such as 'it could be argued'."),
    dict(key="nominal_per_1000", group="D", label="Nominalizations",
         unit="per 1000 words", direction="outside the human band",
         severity="flag", needs="words400",
         thr={"full": ("band", (38.6, 87.0))},
         ref="human full papers p10 38.6, p90 87.0",
         basis="25 arXiv cs.CL full papers",
         edit="Outside the band for full papers. Too few: prefer nouns to "
              "verb-heavy clauses. Too many: turn some abstract nouns back "
              "into verbs."),
    dict(key="ai_phrase_per_1000", group="D", label="Phrase templates",
         unit="per 1000 words", direction="AI text higher", severity="flag",
         thr={"abs": ("gt", 3.9), "full": ("gt", 0.76)},
         ref="human p90: abstracts 3.9, full papers 0.76", basis="same corpora",
         edit="Replace the template with a direct statement. See "
              "references/en/replacement-tables.md."),
    dict(key="ai_high_per_1000", group="D", label="Kobak high-tier style words",
         unit="per 1000 words", direction="AI text higher in 2023 to 2024",
         severity="flag", count_key="ai_high_hits",
         thr={"abs": ("ge", 1), "full": ("ge", 1)},
         ref="human full papers p90 0.00; no signal on 2023-era abstracts",
         basis="Kobak et al. 2025; the delve signal has decayed since 2024",
         edit="Replace or delete. On 2026-model text these words are a style "
              "signal, not a detection signal."),
    dict(key="ai_mid_per_1000", group="D", label="Kobak mid-tier words",
         unit="per 1000 words", direction="AI text higher", severity="flag",
         thr={"abs": ("gt", 6.6), "full": ("gt", 4.5)},
         ref="human p90: abstracts 6.6, full papers 4.5", basis="same corpora",
         edit="Replace with plainer, more precise words. 'leverage' and "
              "'utilize' become 'use'; 'robust' becomes the specific "
              "property."),
    dict(key="mattr100", group="D",
         label="Moving-average type-token ratio, 100-word window",
         unit="ratio", direction="length dependent", severity="flag",
         needs="words400", thr={"full": ("lt", 0.70)},
         ref="human full papers p10 0.70",
         basis="25 arXiv cs.CL full papers; sign flips with length matching",
         edit="Vocabulary is more repetitive than published prose at this "
              "length. Reuse the established term instead of finding a "
              "second name for it."),
    dict(key="vague_per_1000", group="D", label="Unsourced appeals to authority",
         unit="per 1000 words", direction="needs a citation check",
         severity="advisory", thr={},
         ref="absent in RAID abstracts", basis="phrase list",
         edit="Pair each hit with the sentence's citation. If there is none, "
              "give a source or delete the appeal."),
    dict(key="r_markers_per_1000", group="D",
         label="Kobak ratio-tier markers", unit="per 1000 words",
         direction="dating evidence, decaying", severity="advisory", thr={},
         ref="ratio tier r >= 3", basis="Kobak et al. 2025 recomputed tiers",
         edit="These words date a text to 2023 to 2024 model output. Replace "
              "them for style; do not expect a score change."),
    dict(key="delta_markers_per_1000", group="D",
         label="Kobak delta-tier markers", unit="per 1000 words",
         direction="still growing", severity="advisory", thr={},
         ref="delta tier, ten-word common set plus replaceable words",
         basis="Kobak et al. 2025 recomputed tiers",
         edit="High density of 'crucial', 'comprehensive', 'insights', "
              "'notably', 'particularly' reads as template prose. Cut the "
              "ones that add nothing."),
    dict(key="other_markers_per_1000", group="D",
         label="Other-source style words", unit="per 1000 words",
         direction="style signal", severity="advisory", thr={},
         ref="not in Kobak's list", basis="Wikipedia guide; Liang et al. 2024",
         edit="Replace for style. These words are not in the excess-vocabulary "
              "list and carry no measured detection signal."),
    dict(key="that_subject_per_1000", group="D",
         label="'That' clauses as sentence subject", unit="per 1000 words",
         direction="AI text higher", severity="advisory", thr={},
         ref="2.6 times the human rate", basis="Reinhart et al. 2025, PNAS",
         edit="Start the sentence with the subject of the claim instead of "
              "'That ...'."),
    dict(key="downtoner_per_1000", group="D", label="Downtoners",
         unit="per 1000 words", direction="model specific", severity="advisory",
         thr={}, ref="GPT-4o above human rate, Llama 3 below",
         basis="Reinhart et al. 2025, PNAS",
         edit="Flag only in clusters. A single 'nearly' is ordinary."),
    dict(key="ing_tail_broad_per_sent", group="D",
         label="Any sentence-final ', -ing' clause", unit="share of sentences",
         direction="AI text higher", severity="advisory", thr={},
         ref="2 to 5 times the human rate for participial clauses",
         basis="Reinhart et al. 2025, PNAS",
         edit="Check whether the clause adds information. If not, delete it."),
    dict(key="first_person_per_1000", group="D", label="First-person pronouns",
         unit="per 1000 words", direction="register feature",
         severity="context", thr={},
         ref="discipline dependent", basis="style guides",
         edit="Never edit this to chase a score. Many venues require an "
              "impersonal voice."),
    dict(key="numeric_token_ratio", group="D", label="Numeric token ratio",
         unit="ratio", direction="lower scores in detector-flagged text",
         severity="context", thr={},
         ref="correlates negatively with detector score; low in humanities",
         basis="Karr et al. 2026, 642 published abstracts",
         edit="Context only. Never add numbers to a paper to change this."),

    dict(key="leakage_hits", group="E", label="Chatbot or citation-tool artifacts",
         unit="count", direction="no human types these", severity="flag",
         thr={"abs": ("any", 1), "full": ("any", 1)},
         ref="zero in human text", basis="vendor citation markers and "
         "tracking parameters",
         edit="Remove the artifact. It is a leftover from a chatbot or a "
              "citation tool and is unambiguous evidence of machine "
              "processing."),
    dict(key="placeholder_hits", group="E", label="Placeholder markup",
         unit="count", direction="no human ships these", severity="flag",
         thr={"abs": ("any", 1), "full": ("any", 1)},
         ref="zero in human text", basis="placeholder patterns",
         edit="Fill in the real citation, date or name, or delete the "
              "placeholder."),

    dict(key="contraction_hits", group="F", label="Contractions",
         unit="count", direction="register violation", severity="violation",
         thr={"abs": ("any", 1), "full": ("any", 1)},
         ref="human full papers p90 0.00", basis="APA, MLA and Chicago "
         "forbid contractions in formal prose",
         edit="Expand every contraction. Academic English does not use them "
              "outside quotations."),
    dict(key="colloquial_hard_hits", group="F",
         label="Slang, exclamation and conversational phrases", unit="count",
         direction="register violation", severity="violation",
         thr={"abs": ("any", 1), "full": ("any", 1)},
         ref="zero in human academic text", basis="writing-centre lists",
         edit="Replace with the formal equivalent. These are the phrases an "
              "over-eager editor introduces."),
    dict(key="colloquial_light_hits", group="F",
         label="Light informal wording", unit="count",
         direction="register drift", severity="soft",
         thr={"abs": ("any", 1), "full": ("any", 1)},
         ref="some are ordinary in humanities prose", basis="writing-centre "
         "lists",
         edit="Check each in context. 'a lot of' and 'figure out' should go; "
              "'actually' and 'quite' may be the author's voice."),
    dict(key="exclamation_hits", group="F", label="Exclamation marks",
         unit="count", direction="register violation", severity="violation",
         thr={"abs": ("any", 1), "full": ("any", 1)},
         ref="zero in human academic text", basis="register floor",
         edit="Delete the exclamation mark."),
    dict(key="pct_short5", group="F", label="Sentences under 5 words",
         unit="share of sentences", direction="human marker", severity="context",
         thr={},
         ref="AI text has fewer short sentences than human text",
         basis="sentence-length distribution",
         edit="Never edit this down. Short sentences are a human feature; "
              "only join a fragment that is not a complete sentence."),
    dict(key="emdash_per_1000", group="F", label="Em dashes",
         unit="per 1000 words", direction="style", severity="soft",
         thr={"abs": ("gt", 2.0), "full": ("gt", 2.1)},
         ref="human full papers p90 2.09; near zero in abstracts",
         basis="25 arXiv cs.CL full papers",
         edit="Em dashes are overused relative to published academic prose. "
              "Replace most with commas, semicolons or parentheses."),
    dict(key="question_per_1000", group="F", label="Question marks",
         unit="per 1000 words", direction="register feature",
         severity="context", thr={},
         ref="rare in STEM, acceptable in humanities", basis="style guides",
         edit="Context only. A research question is legitimate; a rhetorical "
              "question in a results section is not."),

    dict(key="long_token_ratio", group="X", label="Long-token ratio, 10+ characters",
         unit="ratio", direction="higher in detector-flagged text",
         severity="context", thr={},
         ref="correlates with higher detector scores; high in humanities by "
         "construction",
         basis="Karr et al. 2026, 642 published abstracts",
         edit="Never edit this down. It is a property of the discipline."),
    dict(key="ttr", group="X", label="Type-token ratio", unit="ratio",
         direction="length dependent", severity="context", thr={},
         ref="falls with text length", basis="standard measure",
         edit="Context only."),
    dict(key="trigram_top5_share", group="X",
         label="Share of tokens in the 5 most frequent trigrams", unit="ratio",
         direction="length dependent", severity="context", thr={},
         ref="confounded by length", basis="scanner calibration",
         edit="Context only."),
    dict(key="headings_per_1000", group="B", label="Headings",
         unit="per 1000 words", direction="surface feature", severity="soft",
         needs="para5", thr={"full": ("gt", 11)},
         ref="human full papers p50 6.7, p90 10.9", basis="25 arXiv cs.CL "
         "full papers",
         edit="More headings than published prose at this length. Merge the "
              "thin ones into the paragraph that follows."),
    dict(key="list_items_per_1000", group="B", label="List items",
         unit="per 1000 words", direction="surface feature", severity="soft",
         needs="para5", thr={"full": ("gt", 21)},
         ref="human full papers p50 11.4, p90 21.2", basis="same corpus",
         edit="More bullets than published prose at this length. Convert "
              "list items that carry an argument into sentences. Do not do "
              "this to move text out of a detector's denominator."),
    dict(key="whitespace_ratio", group="X", label="Whitespace ratio",
         unit="ratio", direction="surface feature", severity="context",
         thr={}, ref="surface feature", basis="EMNLP 2026 formatting study",
         edit="Context only."),
]

FLOOR_WORDS = {"full": 300, "abstract": 150, "block": 150}
BLOCK_GROUPS = {"C", "E", "F"}


def _thr_key(genre):
    return "full" if genre == "full" else "abs"


def _thr_text(op, value):
    if op == "lt":
        return "< %s" % value
    if op == "gt":
        return "> %s" % value
    if op == "ge":
        return ">= %s" % value
    if op == "le":
        return "<= %s" % value
    if op == "band":
        return "< %s or > %s" % (value[0], value[1])
    if op == "any":
        return "any hit"
    raise ValueError(op)


def _violates(op, value, thr):
    if op == "lt":
        return value < thr
    if op == "gt":
        return value > thr
    if op == "ge":
        return value >= thr
    if op == "le":
        return value <= thr
    if op == "band":
        return value < thr[0] or value > thr[1]
    if op == "any":
        return value >= 1
    raise ValueError(op)


def _fmt(value, unit):
    if value is None:
        return "n/a"
    if unit in ("ratio", "share", "share of sentences"):
        return "%.3f" % value
    if unit in ("per 1000 words", "per sentence"):
        return "%.2f" % value
    if unit == "words":
        return "%.1f" % value
    if unit == "count":
        return "%d" % value
    return "%.3f" % value


def _needs_met(needs, f, paragraphs_reliable):
    if not needs:
        return True
    if needs == "sent12":
        return f["sentences"] >= 12
    if needs == "para5":
        return paragraphs_reliable
    if needs == "words400":
        return f["words"] >= 400
    return True


def evaluate(f, genre, paragraphs_reliable):
    """Turn raw features into dimension records.

    Background: the report must distinguish "still looks machine-made" from
    "an editor pushed the register too far" from "normal for this field".
    Design intent: one record per dimension with an explicit status.
    Constraints: a dimension without a threshold for the genre, or whose
    sample requirement is not met, is reported as context and never counted.
    """
    records = []
    for spec in DIMENSIONS:
        key = spec["key"]
        value = f.get(key)
        record = {
            "key": key,
            "group": spec["group"],
            "label": spec["label"],
            "unit": spec["unit"],
            "direction": spec["direction"],
            "severity": spec["severity"],
            "value": value,
            "threshold": None,
            "human_ref": spec["ref"],
            "basis": spec["basis"],
            "edit": spec.get("edit"),
            "status": "context",
        }
        thr = None if genre == "short" else spec["thr"].get(_thr_key(genre))
        if value is None or spec["severity"] in ("context", "advisory"):
            record["status"] = spec["severity"] if spec["severity"] == "advisory" else "context"
        elif thr is None:
            record["status"] = "context"
        elif genre == "block" and spec["group"] not in BLOCK_GROUPS:
            record["status"] = "context"
        elif not _needs_met(spec.get("needs"), f, paragraphs_reliable):
            record["status"] = "context"
        else:
            op, thr_value = thr
            check_value = f[spec["count_key"]] if "count_key" in spec else value
            if "count_key" in spec and op in ("ge", "any") and thr_value == 1:
                record["threshold"] = "any hit"
            else:
                record["threshold"] = _thr_text(op, thr_value)
            if _violates(op, check_value, thr_value):
                record["status"] = spec["severity"]
            else:
                record["status"] = "ok"
        records.append(record)
    return records


def scan(text, genre="auto"):
    """Run the full scan and return a JSON-serializable result.

    Background: the CLI, the tests and the skill's own instructions all
    consume the same structure.
    Design intent: keep measurement, thresholding and reporting separate.
    Constraints: never writes to disk. Returns an error record for
    non-English text instead of raising, so callers can print a message.
    """
    if not text.strip():
        return {"error": "empty", "message": "The file is empty."}
    if detect_language(text) != "en":
        return {"error": "not_english",
                "message": "This text is not English-dominant. Use "
                           "scripts/aigc_scan.py for Chinese text."}

    body, ref_words = strip_reference_section(text)
    prose, n_head, n_list, n_cap = prose_view(body)
    paragraphs = split_paragraphs(prose)
    sentences = []
    for para in paragraphs:
        sentences.extend(split_sentences(para))
    paragraphs_reliable = len(paragraphs) >= 5

    f, hits = compute_features(prose, sentences, paragraphs, body,
                               (n_head, n_list, n_cap))

    if genre == "auto":
        # The abstract thresholds were calibrated on abstracts with a median
        # of 177 words, so a real abstract of 150 to 300 words must fall in
        # that set rather than below every floor.
        if f["words"] >= 400:
            genre = "full"
        elif f["words"] >= 150:
            genre = "abstract"
        else:
            genre = "short"
    floor = FLOOR_WORDS.get(genre, 10 ** 9)
    below_floor = f["words"] < floor

    records = evaluate(f, genre if not below_floor else "short",
                       paragraphs_reliable)
    sanitization = sanitize_check(body)

    counts = Counter(r["status"] for r in records)
    scored = sum(counts[s] for s in ("flag", "soft", "ok", "violation"))
    edit_targets = []
    order = {"flag": 0, "violation": 1, "soft": 2}
    for r in sorted((r for r in records if r["status"] in order),
                    key=lambda r: (order[r["status"]], r["group"], r["key"])):
        edit_targets.append({
            "dimension": r["key"],
            "label": r["label"],
            "status": r["status"],
            "value": r["value"],
            "unit": r["unit"],
            "action": r["edit"],
        })
    for finding in sanitization:
        edit_targets.append({
            "dimension": "sanitization",
            "label": finding["kind"],
            "status": "tamper",
            "value": finding["count"],
            "unit": "count",
            "action": "These characters are invisible to a reader and are a "
                      "known way to move a detector score. Remove them.",
        })

    return {
        "tool": "aigc_scan_en",
        "version": VERSION,
        "notice": NOTICE,
        "calibration_caveat": CALIBRATION_CAVEAT,
        "summary": {
            "words": f["words"],
            "sentences": f["sentences"],
            "paragraphs": f["paragraphs"],
            "genre": genre,
            "below_floor": below_floor,
            "floor_words": floor if floor < 10 ** 9 else None,
            "paragraphs_reliable": paragraphs_reliable,
            "reference_words_excluded": ref_words,
            "headings_excluded": n_head,
            "list_items_excluded": n_list,
            "captions_excluded": n_cap,
            "scored": scored,
            "flagged": counts["flag"],
            "soft": counts["soft"],
            "violations": counts["violation"],
            "tamper": len(sanitization),
        },
        "dimensions": records,
        "hits": hits,
        "sanitization": sanitization,
        "edit_targets": edit_targets,
    }


def _round(obj):
    if isinstance(obj, float):
        return round(obj, 4)
    if isinstance(obj, dict):
        return {k: _round(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round(v) for v in obj]
    return obj


def print_report(result):
    if "error" in result:
        print(result["message"], file=sys.stderr)
        return
    s = result["summary"]
    print("=" * 72)
    print("  English AIGC feature scan: locator, not a detector")
    print("=" * 72)
    print("\n%s" % result["notice"])
    print("\n%s" % result["calibration_caveat"])
    print("\nText: %d words, %d sentences, %d paragraphs" % (
        s["words"], s["sentences"], s["paragraphs"]))
    print("Genre: %s" % s["genre"])
    if s["genre"] == "block":
        print("Block genre: only structural density, artifacts and register "
              "are scored. Everything else is reported as context.")
    if s["below_floor"]:
        if s["floor_words"] is None:
            print("Too short to score: measurements only, no flags.")
        else:
            print("Below the %s-word floor for this genre: measurements only, "
                  "no flags." % s["floor_words"])
    excluded = []
    if s["reference_words_excluded"]:
        excluded.append("%d words of references" % s["reference_words_excluded"])
    if s["headings_excluded"]:
        excluded.append("%d headings" % s["headings_excluded"])
    if s["list_items_excluded"]:
        excluded.append("%d list items" % s["list_items_excluded"])
    if s["captions_excluded"]:
        excluded.append("%d captions" % s["captions_excluded"])
    if excluded:
        print("Excluded from measurement: %s." % ", ".join(excluded))
    if not s["paragraphs_reliable"]:
        print("Paragraph structure not detectable: fewer than 5 paragraphs. "
              "Paragraph dimensions are reported as context.")
    print("Scored %d dimensions: %d flagged, %d soft, %d register violations, "
          "%d tampering findings." % (s["scored"], s["flagged"], s["soft"],
                                      s["violations"], s["tamper"]))

    tag = {"flag": "FLAG", "soft": "soft", "violation": "VIOLATION",
           "ok": " ok ", "advisory": "note", "context": "ctx "}
    for group in sorted(GROUPS):
        rows = [r for r in result["dimensions"] if r["group"] == group]
        if not rows:
            continue
        print("\n%s %s %s" % ("─" * 3, GROUPS[group], "─" * 30))
        for r in rows:
            line = "  [%s] %-44s %8s" % (tag[r["status"]], r["label"],
                                         _fmt(r["value"], r["unit"]))
            if r["threshold"]:
                line += "   flag if %s" % r["threshold"]
            print(line)
            print("         direction: %s | %s" % (r["direction"],
                                                   r["human_ref"]))

    if result["sanitization"]:
        print("\n─── Sanitization check ─────────────────────────────")
        for finding in result["sanitization"]:
            print("  [TAMPER] %s: %s" % (finding["kind"], finding["count"]))
            for sample in finding.get("samples", []):
                print("           %s" % sample)

    print("\n─── Matched terms ───────────────────────────────────")
    for key in ("ai_high", "ai_mid", "ai_phrases", "meta_frames",
                "r_markers", "delta_markers", "other_markers",
                "vague_attribution", "contractions"):
        terms = result["hits"].get(key) or []
        if terms:
            print("  %-20s %s" % (key, ", ".join(terms)))
    for tier, terms in (result["hits"].get("colloquial") or {}).items():
        if terms:
            print("  %-20s %s" % ("colloquial:" + tier, ", ".join(terms)))
    for item in result["hits"].get("leakage", []):
        print("  %-20s %s" % ("leakage", item["text"]))
    for item in result["hits"].get("placeholders", []):
        print("  %-20s %s" % ("placeholder", item["text"]))

    print("\n─── Edit targets ────────────────────────────────────")
    if not result["edit_targets"]:
        print("  None. Nothing in this text crosses a threshold.")
    for i, t in enumerate(result["edit_targets"], 1):
        print("  %d. [%s] %s = %s %s" % (i, t["status"], t["label"],
                                         _fmt(t["value"], t["unit"]),
                                         t["unit"]))
        print("     %s" % t["action"])
    print("=" * 72)


def main():
    parser = argparse.ArgumentParser(
        description="English AIGC feature scanner: locator, not a detector")
    parser.add_argument("file", help="text file to scan")
    parser.add_argument("--json", action="store_true",
                        help="print JSON instead of the report")
    parser.add_argument("--genre", default="auto",
                        choices=["auto", "abstract", "full", "block"],
                        help="threshold set; auto picks by word count")
    args = parser.parse_args()

    path = Path(args.file)
    if not path.exists():
        print("Error: file not found: %s" % args.file, file=sys.stderr)
        sys.exit(1)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        print("Error: %s is not UTF-8 text. Re-save the file as UTF-8 and "
              "retry." % args.file, file=sys.stderr)
        sys.exit(2)
    result = scan(text, genre=args.genre)
    if "error" in result:
        print(result["message"], file=sys.stderr)
        sys.exit(2)
    if args.json:
        print(json.dumps(_round(result), ensure_ascii=False, indent=2,
                         allow_nan=False))
    else:
        print_report(result)


if __name__ == "__main__":
    main()
