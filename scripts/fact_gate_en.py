#!/usr/bin/env python3
"""Fact gate for English rewrites: fails a candidate that loses a checkable unit.

Background
----------
Audited humanizer tools changed or dropped a checkable number, name, date or
quoted span in 35 to 65 percent of the documents that contained one, and most
of those changes were to quoted spans. The protected-spans checklist in
references/en/protected-spans.md is the manual pre-flight; this script is the
machine gate behind it.

Design intent
-------------
Two layers. The regex layer extracts statistical expressions, identifiers,
citations, Latin abbreviations, labels, dates, numbers, acronyms and quoted
spans. The model layer takes domain entities supplied on the command line,
because a regex cannot know that a method name, an instrument or a dataset
is protected. Comparison is by normalized string and by count, so a dropped
leading zero, a changed bracket type or a lost second occurrence is a change.

Constraints
-----------
Standard library only. It checks presence, count and exact form. It cannot
check position, meaning, italic status or formatting, and it does not read
rich text. Only quotations that sit between quote marks are seen: an
indented block quotation without marks must be passed with --entity. An
added unit is reported for justification, never blocked: the gate cannot
tell a legitimate rewording from a fabrication.
Exit status 0 passes, 1 fails, 2 is a usage or file error.
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

VERSION = "1.0.0"

WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[-'’][A-Za-z0-9]+)*")

# ─── Unit patterns, in priority order ──────────────────────────────────────
# Earlier patterns mask the text for later ones, so a year inside a citation
# is not also counted as a date, and a number inside a DOI is not counted twice.

STAT_RE = re.compile(
    r"\bp\s*[<>=]\s*\.?\d+(?:\.\d+)?"
    r"|\bF\(\s*\d+\s*,\s*\d+\s*\)\s*=\s*\d+(?:\.\d+)?"
    r"|\bt\(\s*\d+\s*\)\s*=\s*-?\d+(?:\.\d+)?"
    r"|\b(?:r|R|R\^2|R²|R-squared|R2)\s*=\s*-?\.?\d+(?:\.\d+)?"
    r"|(?:χ²|χ2|chi-squared|chi-square)\(\s*\d+\s*(?:,\s*N\s*=\s*\d+)?\s*\)"
    r"\s*=\s*\d+(?:\.\d+)?"
    r"|\b\d{1,3}(?:\.\d+)?%\s*CI\s*[\[(][^\]\)]{1,60}[\])]"
    r"|\b(?:OR|RR|HR|d|η²|η2|eta-squared|ω²|ω2|omega-squared|Cramer'?s\s+V)"
    r"\s*=\s*-?\.?\d+(?:\.\d+)?",
    re.IGNORECASE,
)

IDENT_RE = re.compile(
    r"\b10\.\d{4,9}/[-._;()/:A-Za-z0-9]+"
    r"|https?://[^\s<>\"')]+"
    r"|\b(?:ISBN|ISSN|PMID|PMCID|accession)\s*:?\s*[A-Za-z0-9./_-]+"
    r"|\barXiv:\d{4}\.\d{4,5}(?:v\d+)?\b",
    re.IGNORECASE,
)

CITE_RE = re.compile(
    # APA, Chicago author-date and Harvard parenthetical citations
    r"\([^()]*\b(?:1[5-9]|20)\d{2}(?:[a-rt-z])?(?![A-Za-z])[^()]*\)"
    # narrative citations: Smith (2021), Smith and Li (2021), Smith et al. (2021)
    r"|\b[A-Z][A-Za-z'’-]+(?:\s+(?:and|&)\s+[A-Z][A-Za-z'’-]+"
    r"|\s+et\s+al\.)?\s+\((?:1[5-9]|20)\d{2}[a-z]?\)"
    # MLA author-page
    r"|\([A-Z][A-Za-z'’-]+(?:\s+(?:and|&)\s+[A-Z][A-Za-z'’-]+)?"
    r"\s+\d{1,4}(?:[-–]\d{1,4})?\)"
    # bare page references and numbered references
    r"|\((?:p{1,2}\.\s*)?\d{1,4}(?:[-–]\d{1,4})?\)"
    r"|\[\d+(?:\s*[-–,]\s*\d+)*\]"
    # superscript note numbers
    r"|[⁰¹²³⁴⁵⁶⁷⁸⁹]+"
)

LABEL_RE = re.compile(
    r"\b(?:Fig(?:ure)?\.?|Table|Tab\.|Eq(?:uation)?\.?|Scheme|Box|Plate)"
    r"\s+\(?\d+[A-Za-z]?\)?(?:\([a-z]\))?"
    r"|\b(?:Appendix|App\.)\s+(?:\d+[A-Za-z]?|[A-Z]\b)(?:\([a-z]\))?",
    re.IGNORECASE,
)

_MONTHS = (
    r"January|February|March|April|May|June|July|August|September|October"
    r"|November|December|Jan\.|Feb\.|Mar\.|Apr\.|Jun\.|Jul\.|Aug\.|Sep\."
    r"|Sept\.|Oct\.|Nov\.|Dec\."
)
DATE_RE = re.compile(
    r"\b(?:" + _MONTHS + r")\s+\d{1,2},?\s+(?:1[5-9]|20)\d{2}\b"
    r"|\b\d{1,2}\s+(?:" + _MONTHS + r")\s+(?:1[5-9]|20)\d{2}\b"
    r"|\b(?:1[5-9]|20)\d{2}\b"
)

NUMBER_RE = re.compile(
    r"(?<![\w.])(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+|\.\d+|\d+)(?!\w)"
)

ACRONYM_STOPLIST = {
    "METHODS", "RESULTS", "DISCUSSION", "INTRODUCTION", "CONCLUSION",
    "CONCLUSIONS", "ABSTRACT", "REFERENCES", "APPENDIX", "APPENDICES",
    "TABLE", "FIGURE", "ACKNOWLEDGEMENTS", "ACKNOWLEDGMENTS", "LIMITATIONS",
    "FINDINGS", "BACKGROUND", "OBJECTIVE", "OBJECTIVES", "MATERIALS", "DATA",
    "ANALYSIS", "STUDY", "RESEARCH", "THE", "AND", "OF", "IN", "TO", "FOR",
    "WITH", "ON", "AT", "BY", "FROM", "IS", "ARE", "THIS", "THAT", "NOT",
    "ALL", "NEW", "USING", "BASED", "NOTE", "SECTION",
}
ACRONYM_RE = re.compile(r"\b[A-Z][A-Z0-9]{1,}(?:-[A-Z0-9]+)*\b")

# A quotation may run across lines and may be long: block quotations are the
# standard form in the humanities. An upper bound is kept so that two stray
# marks far apart cannot turn half a paper into one "quotation".
QUOTE_RE = re.compile(r"\"[^\"]{3,1500}\"|“[^”]{3,1500}”|‘[^’]{3,1500}’")

# Lower-case Latin abbreviations used by citation styles. Protected spans
# keep them verbatim, never expanded or contracted, so each is one unit.
# Upper-case spellings are left to the acronym pattern.
LATIN_ABBREV_RE = re.compile(
    r"(?<![A-Za-z])(?:e\.g|i\.e|op\.\s?cit|et\s+seq|et\s+al|n\.d|s\.d"
    r"|cf|viz|vs|ca|sic|ibid|passim)\.?(?![A-Za-z])"
)

# Labels come before citations so that "Eq. (2)" is a label rather than the
# bare numbered reference "(2)". Latin abbreviations come after citations so
# that "et al." inside "Smith et al. (2020)" stays part of that citation.
UNIT_PATTERNS = [
    ("statistical expression", STAT_RE),
    ("identifier", IDENT_RE),
    ("label", LABEL_RE),
    ("citation", CITE_RE),
    ("Latin abbreviation", LATIN_ABBREV_RE),
    ("date", DATE_RE),
    ("number", NUMBER_RE),
    ("acronym", ACRONYM_RE),
    ("quoted span", QUOTE_RE),
]


# ─── Normalization ─────────────────────────────────────────────────────────

def _collapse(text):
    return re.sub(r"\s+", " ", text).strip()


def _norm_stat(text):
    s = _collapse(text).lower()
    s = s.replace("²", "2").replace("^2", "2").replace("-squared", "2")
    s = s.replace("chi-square2", "chi2").replace("chi2", "χ2")
    s = s.replace("eta2", "η2").replace("omega2", "ω2")
    s = s.replace("cramer's", "cramers")
    s = re.sub(r"\s*([=<>(),])\s*", r"\1", s)
    return s


def _norm_ident(text):
    return _collapse(text).rstrip(".,;:)")


def _norm_cite(text):
    return _collapse(text)


def _norm_label(text):
    s = _collapse(text).lower().replace(".", "").replace("(", "").replace(")", "")
    s = re.sub(r"^figure", "fig", s)
    s = re.sub(r"^equation", "eq", s)
    s = re.sub(r"^tab(?!le)", "table", s)
    s = re.sub(r"^app(?!endix)", "appendix", s)
    return s


def _norm_date(text):
    return _collapse(text)


def _norm_number(text):
    return _collapse(text).rstrip(".,;:)")


def _norm_acronym(text):
    return text if text not in ACRONYM_STOPLIST else ""


def _norm_latin(text):
    return re.sub(r"[\s.]", "", text).lower()


def _norm_quote(text):
    return _collapse(text)[1:-1].strip()


NORMALIZERS = {
    "statistical expression": _norm_stat,
    "identifier": _norm_ident,
    "citation": _norm_cite,
    "label": _norm_label,
    "Latin abbreviation": _norm_latin,
    "date": _norm_date,
    "number": _norm_number,
    "acronym": _norm_acronym,
    "quoted span": _norm_quote,
}


# ─── Extraction and comparison ─────────────────────────────────────────────

def extract(text):
    """Return {unit type: Counter of normalized units}.

    Background: units overlap, and a year inside a citation is not a separate
    finding.
    Design intent: run the patterns in priority order and blank out what an
    earlier pattern matched, keeping string offsets stable.
    Constraints: a blanked span is replaced by spaces of the same length.
    """
    masked = text
    units = {}
    for kind, pattern in UNIT_PATTERNS:
        found = Counter()
        normalize = NORMALIZERS[kind]
        for m in pattern.finditer(masked):
            norm = normalize(m.group(0))
            if norm:
                found[norm] += 1
        units[kind] = found
        masked = pattern.sub(lambda m: " " * len(m.group(0)), masked)
    return units


def compare(original, candidate, entities=()):
    """Compare two versions and return a JSON-serializable result.

    Background: the gate has to fail on a lost unit and warn on an added one.
    Design intent: Counter subtraction gives lost and added units with their
    multiplicities, so losing the second occurrence of a citation is caught.
    Constraints: an added unit is a warning. Only the author can say whether
    it came from the source.
    """
    orig_units = extract(original)
    cand_units = extract(candidate)
    types = {}
    lost_total = added_total = 0
    for kind, _ in UNIT_PATTERNS:
        lost = orig_units[kind] - cand_units[kind]
        added = cand_units[kind] - orig_units[kind]
        lost_total += sum(lost.values())
        added_total += sum(added.values())
        types[kind] = {
            "original": sum(orig_units[kind].values()),
            "candidate": sum(cand_units[kind].values()),
            "lost": sorted(lost.items()),
            "added": sorted(added.items()),
        }

    entity_rows = []
    entity_lost = 0
    for name in entities:
        o = original.count(name)
        c = candidate.count(name)
        if c < o:
            entity_lost += o - c
        entity_rows.append({"name": name, "original": o, "candidate": c,
                            "lost": max(o - c, 0)})

    orig_words = len(WORD_RE.findall(original))
    cand_words = len(WORD_RE.findall(candidate))
    return {
        "tool": "fact_gate_en",
        "version": VERSION,
        "status": "fail" if lost_total or entity_lost else "pass",
        "original_words": orig_words,
        "candidate_words": cand_words,
        "length_ratio": round(cand_words / max(orig_words, 1), 3),
        "lost_total": lost_total,
        "added_total": added_total,
        "entity_lost": entity_lost,
        "types": types,
        "entities": entity_rows,
        "note": "Checks presence, count and exact form. It cannot check "
                "position, meaning, italic status or formatting.",
    }


def print_report(result, limit=25):
    print("=" * 72)
    print("  Fact gate: %s" % result["status"].upper())
    print("=" * 72)
    print("Original %d words, candidate %d words, ratio %.2f" % (
        result["original_words"], result["candidate_words"],
        result["length_ratio"]))
    print("Lost units: %d. Added units: %d. Entities lost: %d." % (
        result["lost_total"], result["added_total"], result["entity_lost"]))

    lost_rows = [(kind, unit, n)
                 for kind, data in result["types"].items()
                 for unit, n in data["lost"]]
    if lost_rows:
        print("\nLOST, must be restored before the round can ship:")
        for kind, unit, n in lost_rows[:limit]:
            print("  %-24s %s%s" % (kind, unit, "  x%d" % n if n > 1 else ""))
        if len(lost_rows) > limit:
            print("  ... and %d more" % (len(lost_rows) - limit))

    added_rows = [(kind, unit, n)
                  for kind, data in result["types"].items()
                  for unit, n in data["added"]]
    if added_rows:
        print("\nADDED, justify each against the source or remove it:")
        for kind, unit, n in added_rows[:limit]:
            print("  %-24s %s%s" % (kind, unit, "  x%d" % n if n > 1 else ""))
        if len(added_rows) > limit:
            print("  ... and %d more" % (len(added_rows) - limit))

    if result["entities"]:
        print("\nEntities checked: %d" % len(result["entities"]))
        for row in result["entities"]:
            if row["lost"]:
                print("  LOST %s: %d in the original, %d in the candidate" % (
                    row["name"], row["original"], row["candidate"]))

    print("\n%s" % result["note"])
    print("=" * 72)


def main():
    parser = argparse.ArgumentParser(
        description="Fail an English rewrite that loses a checkable unit")
    parser.add_argument("original", help="original text file")
    parser.add_argument("candidate", help="rewritten text file")
    parser.add_argument("--json", action="store_true",
                        help="print JSON instead of the report")
    parser.add_argument("--entity", action="append", default=[],
                        metavar="NAME",
                        help="domain entity that must survive; repeatable")
    parser.add_argument("--entities-file",
                        help="file with one entity per line")
    args = parser.parse_args()

    try:
        original = Path(args.original).read_text(encoding="utf-8-sig")
        candidate = Path(args.candidate).read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        print("Error: a file is not UTF-8 text. Re-save it as UTF-8 and retry.",
              file=sys.stderr)
        sys.exit(2)
    except OSError as exc:
        print("Error: %s" % exc, file=sys.stderr)
        sys.exit(2)

    entities = list(args.entity)
    if args.entities_file:
        try:
            lines = Path(args.entities_file).read_text(encoding="utf-8").split("\n")
        except OSError as exc:
            print("Error: %s" % exc, file=sys.stderr)
            sys.exit(2)
        entities.extend(line.strip() for line in lines if line.strip())

    result = compare(original, candidate, entities)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print_report(result)
    sys.exit(1 if result["status"] == "fail" else 0)


if __name__ == "__main__":
    main()
