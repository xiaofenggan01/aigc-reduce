"""Tests for scripts/aigc_scan_en.py.

Background: the English scanner's value rests on the sentence splitter and on
the threshold registry, so both are tested exhaustively rather than through
the report alone.
Design intent: every splitter case is a real pattern from academic English,
every scored dimension is exercised in both directions, and the colloquial
list is pinned against the Chinese scanner to catch drift.
Constraints: standard library only, matching the scanner. Python 3.9.
"""

import importlib.util
import io
import json
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).parents[1]
MODULE_PATH = ROOT / "scripts" / "aigc_scan_en.py"
SPEC = importlib.util.spec_from_file_location("aigc_scan_en", MODULE_PATH)
scan_en = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(scan_en)

# Test characters are built with chr(), so that this file holds no invisible
# or look-alike characters.
ZWSP = chr(0x200B)        # zero width space, the tampering case
CYRILLIC_A = chr(0x0430)  # Cyrillic lowercase a, the homoglyph case
FULLWIDTH_A = chr(0xFF21) # fullwidth Latin A, the normalization case


def status_of(result, key):
    for record in result["dimensions"]:
        if record["key"] == key:
            return record["status"]
    raise KeyError(key)


def statuses(result, wanted):
    return {r["key"] for r in result["dimensions"] if r["status"] == wanted}


AI_FIXTURE = " ".join([
    "This study examines the multifaceted relationship between digital archives and contemporary historiography.",
    "It is important to note that these archives play a pivotal role in reshaping scholarly inquiry.",
    "Moreover, the digitization of print culture has facilitated unprecedented access to rare materials.",
    "Furthermore, the integration of metadata standards has enhanced the discoverability of archival collections across institutions.",
    "Additionally, the preservation of born-digital records presents a complex challenge for modern repositories.",
    "It is worth noting that these challenges require a comprehensive understanding of technological and institutional factors.",
    "In conclusion, the findings underscore the importance of adaptive strategies for archival management.",
    "Ultimately, this paper aims to delve into the interplay between archival practice and critical methodology.",
    "The analysis reveals significant patterns in the adoption of digital tools, highlighting the need for further research.",
    "These findings suggest that future research should explore the transformative potential of artificial intelligence in archival contexts.",
    "A wide range of approaches has been proposed, offering a nuanced perspective on the evolving landscape of digital preservation.",
    "The results demonstrate that institutional investment is crucial for sustainable archival infrastructure.",
    "Overall, the study provides valuable insights into the seamless integration of digital and physical collections.",
    "Moreover, the findings highlight the significance of collaborative frameworks in archival digitization projects.",
    "It is essential to recognize that technological solutions alone cannot address these challenges.",
    "The analysis underscores the importance of policy interventions in shaping archival practices.",
    "Ultimately, the study offers a comprehensive overview of the current state of digital archival research.",
    "Furthermore, the results indicate that user engagement is a critical factor in the success of digital archives.",
    "In summary, this paper contributes to the ongoing discourse on archival transformation.",
    "It is crucial to acknowledge that these developments have profound implications for the future of historical scholarship.",
    "Moreover, the study emphasizes the need for a holistic approach to archival governance.",
])

HUMAN_FIXTURE = "\n\n".join([
    "I examined the Bodleian catalogue for the years 1890 to 1910, looking for the pamphlets that librarians had set aside. The finding surprised me. Of the 412 items, only 37 were catalogued under 'education'; the rest sat in boxes labelled by donor. This is not a story about neglect. Cataloguers worked with the tools they had, and the subject headings they inherited came from a different century. It would be easy, now, to call that a failure of imagination; it seems more accurate to call it a limit of the form.",
    "What changed, in the decade after 1902, was the arrival of the classified catalogue. The new scheme (Dewey's, in most cases) forced each pamphlet into one place. Items that had been described by donor were now described by topic. A reader searching for 'education' would find 37; a reader searching by donor would find nothing at all. The loss was real, and it was invisible to the people who made the change (see the report of the Library Committee, 1905, pp. 14-17).",
    "I am not arguing that the old order was better. It was not. My argument is narrower: that the act of classification is itself an interpretation, and that the interpretations of 1905 are still embedded in the catalogue we search today. When a researcher finds nothing, the absence is evidence. It is evidence about the catalogue, not about the pamphlets.",
    "That distinction matters for how we read the digital catalogue. The interface shows us what was found; it does not show us what was looked for and missed. A search that returns nothing looks the same whether the item was never catalogued, was catalogued under a heading we did not guess, or was destroyed in 1911. The historian's first question, when a search comes back empty, should be about the catalogue. Mine usually is.",
])


# ─── Sentence splitter ─────────────────────────────────────────────────────

class SentenceSplitterTests(unittest.TestCase):
    CASES = [
        ("plain two sentences",
         "The sample was small. The effect held.",
         ["The sample was small.", "The effect held."]),
        ("decimal is not a boundary",
         "The value was 3.14 units. The next step follows.",
         ["The value was 3.14 units.", "The next step follows."]),
        ("et al. before a parenthetical year",
         "Smith et al. (2020) report a shift. Their data contradict this.",
         ["Smith et al. (2020) report a shift.", "Their data contradict this."]),
        ("et al. inside a parenthetical citation",
         "The result agrees with prior work (Smith et al., 2020). The next section covers the method.",
         ["The result agrees with prior work (Smith et al., 2020).", "The next section covers the method."]),
        ("e.g. followed by a comma",
         "Several factors matter, e.g., temperature and pH. We measured both.",
         ["Several factors matter, e.g., temperature and pH.", "We measured both."]),
        ("e.g. followed by a lowercase word",
         "Several factors matter, e.g. temperature and pH. We measured both.",
         ["Several factors matter, e.g. temperature and pH.", "We measured both."]),
        ("e.g. before a capitalized surname",
         "The effect was small (e.g. Smith, 2020). We report the full model.",
         ["The effect was small (e.g. Smith, 2020).", "We report the full model."]),
        ("i.e. mid-sentence",
         "The estimate is noisy, i.e. the interval is wide. We report both bounds.",
         ["The estimate is noisy, i.e. the interval is wide.", "We report both bounds."]),
        ("etc. at the end of a sentence",
         "We tested several factors, etc. The first one failed.",
         ["We tested several factors, etc.", "The first one failed."]),
        ("etc. mid-sentence",
         "We tested temperature, pH, etc. and salinity. The results were stable.",
         ["We tested temperature, pH, etc. and salinity.", "The results were stable."]),
        ("cf. before a surname",
         "This follows the argument of Smith. See also cf. Smith (1999) for the earlier view.",
         ["This follows the argument of Smith.", "See also cf. Smith (1999) for the earlier view."]),
        ("Fig. before a number",
         "Fig. 1 shows the growth of the collection. Table 2 summarizes the findings.",
         ["Fig. 1 shows the growth of the collection.", "Table 2 summarizes the findings."]),
        ("Eq. before a parenthetical number",
         "The error is given by Eq. (2) in the appendix. We use the same notation.",
         ["The error is given by Eq. (2) in the appendix.", "We use the same notation."]),
        ("vs. between two capitals",
         "The difference between groups A vs. B was small. We report the means.",
         ["The difference between groups A vs. B was small.", "We report the means."]),
        ("Dr. before a surname",
         "The sample was collected by Dr. Smith in 1998. The method is standard.",
         ["The sample was collected by Dr. Smith in 1998.", "The method is standard."]),
        ("Prof. before a surname",
         "The lecture was given by Prof. Lee in 2010. The slides are online.",
         ["The lecture was given by Prof. Lee in 2010.", "The slides are online."]),
        ("two initials",
         "The novel was written by J. K. Rowling. It sold well.",
         ["The novel was written by J. K. Rowling.", "It sold well."]),
        ("acronym mid-sentence",
         "U.S. policy changed after 1945. The effect was gradual.",
         ["U.S. policy changed after 1945.", "The effect was gradual."]),
        ("acronym at the end of a sentence",
         "The policy changed in the U.S. The effect was gradual.",
         ["The policy changed in the U.S.", "The effect was gradual."]),
        ("Ph.D. before a noun",
         "She completed her Ph.D. thesis in 2015. The topic was unusual.",
         ["She completed her Ph.D. thesis in 2015.", "The topic was unusual."]),
        ("p. before a page number",
         "The quotation is on p. 42 of the volume. The translation is ours.",
         ["The quotation is on p. 42 of the volume.", "The translation is ours."]),
        ("pp. before a page range",
         "The argument runs from pp. 12-15 in the text. We summarize it here.",
         ["The argument runs from pp. 12-15 in the text.", "We summarize it here."]),
        ("Vol. before a number",
         "The chapter appears in Vol. 3 of the series. It was reprinted in 2001.",
         ["The chapter appears in Vol. 3 of the series.", "It was reprinted in 2001."]),
        ("No. before a number",
         "The item is listed as No. 5 in the catalogue. It is out of print.",
         ["The item is listed as No. 5 in the catalogue.", "It is out of print."]),
        ("n.d. at the end of a sentence",
         "The source is undated, n.d. The archive lists no date.",
         ["The source is undated, n.d.", "The archive lists no date."]),
        ("ellipsis at the end of a sentence",
         "The result was unclear... We repeated the run.",
         ["The result was unclear...", "We repeated the run."]),
        ("question mark",
         "Did the effect hold? The replication says yes.",
         ["Did the effect hold?", "The replication says yes."]),
        ("closing quote after the period",
         'The reviewer called it "robust." The editor disagreed.',
         ['The reviewer called it "robust."', "The editor disagreed."]),
        ("parenthetical citation at the end of a sentence",
         "The effect held, as shown previously (Smith, 2020). The next section covers the method.",
         ["The effect held, as shown previously (Smith, 2020).", "The next section covers the method."]),
        ("semicolon is not a boundary",
         "The sample was small; the effect was large. We report both.",
         ["The sample was small; the effect was large.", "We report both."]),
        ("colon is not a boundary",
         "The sample was small: only twelve runs. We report both.",
         ["The sample was small: only twelve runs.", "We report both."]),
        ("et al. at the end of a sentence",
         "Smith et al. The findings were replicated in 2021.",
         ["Smith et al.", "The findings were replicated in 2021."]),
        ("title before an initial",
         "The first author is Mr. A. Smith. The second author is Lee.",
         ["The first author is Mr. A. Smith.", "The second author is Lee."]),
        ("section number",
         "See Section 2.1 for details. The method is standard.",
         ["See Section 2.1 for details.", "The method is standard."]),
        ("version number",
         "The software was released as v2.0 in 2019. It is still maintained.",
         ["The software was released as v2.0 in 2019.", "It is still maintained."]),
        ("initial before a surname",
         "The first author is J. Smith. The second author is Lee.",
         ["The first author is J. Smith.", "The second author is Lee."]),
        ("St. before a place name",
         "The archive is in St. Albans. The collection is large.",
         ["The archive is in St. Albans.", "The collection is large."]),
        ("Inc. mid-sentence",
         "The publisher is Routledge Inc. and the date is 1999. We cite the first edition.",
         ["The publisher is Routledge Inc. and the date is 1999.", "We cite the first edition."]),
        ("URL with dots",
         "The dataset is at https://doi.org/10.1234/abc.def for details. The data are public.",
         ["The dataset is at https://doi.org/10.1234/abc.def for details.", "The data are public."]),
        ("p value without a leading zero",
         "The effect was significant, p < .05. We rejected the null.",
         ["The effect was significant, p < .05.", "We rejected the null."]),
        ("lowercase after a period is not a boundary",
         "this is a typo. it continues here",
         ["this is a typo. it continues here"]),
        ("isolated heading is dropped",
         "Methods",
         []),
        ("decimal measurement",
         "The sample weighed approximately 5.0 mg in total. The balance was calibrated.",
         ["The sample weighed approximately 5.0 mg in total.", "The balance was calibrated."]),
        ("ca. before a year",
         "The letter dates from ca. 1920 in the archive. The signature is unclear.",
         ["The letter dates from ca. 1920 in the archive.", "The signature is unclear."]),
        ("ibid. mid-sentence",
         "The same source is cited ibid. in the next note. The note is short.",
         ["The same source is cited ibid. in the next note.", "The note is short."]),
        ("op. cit.",
         "The phrase appears in op. cit. on the same page. We quote it in full.",
         ["The phrase appears in op. cit. on the same page.", "We quote it in full."]),
        ("month abbreviations",
         "The survey ran from Jan. 5 to Mar. 9 in 2020. The response rate was high.",
         ["The survey ran from Jan. 5 to Mar. 9 in 2020.", "The response rate was high."]),
        ("chained e.g. and i.e.",
         "We controlled for several variables, e.g., i.e., age and sex. The model converged.",
         ["We controlled for several variables, e.g., i.e., age and sex.", "The model converged."]),
        ("single closing quote after the period",
         "The author argues that 'the state is weak.' This claim is contested.",
         ["The author argues that 'the state is weak.'", "This claim is contested."]),
        ("abbreviation before a lowercase sentence start",
         "The list included books, etc. the list also included articles.",
         ["The list included books, etc. the list also included articles."]),
        ("single capital letter at the end of a sentence",
         "The variable is denoted X. The next section defines it.",
         ["The variable is denoted X.", "The next section defines it."]),
        ("single capital letter before a surname",
         "The value is A. Smith reported a different figure.",
         ["The value is A. Smith reported a different figure."]),
        ("quoted question",
         'He asked "why?" The room was silent.',
         ['He asked "why?"', "The room was silent."]),
        ("figure reference inside parentheses",
         "The effect held (see Fig. 2). The replication failed.",
         ["The effect held (see Fig. 2).", "The replication failed."]),
        ("No. at the start of a sentence is dropped, not merged",
         "No. The results were not significant.",
         ["The results were not significant."]),
        ("known limitation: i.e. before a capitalized opener splits",
         "The term is defined as follows, i.e. In this case we use the mean. The median is reported elsewhere.",
         ["The term is defined as follows, i.e.", "In this case we use the mean.", "The median is reported elsewhere."]),
    ]

    def test_every_case(self):
        self.assertGreaterEqual(len(self.CASES), 40)
        for name, text, expected in self.CASES:
            with self.subTest(name=name):
                self.assertEqual(scan_en.split_sentences(text), expected)

    def test_protect_is_reversible(self):
        text = "Smith et al. (2020) reported 3.14 units, e.g. in Fig. 1."
        protected = scan_en.protect(text)
        self.assertLess(protected.count("."), text.count("."))
        self.assertEqual(protected.replace(scan_en._PROTECT, "."), text)


# ─── Language routing ──────────────────────────────────────────────────────

class LanguageTests(unittest.TestCase):
    def test_english_is_detected(self):
        self.assertEqual(scan_en.detect_language("This is an English paragraph about methods."), "en")

    def test_chinese_is_detected(self):
        self.assertEqual(scan_en.detect_language("这是一段中文文本，包含足够的中文字符。"), "zh")

    def test_mixed_text_above_the_ratio_is_chinese(self):
        self.assertEqual(scan_en.detect_language("这是 mixed text 中文 中文 中文"), "zh")

    def test_scan_refuses_chinese_text(self):
        result = scan_en.scan("这是一段中文文本，包含足够的中文字符。")
        self.assertEqual(result["error"], "not_english")
        self.assertIn("aigc_scan.py", result["message"])


# ─── Structural views ──────────────────────────────────────────────────────

class StructuralViewTests(unittest.TestCase):
    def test_reference_section_is_dropped(self):
        text = ("The argument is developed in three steps.\n\n"
                "References\n\n"
                "Smith, J. (2020). A title. Journal of Things, 12, 3-4.\n"
                "Lee, K. (2019). Another title. Other Journal, 8, 1-2.\n")
        body, ref_words = scan_en.strip_reference_section(text)
        self.assertNotIn("Smith, J.", body)
        self.assertIn("three steps", body)
        self.assertGreater(ref_words, 10)

    def test_text_without_a_reference_heading_is_unchanged(self):
        text = "The argument is developed in three steps. It is short."
        body, ref_words = scan_en.strip_reference_section(text)
        self.assertEqual(body, text)
        self.assertEqual(ref_words, 0)

    def test_reference_word_inside_a_sentence_is_not_a_heading(self):
        text = "The references section is missing. We cite from memory."
        body, ref_words = scan_en.strip_reference_section(text)
        self.assertEqual(body, text)
        self.assertEqual(ref_words, 0)

    def test_numbered_reference_heading_is_dropped(self):
        text = "Body text here.\n\n6. References\n\nSmith, J. (2020). A title.\n"
        body, ref_words = scan_en.strip_reference_section(text)
        self.assertNotIn("Smith, J.", body)
        self.assertGreater(ref_words, 0)

    def test_isolated_heading_is_removed(self):
        text = "Introductory paragraph.\n\nMethods\n\nWe measured the outcome."
        prose, n_head, n_list, n_cap = scan_en.prose_view(text)
        self.assertEqual(n_head, 1)
        self.assertNotIn("Methods", prose)
        self.assertIn("We measured", prose)

    def test_heading_that_ends_with_a_period_is_kept(self):
        text = "Introductory paragraph.\n\nThis line ends with a period.\n\nWe measured."
        prose, n_head, _, _ = scan_en.prose_view(text)
        self.assertEqual(n_head, 0)
        self.assertIn("ends with a period", prose)

    def test_list_items_are_removed(self):
        text = "Steps:\n- first item\n- second item\n1. third item\n\nWe measured."
        prose, _, n_list, _ = scan_en.prose_view(text)
        self.assertEqual(n_list, 3)
        self.assertNotIn("first item", prose)

    def test_captions_are_removed(self):
        text = "Results are shown below.\n\nTable 1. Summary of the sample.\n\nWe discuss them."
        prose, _, _, n_cap = scan_en.prose_view(text)
        self.assertEqual(n_cap, 1)
        self.assertNotIn("Summary of the sample", prose)

    def test_hard_wrapped_prose_is_not_treated_as_headings(self):
        text = ("This is a line of prose that\n"
                "continues on the next line without\n"
                "any blank lines between the lines.")
        prose, n_head, n_list, n_cap = scan_en.prose_view(text)
        self.assertEqual((n_head, n_list, n_cap), (0, 0, 0))
        self.assertIn("continues on the next line", prose)

    def test_symmetric_paragraph_runs(self):
        self.assertEqual(scan_en.count_sym_runs([100, 105, 98, 400, 410, 395, 200]), 2)
        self.assertEqual(scan_en.count_sym_runs([100, 200, 300, 400]), 0)


# ─── Pattern level ─────────────────────────────────────────────────────────

class PatternTests(unittest.TestCase):
    def test_meta_frames(self):
        self.assertTrue(scan_en.P_META.search("It is important to note that the sample was small."))
        self.assertFalse(scan_en.P_META.search("The sample was small."))

    def test_participial_tail_must_end_the_sentence(self):
        self.assertTrue(scan_en.ING_TAIL_RE.search(
            "The model converged quickly, highlighting the need for more data."))
        self.assertFalse(scan_en.ING_TAIL_RE.search(
            "Highlighting the need for more data, the model converged quickly."))

    def test_copula_avoidance(self):
        self.assertTrue(scan_en.COPULA_AVOID_RE.search("The gallery serves as a bridge."))
        self.assertFalse(scan_en.COPULA_AVOID_RE.search("The gallery is a bridge."))

    def test_negative_parallelism(self):
        self.assertTrue(scan_en.NEG_PARALLEL_RE.search(
            "It is not just a method, but a framework."))
        self.assertFalse(scan_en.NEG_PARALLEL_RE.search(
            "It is a method and a framework."))

    def test_false_range_ignores_numeric_ranges(self):
        self.assertTrue(scan_en.FALSE_RANGE_RE.search(
            "The book moves from theory to practice."))
        self.assertFalse(scan_en.FALSE_RANGE_RE.search(
            "The sample ran from 1990 to 1995."))

    def test_it_cleft(self):
        self.assertTrue(scan_en.IT_CLEFT_RE.search("It is important to note that the sample was small."))
        self.assertFalse(scan_en.IT_CLEFT_RE.search("It is small."))

    def test_rule_of_three(self):
        self.assertTrue(scan_en.RULE_OF_THREE_RE.search(
            "The system is fast, cheap, and reliable."))
        self.assertFalse(scan_en.RULE_OF_THREE_RE.search(
            "The system is fast and cheap."))

    def test_contractions_are_detected_but_possessives_are_not(self):
        text = "We can't use the model's weights, and it's not clear why."
        found = scan_en.CONTRACTION_RE.findall(text)
        self.assertIn("can't", found)
        self.assertIn("it's", found)
        self.assertNotIn("model's", found)

    def test_passive_heuristic(self):
        hits, by_agent = scan_en.passive_hits(
            "The sample was measured by the team. The result is known as the effect.")
        self.assertEqual(len(hits), 1)
        self.assertEqual(by_agent, 1)

    def test_passive_heuristic_excludes_stative_participles(self):
        hits, _ = scan_en.passive_hits("The result is based on three studies.")
        self.assertEqual(hits, [])

    def test_leakage_patterns(self):
        samples = [
            "The claim is supported oaicite:1.",
            "See https://example.org/page?utm_source=chatgpt.com for more.",
            "I hope this helps with your revision.",
            "The source is turn0search2 in the list.",
        ]
        for sample in samples:
            with self.subTest(sample=sample):
                count = sum(
                    len(re.findall(pattern, sample, re.IGNORECASE))
                    for _, pattern in scan_en.LEAKAGE_PATTERNS
                )
                self.assertGreater(count, 0)

    def test_placeholder_patterns(self):
        samples = ["[insert citation]", "[Source]", "2026-xx-xx", "example.com/source1"]
        for sample in samples:
            with self.subTest(sample=sample):
                count = sum(
                    len(re.findall(pattern, sample, re.IGNORECASE))
                    for _, pattern in scan_en.PLACEHOLDER_PATTERNS
                )
                self.assertGreater(count, 0)

    def test_clean_text_has_no_leakage_or_placeholders(self):
        text = ("The sample was collected in 2020. The results are reported in "
                "Table 1 and discussed in Section 3.")
        count = sum(
            len(re.findall(pattern, text, re.IGNORECASE))
            for _, pattern in scan_en.LEAKAGE_PATTERNS + scan_en.PLACEHOLDER_PATTERNS
        )
        self.assertEqual(count, 0)


# ─── Sanitization ──────────────────────────────────────────────────────────

class SanitizationTests(unittest.TestCase):
    def test_clean_text_has_no_findings(self):
        self.assertEqual(scan_en.sanitize_check("The sample was small. The effect held."), [])

    def test_zero_width_character_is_reported(self):
        findings = scan_en.sanitize_check("The sample was" + ZWSP + " small.")
        kinds = {f["kind"] for f in findings}
        self.assertIn("zero-width character", kinds)

    def test_cyrillic_homoglyph_is_reported(self):
        findings = scan_en.sanitize_check("The " + CYRILLIC_A + "nalysis was repeated.")
        kinds = {f["kind"] for f in findings}
        self.assertIn("mixed-script word, possible homoglyph", kinds)
        samples = [f for f in findings if f["kind"] == "mixed-script samples"]
        self.assertTrue(samples)
        self.assertIn(CYRILLIC_A + "nalysis", samples[0]["samples"])

    def test_pure_greek_symbol_is_not_a_homoglyph(self):
        findings = scan_en.sanitize_check("The coefficient β was estimated.")
        kinds = {f["kind"] for f in findings}
        self.assertNotIn("mixed-script word, possible homoglyph", kinds)

    def test_full_width_letters_are_reported_by_nfkc(self):
        findings = scan_en.sanitize_check("The " + FULLWIDTH_A + "nalysis was repeated.")
        kinds = {f["kind"] for f in findings}
        self.assertIn("character changed by NFKC normalization", kinds)

    def test_repeated_whitespace_is_reported(self):
        findings = scan_en.sanitize_check("The sample     was small.")
        kinds = {f["kind"] for f in findings}
        self.assertIn("repeated whitespace run", kinds)


# ─── Threshold registry ────────────────────────────────────────────────────

def _base_features():
    f = {spec["key"]: 5.0 for spec in scan_en.DIMENSIONS}
    f["sentences"] = 60
    f["words"] = 1200
    f["paragraphs"] = 20
    for spec in scan_en.DIMENSIONS:
        if "count_key" in spec:
            f[spec["count_key"]] = 0
    return f


def _violating(op, thr):
    if op == "band":
        return thr[0] - 1
    return {"lt": thr * 0.5, "gt": thr * 2.0, "ge": thr, "le": thr - 1,
            "any": 1}[op]


def _passing(op, thr):
    if op == "band":
        return (thr[0] + thr[1]) / 2
    return {"lt": thr * 2.0, "gt": thr * 0.5, "ge": max(thr - 1, 0),
            "le": thr + 1, "any": 0}[op]


class RegistryTests(unittest.TestCase):
    def test_every_dimension_key_is_computed(self):
        prose = HUMAN_FIXTURE
        paragraphs = scan_en.split_paragraphs(prose)
        sentences = []
        for para in paragraphs:
            sentences.extend(scan_en.split_sentences(para))
        f, _ = scan_en.compute_features(prose, sentences, paragraphs, prose, (0, 0, 0))
        for spec in scan_en.DIMENSIONS:
            with self.subTest(key=spec["key"]):
                self.assertIn(spec["key"], f)
                if "count_key" in spec:
                    self.assertIn(spec["count_key"], f)

    def test_every_scored_dimension_has_an_edit_action(self):
        for spec in scan_en.DIMENSIONS:
            if spec["severity"] in ("flag", "soft", "violation"):
                with self.subTest(key=spec["key"]):
                    self.assertTrue(spec.get("edit"))
                    self.assertTrue(spec["thr"])
                    self.assertIn(spec["group"], scan_en.GROUPS)

    def test_thresholds_fire_in_both_directions(self):
        for spec in scan_en.DIMENSIONS:
            if spec["severity"] not in ("flag", "soft", "violation"):
                continue
            for genre, thr in spec["thr"].items():
                op, value = thr
                for label, candidate, expected in (
                        ("violating", _violating(op, value), spec["severity"]),
                        ("passing", _passing(op, value), "ok")):
                    with self.subTest(key=spec["key"], genre=genre, case=label):
                        f = _base_features()
                        f[spec["key"]] = candidate
                        if "count_key" in spec:
                            f[spec["count_key"]] = int(candidate)
                        records = scan_en.evaluate(f, genre, True)
                        record = next(r for r in records if r["key"] == spec["key"])
                        self.assertEqual(record["status"], expected)
                        self.assertTrue(record["threshold"])

    def test_short_genre_scores_nothing(self):
        f = _base_features()
        f["sent_cv"] = 0.01
        f["meta_per_1000"] = 50.0
        f["meta_hits"] = 5
        records = scan_en.evaluate(f, "short", True)
        self.assertEqual({r["status"] for r in records} - {"context", "advisory"}, set())

    def test_block_genre_scores_only_structural_groups(self):
        f = _base_features()
        f["sent_cv"] = 0.01
        f["meta_per_1000"] = 50.0
        f["meta_hits"] = 5
        records = scan_en.evaluate(f, "block", True)
        by_key = {r["key"]: r["status"] for r in records}
        self.assertEqual(by_key["sent_cv"], "context")
        self.assertEqual(by_key["meta_per_1000"], "flag")

    def test_count_threshold_is_labelled_any_hit(self):
        f = _base_features()
        f["meta_hits"] = 1
        f["meta_per_1000"] = 1.0
        records = scan_en.evaluate(f, "abstract", True)
        record = next(r for r in records if r["key"] == "meta_per_1000")
        self.assertEqual(record["threshold"], "any hit")


# ─── End to end ────────────────────────────────────────────────────────────

class ScanTests(unittest.TestCase):
    def test_ai_fixture_is_flagged_on_the_expected_dimensions(self):
        self.assertGreaterEqual(scan_en.n_words(AI_FIXTURE), 300)
        result = scan_en.scan(AI_FIXTURE)
        self.assertEqual(result["summary"]["genre"], "abstract")
        flagged = statuses(result, "flag")
        for key in ("sent_cv", "sent_p90_p10", "adj_diff_rel", "meta_per_1000",
                    "init_adv_ai_per_1000", "ing_tail_per_sent",
                    "ai_phrase_per_1000", "ai_high_per_1000",
                    "ai_mid_per_1000"):
            with self.subTest(key=key):
                self.assertIn(key, flagged)
        self.assertEqual(statuses(result, "violation"), set())
        self.assertGreaterEqual(len(result["edit_targets"]), 5)

    def test_human_fixture_has_no_flags_or_violations(self):
        self.assertGreaterEqual(scan_en.n_words(HUMAN_FIXTURE), 300)
        result = scan_en.scan(HUMAN_FIXTURE)
        self.assertEqual(statuses(result, "flag"), set())
        self.assertEqual(statuses(result, "violation"), set())
        self.assertEqual(result["sanitization"], [])

    def test_fixtures_differ_in_sentence_length_variation(self):
        ai = status_of(scan_en.scan(AI_FIXTURE), "sent_cv")
        human = status_of(scan_en.scan(HUMAN_FIXTURE), "sent_cv")
        self.assertEqual(ai, "flag")
        self.assertEqual(human, "ok")

    def test_short_text_is_measured_but_not_flagged(self):
        text = "It is important to note that the sample was small. The effect held. We report both."
        result = scan_en.scan(text)
        self.assertTrue(result["summary"]["below_floor"])
        self.assertEqual(statuses(result, "flag"), set())
        self.assertEqual(statuses(result, "violation"), set())

    def test_forced_genre_is_respected(self):
        result = scan_en.scan(AI_FIXTURE, genre="full")
        self.assertEqual(result["summary"]["genre"], "full")

    def test_auto_genre_selection(self):
        self.assertEqual(scan_en.scan("word " * 450)["summary"]["genre"], "full")
        self.assertEqual(scan_en.scan("word " * 320)["summary"]["genre"], "abstract")
        self.assertEqual(scan_en.scan("word " * 260)["summary"]["genre"], "abstract")
        self.assertEqual(scan_en.scan("word " * 150)["summary"]["genre"], "abstract")
        self.assertEqual(scan_en.scan("word " * 149)["summary"]["genre"], "short")
        self.assertEqual(scan_en.scan("word " * 40)["summary"]["genre"], "short")

    def test_a_real_length_abstract_is_scored(self):
        # The abstract thresholds were calibrated on abstracts with a median
        # of 177 words, so a 150 to 300 word abstract must clear the floor.
        text = ". ".join(AI_FIXTURE.split(". ")[:11]) + "."
        words = scan_en.n_words(text)
        self.assertGreaterEqual(words, 150)
        self.assertLess(words, 300)
        result = scan_en.scan(text)
        self.assertEqual(result["summary"]["genre"], "abstract")
        self.assertFalse(result["summary"]["below_floor"])
        self.assertIn("meta_per_1000", statuses(result, "flag"))

    def test_empty_input_is_an_error(self):
        for text in ("", "   \n\t "):
            with self.subTest(repr=text):
                result = scan_en.scan(text)
                self.assertEqual(result["error"], "empty")
                self.assertIn("empty", result["message"])

    def test_context_group_holds_no_scored_dimension(self):
        scored = {d["key"] for d in scan_en.DIMENSIONS
                  if d["severity"] in ("flag", "soft", "violation")}
        in_context = {d["key"] for d in scan_en.DIMENSIONS if d["group"] == "X"}
        self.assertEqual(scored & in_context, set())
        in_structure = {d["key"] for d in scan_en.DIMENSIONS if d["group"] == "B"}
        self.assertIn("headings_per_1000", in_structure)
        self.assertIn("list_items_per_1000", in_structure)

    def test_block_genre_reports_which_groups_are_scored(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            scan_en.print_report(scan_en.scan(AI_FIXTURE, genre="block"))
        self.assertIn("Block genre", buffer.getvalue())
        self.assertIn("reported as context", buffer.getvalue())

    def test_register_violations_are_separate_from_ai_flags(self):
        text = AI_FIXTURE + (" We can't use the model's weights, and it's gonna be a lot of work! "
                             "This is a really huge problem.")
        result = scan_en.scan(text)
        violations = statuses(result, "violation")
        self.assertIn("contraction_hits", violations)
        self.assertIn("colloquial_hard_hits", violations)
        self.assertIn("exclamation_hits", violations)
        self.assertIn("colloquial_light_hits", statuses(result, "soft"))
        self.assertTrue(any(t["dimension"] == "contraction_hits"
                            for t in result["edit_targets"]))

    def test_leakage_and_placeholders_are_flagged(self):
        text = AI_FIXTURE + " The claim is supported oaicite:1 and needs [insert citation]."
        result = scan_en.scan(text)
        flagged = statuses(result, "flag")
        self.assertIn("leakage_hits", flagged)
        self.assertIn("placeholder_hits", flagged)
        self.assertTrue(result["hits"]["leakage"])
        self.assertTrue(result["hits"]["placeholders"])

    def test_tampering_is_reported_as_its_own_status(self):
        text = AI_FIXTURE + " The sample was" + ZWSP + " small."
        result = scan_en.scan(text)
        self.assertGreater(result["summary"]["tamper"], 0)
        self.assertTrue(any(t["status"] == "tamper" for t in result["edit_targets"]))

    def test_reference_section_is_excluded_from_measurement(self):
        body = AI_FIXTURE
        refs = "\n\nReferences\n\n" + "\n".join(
            "Smith, J. et al. (2020). A title of a paper. Journal of Things, 12(3), 4-5. doi:10.1000/x"
            for _ in range(10))
        result = scan_en.scan(body + refs)
        self.assertGreater(result["summary"]["reference_words_excluded"], 100)
        self.assertEqual(result["summary"]["words"], scan_en.n_words(body))

    def test_result_is_json_serializable_without_nan(self):
        for text in (AI_FIXTURE, HUMAN_FIXTURE, "word " * 50):
            with self.subTest(length=len(text)):
                payload = json.dumps(scan_en._round(scan_en.scan(text)),
                                     allow_nan=False)
                self.assertIn("dimensions", json.loads(payload))

    def test_report_prints_the_notice_and_the_edit_targets(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            scan_en.print_report(scan_en.scan(AI_FIXTURE))
        out = buffer.getvalue()
        self.assertIn("locator, not a detector", out)
        self.assertIn("Edit targets", out)
        self.assertIn("Meta-discourse frames", out)

    def test_report_prints_the_error_for_chinese_text(self):
        buffer = io.StringIO()
        with redirect_stderr(buffer):
            scan_en.print_report(scan_en.scan("这是一段中文文本。"))
        self.assertIn("aigc_scan.py", buffer.getvalue())


# ─── Command line ──────────────────────────────────────────────────────────

class CommandLineTests(unittest.TestCase):
    def _run_bytes(self, payload, *extra):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.txt"
            path.write_bytes(payload)
            return subprocess.run(
                [sys.executable, str(MODULE_PATH), str(path), "--json", *extra],
                capture_output=True, text=True)

    def test_plain_utf8_file_passes_with_no_tamper_finding(self):
        proc = self._run_bytes(HUMAN_FIXTURE.encode("utf-8"))
        self.assertEqual(proc.returncode, 0)
        result = json.loads(proc.stdout)
        self.assertEqual(result["summary"]["tamper"], 0)
        self.assertEqual(result["sanitization"], [])

    def test_bom_at_the_start_of_the_file_is_not_tampering(self):
        proc = self._run_bytes(b"\xef\xbb\xbf" + HUMAN_FIXTURE.encode("utf-8"))
        self.assertEqual(proc.returncode, 0)
        result = json.loads(proc.stdout)
        self.assertEqual(result["summary"]["tamper"], 0)
        self.assertEqual(result["summary"]["words"], scan_en.n_words(HUMAN_FIXTURE))

    def test_crlf_line_endings_are_handled(self):
        proc = self._run_bytes(HUMAN_FIXTURE.replace("\n", "\r\n").encode("utf-8"))
        self.assertEqual(proc.returncode, 0)
        result = json.loads(proc.stdout)
        self.assertEqual(result["sanitization"], [])
        self.assertEqual(result["summary"]["paragraphs"], 4)

    def test_non_utf8_file_exits_with_a_readable_error(self):
        proc = self._run_bytes("The effect was significative. Caf\N{LATIN SMALL LETTER E WITH ACUTE}.".encode("latin-1") * 20)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("UTF-8", proc.stderr)
        self.assertNotIn("Traceback", proc.stderr)

    def test_empty_file_exits_with_a_readable_error(self):
        proc = self._run_bytes(b"   \n")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("empty", proc.stderr)
        self.assertNotIn("aigc_scan.py", proc.stderr)


# ─── Drift guard ───────────────────────────────────────────────────────────

class DriftTests(unittest.TestCase):
    def test_colloquial_list_matches_the_chinese_scanner(self):
        path = ROOT / "scripts" / "aigc_scan.py"
        if not path.exists():
            self.skipTest("aigc_scan.py not present")
        spec = importlib.util.spec_from_file_location("aigc_scan", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(scan_en.COLLOQUIAL_TERMS_EN, module.COLLOQUIAL_TERMS_EN)


if __name__ == "__main__":
    unittest.main()
