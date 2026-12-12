"""Tests for scripts/fact_gate_en.py.

Background: the gate is the last line of defence against a rewrite that drops
a number or rewords a quotation, so its extraction, normalization and
comparison are each tested directly.
Design intent: every unit type has a positive case, the normalization rules
that make two spellings equal are pinned, and the exit codes are checked
through the command line.
Constraints: standard library only, matching the script. Python 3.9.
"""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "scripts" / "fact_gate_en.py"
SPEC = importlib.util.spec_from_file_location("fact_gate_en", SCRIPT)
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)


class ExtractionTests(unittest.TestCase):
    def test_numbers_keep_leading_zero_and_decimals(self):
        units = gate.extract("The value was 0.05, 12.3 %, 1,204 and .5.")
        self.assertEqual(
            units["number"],
            Counter({"0.05": 1, "12.3": 1, "1,204": 1, ".5": 1}),
        )

    def test_statistical_expressions_normalize_to_the_same_string(self):
        a = gate.extract("t(34) = 2.10, p = .043, R-squared = .24, 95% CI [1.2, 3.4]")
        b = gate.extract("t(34)=2.10, p=.043, R² = .24, 95% CI [1.2,3.4]")
        self.assertEqual(a["statistical expression"], b["statistical expression"])
        self.assertEqual(len(a["statistical expression"]), 4)

    def test_year_inside_a_citation_is_not_counted_as_a_date(self):
        units = gate.extract("The result agrees with prior work (Zhang, 2021).")
        self.assertEqual(units["citation"], Counter({"(Zhang, 2021)": 1}))
        self.assertEqual(units["date"], Counter())
        self.assertEqual(units["number"], Counter())

    def test_citation_forms(self):
        text = ("Smith et al. (2020); (Zhang & Li, 2021); (Zhang 42); "
                "(pp. 14-17); [3-5]; (42)")
        units = gate.extract(text)
        for expected in ("Smith et al. (2020)", "(Zhang & Li, 2021)", "(Zhang 42)",
                         "(pp. 14-17)", "[3-5]", "(42)"):
            with self.subTest(expected=expected):
                self.assertEqual(units["citation"][expected], 1)
        self.assertEqual(sum(units["citation"].values()), 6)

    def test_labels_normalize_across_spellings(self):
        a = gate.extract("As shown in Figure 4, Eq. (2) and Table 2, see Appendix A.")
        b = gate.extract("As shown in Fig. 4, Equation 2 and Tab. 2, see App. A.")
        self.assertEqual(a["label"], b["label"])
        self.assertEqual(sum(a["label"].values()), 4)
        self.assertEqual(a["label"]["table 2"], 1)
        self.assertEqual(a["label"]["appendix a"], 1)
        self.assertNotIn("(2)", a["citation"])

    def test_identifiers_are_extracted_and_mask_their_digits(self):
        text = ("See doi:10.1126/sciadv.adt3813, https://example.org/a?b=1, "
                "arXiv:2406.07016v2 and PMID: 40601754.")
        units = gate.extract(text)
        self.assertEqual(units["identifier"]["10.1126/sciadv.adt3813"], 1)
        self.assertEqual(units["identifier"]["https://example.org/a?b=1"], 1)
        self.assertEqual(units["identifier"]["arXiv:2406.07016v2"], 1)
        self.assertEqual(units["identifier"]["PMID: 40601754"], 1)
        self.assertEqual(units["number"], Counter())

    def test_acronyms_exclude_all_caps_headings(self):
        units = gate.extract("ANOVA and NHANES are used. METHODS")
        self.assertEqual(units["acronym"], Counter({"ANOVA": 1, "NHANES": 1}))

    def test_quoted_spans_in_straight_and_curly_quotes(self):
        text = 'The committee called it "a reasonable compromise" and “another phrase”.'
        units = gate.extract(text)
        self.assertEqual(
            units["quoted span"],
            Counter({"a reasonable compromise": 1, "another phrase": 1}),
        )

    def test_latin_abbreviations(self):
        text = "The estimate is noisy, i.e. the interval is wide, e.g. above 5; cf. Smith; ibid."
        self.assertEqual(
            gate.extract(text)["Latin abbreviation"],
            Counter({"ie": 1, "eg": 1, "cf": 1, "ibid": 1}),
        )

    def test_latin_abbreviation_inside_a_citation_is_not_counted_twice(self):
        units = gate.extract("Smith et al. (2020) report a shift, as noted e.g. earlier.")
        self.assertEqual(units["citation"], Counter({"Smith et al. (2020)": 1}))
        self.assertEqual(units["Latin abbreviation"], Counter({"eg": 1}))

    def test_upper_case_words_are_not_latin_abbreviations(self):
        units = gate.extract("The CA and VS groups were compared with SIC data.")
        self.assertEqual(units["Latin abbreviation"], Counter())

    def test_long_and_multiline_quotations_are_extracted(self):
        long_quote = " ".join(["the archive was arranged by donor"] * 20)
        self.assertGreater(len(long_quote), 200)
        text = ('He writes that "%s" today.\n'
                'She adds, “the catalogue\nis an interpretation” later.' % long_quote)
        spans = gate.extract(text)["quoted span"]
        self.assertEqual(spans[long_quote], 1)
        self.assertEqual(spans["the catalogue is an interpretation"], 1)


class CompareTests(unittest.TestCase):
    def test_identical_text_passes(self):
        text = "The effect was significant, t(34) = 2.10, p = .043."
        result = gate.compare(text, text)
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["lost_total"], 0)
        self.assertEqual(result["added_total"], 0)

    def test_lost_number_fails(self):
        result = gate.compare("The value was 12.3 %.", "The value was high.")
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["types"]["number"]["lost"], [("12.3", 1)])

    def test_changed_leading_zero_is_a_loss_and_an_addition(self):
        result = gate.compare("p = .043", "p = 0.043")
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["types"]["statistical expression"]["lost"],
                         [("p=.043", 1)])
        self.assertEqual(result["types"]["statistical expression"]["added"],
                         [("p=0.043", 1)])

    def test_lost_second_occurrence_fails(self):
        original = ("The method (Zhang, 2021) is used. "
                    "The result (Zhang, 2021) agrees.")
        candidate = "The method (Zhang, 2021) is used. The result agrees."
        result = gate.compare(original, candidate)
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["types"]["citation"]["lost"],
                         [("(Zhang, 2021)", 1)])

    def test_added_number_is_a_warning_not_a_failure(self):
        result = gate.compare("The value was high.", "The value was 15.")
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["added_total"], 1)
        self.assertEqual(result["types"]["number"]["added"], [("15", 1)])

    def test_reworded_quotation_fails(self):
        result = gate.compare('The committee called it "a reasonable compromise".',
                              'The committee called it "a fair deal".')
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["types"]["quoted span"]["lost"],
                         [("a reasonable compromise", 1)])
        self.assertEqual(result["types"]["quoted span"]["added"],
                         [("a fair deal", 1)])

    def test_dropped_block_quotation_fails(self):
        quote = " ".join(["the archive was arranged by donor"] * 20)
        result = gate.compare('The author writes, "%s" and moves on.' % quote,
                              "The author writes and moves on.")
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["types"]["quoted span"]["lost"], [(quote, 1)])

    def test_dropped_or_expanded_latin_abbreviation_fails(self):
        original = "The estimate is noisy, i.e. the interval is wide."
        result = gate.compare(original, "The estimate is noisy, and the interval is wide.")
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["types"]["Latin abbreviation"]["lost"], [("ie", 1)])
        result = gate.compare("Several factors matter, e.g. temperature.",
                              "Several factors matter, for example temperature.")
        self.assertEqual(result["status"], "fail")

    def test_latin_abbreviation_survives_a_rewrite_around_it(self):
        original = "The estimate is noisy, i.e. the interval is wide. We report both bounds."
        candidate = "The estimate is noisy, i.e. the interval is wide. Both bounds are reported."
        self.assertEqual(gate.compare(original, candidate)["status"], "pass")

    def test_lost_entity_fails(self):
        result = gate.compare("NHANES was used.", "The survey was used.",
                              entities=["NHANES"])
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["entity_lost"], 1)
        self.assertEqual(result["entities"][0]["lost"], 1)

    def test_entity_survives_reordering(self):
        result = gate.compare("NHANES was used as the reference cohort.",
                              "The reference cohort was NHANES.",
                              entities=["NHANES"])
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["entity_lost"], 0)

    def test_length_ratio(self):
        result = gate.compare("one two three four five six seven eight nine ten",
                              "one two three four five")
        self.assertEqual(result["length_ratio"], 0.5)

    def test_result_is_json_serializable(self):
        result = gate.compare("The value was 12.3 %.", "The value was high.")
        payload = json.dumps(result, allow_nan=False)
        self.assertEqual(json.loads(payload)["status"], "fail")


class CommandLineTests(unittest.TestCase):
    def _run(self, original, candidate, *extra):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "original.txt"
            b = Path(tmp) / "candidate.txt"
            a.write_text(original, encoding="utf-8")
            b.write_text(candidate, encoding="utf-8")
            return subprocess.run(
                [sys.executable, str(SCRIPT), str(a), str(b), *extra],
                capture_output=True, text=True)

    def test_failing_candidate_exits_1(self):
        proc = self._run("The value was 12.3 %.", "The value was high.")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("FAIL", proc.stdout)

    def test_passing_candidate_exits_0(self):
        proc = self._run("The value was 12.3 %.", "The value was 12.3 %.")
        self.assertEqual(proc.returncode, 0)
        self.assertIn("PASS", proc.stdout)

    def test_json_output(self):
        proc = self._run("The value was 12.3 %.", "The value was high.",
                         "--json")
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(json.loads(proc.stdout)["lost_total"], 1)

    def test_entity_option(self):
        proc = self._run("NHANES was used.", "The survey was used.",
                         "--entity", "NHANES")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("NHANES", proc.stdout)

    def test_missing_file_exits_2(self):
        proc = subprocess.run(
            [sys.executable, str(SCRIPT), "no-such-original.txt", "no-such.txt"],
            capture_output=True, text=True)
        self.assertEqual(proc.returncode, 2)

    def test_entities_file_with_crlf_line_endings(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "original.txt"
            b = Path(tmp) / "candidate.txt"
            e = Path(tmp) / "entities.txt"
            a.write_text("NHANES was used.", encoding="utf-8")
            b.write_text("The survey was used.", encoding="utf-8")
            e.write_bytes(b"NHANES\r\n")
            proc = subprocess.run(
                [sys.executable, str(SCRIPT), str(a), str(b),
                 "--entities-file", str(e)],
                capture_output=True, text=True)
            self.assertEqual(proc.returncode, 1)
            self.assertIn("NHANES", proc.stdout)

    def test_non_utf8_file_exits_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "original.txt"
            a.write_bytes("Caf\N{LATIN SMALL LETTER E WITH ACUTE}".encode("latin-1"))
            proc = subprocess.run(
                [sys.executable, str(SCRIPT), str(a), str(a)],
                capture_output=True, text=True)
            self.assertEqual(proc.returncode, 2)
            self.assertIn("UTF-8", proc.stderr)
            self.assertNotIn("Traceback", proc.stderr)

    def test_bom_at_the_start_of_a_file_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "original.txt"
            b = Path(tmp) / "candidate.txt"
            a.write_bytes(b"\xef\xbb\xbf" + "The value was 12.3 %.".encode("utf-8"))
            b.write_text("The value was 12.3 %.", encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(SCRIPT), str(a), str(b)],
                capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0)


if __name__ == "__main__":
    unittest.main()
