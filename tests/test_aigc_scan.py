import importlib.util
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path


MODULE_PATH = Path(__file__).parents[1] / "scripts" / "aigc_scan.py"
SPEC = importlib.util.spec_from_file_location("aigc_scan", MODULE_PATH)
aigc_scan = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(aigc_scan)


class SentenceSplittingTests(unittest.TestCase):
    def test_ascii_period_ends_sentence_without_splitting_decimal(self):
        text = "第一句话使用英文句号. 第二句话包含 3.14 这个数值. 第三句话使用中文句号。"

        self.assertEqual(
            aigc_scan.split_sentences(text),
            [
                "第一句话使用英文句号",
                "第二句话包含 3.14 这个数值",
                "第三句话使用中文句号",
            ],
        )


class TemplatePatternTests(unittest.TestCase):
    def test_paired_contrast_templates_are_counted(self):
        text = (
            "这不是数据不足, 而是采样范围太窄. "
            "模型结果不代表真实疗效. "
            "但至少提供了一个方向."
        )

        result = aigc_scan.count_template_matches(text)

        self.assertEqual(result["count"], 3)

    def test_related_contrast_closures_are_counted(self):
        text = (
            "模型分数不等于实际疗效. "
            "结果不一定成立, 但仍可以继续验证. "
            "即使样本数量较少, 也要记录具体限制."
        )

        result = aigc_scan.count_template_matches(text)

        self.assertEqual(result["count"], 3)


class ColloquialTermTests(unittest.TestCase):
    def test_colloquial_terms_are_flagged(self):
        text = "一测就发现这方法真的强，手感直接拉满，说白了就是好几个原因撑起来的。"

        result = aigc_scan.count_colloquial_terms(text)

        self.assertGreater(result["count"], 0)
        self.assertIn("手感", result["terms"])
        self.assertIn("说白了", result["terms"])
        self.assertIn("撑起来", result["terms"])

    def test_clean_academic_text_has_no_colloquial_hits(self):
        text = (
            "实验数据显示该方法的误差低于对照组约 12%。"
            "这一现象可能同时受温度和浓度两个因素影响。"
        )

        result = aigc_scan.count_colloquial_terms(text)

        self.assertEqual(result["count"], 0)
        self.assertEqual(result["terms"], [])

    def test_light_colloquial_phrases_are_flagged(self):
        # issue #8 的反例：书面语轻度口语，旧词库漏检
        text = (
            "这里的麻烦来了：样本量不足。"
            "说的就是采样范围这个问题，跟着改就是了。"
            "搞不好还会引入新的偏差，说白了这个问题压根没解决。"
        )

        result = aigc_scan.count_colloquial_terms(text)

        self.assertGreaterEqual(result["count"], 5)
        for term in ["麻烦来了", "说的就是", "跟着改就是了", "搞不好", "压根"]:
            self.assertIn(term, result["terms"])

    def test_formal_hedging_is_not_flagged_as_light_colloquial(self):
        # 书面限定语与推断表达不应误报
        text = (
            "该结果与假设基本一致，但样本代表性可能存在一定局限。"
            "后续研究需要进一步验证这一推断在不同条件下的适用性。"
        )

        result = aigc_scan.count_colloquial_terms(text)

        self.assertEqual(result["count"], 0)


class DashDensityTests(unittest.TestCase):
    def test_paragraph_with_two_dashes_is_over_limit(self):
        paragraphs = ["这是一个结论——它很重要——但还需要验证。"]

        result = aigc_scan.analyze_dash_density(paragraphs)

        self.assertEqual(result["total_dashes"], 2)
        self.assertEqual(result["over_limit_paras"], 1)

    def test_single_dash_per_paragraph_is_allowed(self):
        paragraphs = ["这是一个结论——它需要进一步验证。", "第二段只有一个——破折号。"]

        result = aigc_scan.analyze_dash_density(paragraphs)

        self.assertEqual(result["over_limit_paras"], 0)


class EnglishDetectionTests(unittest.TestCase):
    AI_SAMPLE = (
        "Delving into the intricacies of neural architectures, this tapestry of "
        "methods showcases remarkable advancements, underscoring its pivotal role "
        "in the evolving landscape of the field."
    )

    def test_ai_vocab_high_tier_hits_are_detected(self):
        result = aigc_scan.count_ai_vocab_en(self.AI_SAMPLE)

        self.assertGreaterEqual(result["high_tier"]["count"], 5)
        for term in ["delving", "intricacies", "tapestry", "showcases", "pivotal"]:
            self.assertIn(term, result["high_tier"]["terms"])

    def test_ai_vocab_ignores_case_and_matches_word_boundaries(self):
        result = aigc_scan.count_ai_vocab_en("Delve deeper. The DELVE method. Delving.")

        self.assertEqual(result["high_tier"]["count"], 3)

    def test_plain_english_has_no_high_tier_hits(self):
        text = (
            "We measured the reaction rate at three temperatures. "
            "The rate increased with temperature, as shown in Table 2. "
            "Errors were estimated from five repeated trials."
        )

        result = aigc_scan.count_ai_vocab_en(text)

        self.assertEqual(result["high_tier"]["count"], 0)
        self.assertEqual(result["mid_tier"]["count"], 0)

    def test_english_colloquial_terms_are_flagged_by_category(self):
        text = (
            "The results were kinda surprising. At the end of the day, "
            "there were a lot of hyperparameters, and we can't figure out why."
        )

        result = aigc_scan.count_colloquial_en(text)

        self.assertGreaterEqual(result["count"], 4)
        self.assertIn("slang", result["categories"])
        self.assertIn("conversational", result["categories"])
        self.assertIn("light", result["categories"])

    def test_clean_english_has_no_colloquial_hits(self):
        text = (
            "The model achieved higher accuracy than the baseline. "
            "This improvement suggests that the proposed loss function is effective."
        )

        result = aigc_scan.count_colloquial_en(text)

        self.assertEqual(result["count"], 0)

    def test_contractions_are_detected_but_possessives_are_not(self):
        text = "We can't ignore the model's bias; it's evident in the data."

        result = aigc_scan.count_contractions_en(text)

        self.assertEqual(result["count"], 2)
        self.assertIn("can't", result["terms"])
        self.assertIn("it's", result["terms"])

    def test_structure_tells_are_detected(self):
        text = (
            "The framework serves as a bridge between theory and practice. "
            "It's not just a faster model; it's a fundamentally different approach."
        )

        result = aigc_scan.count_structure_tells_en(text)

        self.assertEqual(result["copula_avoidance"], 1)
        self.assertEqual(result["negative_parallelism"], 1)

    def test_detect_language_routes_by_cjk_ratio(self):
        self.assertEqual(aigc_scan.detect_language("这是一段中文文本，包含足够的中文字符。"), "zh")
        self.assertEqual(aigc_scan.detect_language("This is an English paragraph about methods."), "en")

    def test_scan_adds_english_dimensions_for_english_text(self):
        result = aigc_scan.scan(self.AI_SAMPLE + " We can't explain it. Nothing works. Nothing helps.")

        self.assertEqual(result["summary"]["language"], "en")
        self.assertIn("ai_vocab_en", result)
        self.assertIn("colloquial_en", result)
        self.assertIn("contractions_en", result)
        self.assertIn("structure_tells_en", result)
        self.assertGreater(result["ai_vocab_en"]["high_tier"]["count"], 0)
        self.assertEqual(result["burstiness"]["unit"], "词")

    def test_scan_keeps_chinese_dimensions_for_chinese_text(self):
        result = aigc_scan.scan("实验数据显示该方法误差低于对照组约 12%，结果稳定。")

        self.assertEqual(result["summary"]["language"], "zh")
        self.assertNotIn("ai_vocab_en", result)


class LanguageGateNoticeTests(unittest.TestCase):
    """语言闸门是双向的。

    背景：SKILL.md 的语言闸门要求英文文本只走英文轨，但模型或用户可能误跑中文扫描器。
    设计意图：中文扫描器遇到英文文本时在报告里指路，遇到中文文本时输出与以前完全一致。
    约束：只断言提示的有无，不断言任何数值，数值由其余测试覆盖。
    """

    ENGLISH = (
        "This study examines the multifaceted relationship between digital archives "
        "and historiography. It is important to note that these archives play a "
        "pivotal role in reshaping scholarly inquiry."
    )
    CHINESE = "实验数据显示该方法误差低于对照组约 12%，结果稳定。该方法在三组数据上均成立。"

    def _report(self, text):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            aigc_scan.print_report(aigc_scan.scan(text))
        return buffer.getvalue()

    def test_english_text_gets_a_pointer_to_the_english_track(self):
        out = self._report(self.ENGLISH)

        self.assertIn("语言闸门", out)
        self.assertIn("scripts/aigc_scan_en.py", out)
        self.assertIn("English track", out)
        self.assertNotIn("需要多轮深度改写", out)

    def test_chinese_text_gets_no_notice(self):
        out = self._report(self.CHINESE)

        self.assertNotIn("语言闸门", out)
        self.assertIn("建议:", out)

    def test_report_survives_text_with_fewer_than_three_sentences(self):
        # 与 issue #6 修过的「段落数不足 3」同类：句数不足 3 时变异系数没有定义，
        # 报告应打印 n/a 和「数据不足」，而不是抛 KeyError。
        out = self._report("实验数据显示该方法误差低于对照组约 12%，结果稳定。")

        self.assertIn("变异系数 CV: n/a", out)
        self.assertIn("数据不足", out)
        self.assertIn("建议:", out)


class ScanIntegrationTests(unittest.TestCase):
    def test_scan_includes_new_dimensions(self):
        result = aigc_scan.scan("这方法真的强——手感拉满——说白了就是好用。")

        self.assertIn("colloquial", result)
        self.assertIn("dash_density", result)
        self.assertGreater(result["colloquial"]["count"], 0)
        self.assertEqual(result["dash_density"]["over_limit_paras"], 1)


if __name__ == "__main__":
    unittest.main()
