import unittest

from screenspot_instructions import get_instruction


class InstructionVariantTests(unittest.TestCase):
    def test_positive_description_accepts_corrected_spelling(self):
        self.assertEqual(get_instruction({"description": "a cross"}, "en", "positive", "description"), "a cross")

    def test_chinese_uses_translation_and_keeps_unsupported_variants_explicit(self):
        sample = {"instruction": "close", "instruction_cn": "关闭"}
        self.assertEqual(get_instruction(sample, "cn", "positive", "instruction"), "关闭")
        with self.assertRaises(AttributeError):
            get_instruction(sample, "cn", "negative", "instruction")
        with self.assertRaises(AttributeError):
            get_instruction(sample, "cn", "positive", "action")
