"""serve/docs_api.py: the docs' query terms and section splitting."""
import unittest

from serve.docs_api import query_terms, split_sections


class QueryTerms(unittest.TestCase):
    def test_filler_words_are_dropped(self):
        self.assertEqual(query_terms("what are the models"), ["model"])

    def test_a_word_matches_its_forms(self):
        self.assertEqual(query_terms("restarting"), ["restart"])
        self.assertEqual(query_terms("models"), ["model"])

    def test_all_filler_words_still_give_the_words(self):
        self.assertEqual(query_terms("how to"), ["how", "to"])

    def test_a_dashed_flag_stays_one_word(self):
        self.assertEqual(query_terms("gpu-mode"), ["gpu-mode"])


class SplitSections(unittest.TestCase):
    def test_sections_run_to_the_next_heading(self):
        sections = split_sections("# Title\nintro\n## One\none body\n")
        self.assertEqual([(s["level"], s["heading"]) for s in sections], [(1, "Title"), (2, "One")])
        self.assertEqual(sections[1]["body"], "one body")

    def test_a_heading_inside_a_code_fence_is_text(self):
        text = "## Two\n- a\n- b\n```\n## not a heading\n```\n"
        sections = split_sections(text)
        self.assertEqual(len([s for s in sections if s["level"] == 2]), 1)

    def test_text_before_the_first_heading_is_level_zero(self):
        sections = split_sections("preamble\n# Title\nbody\n")
        self.assertEqual(sections[0]["level"], 0)
        self.assertEqual(sections[0]["body"], "preamble")

    def test_a_section_ends_at_the_next_higher_heading(self):
        sections = split_sections("# T\n## A\na\n## B\nb\n# U\n")
        one = next(s for s in sections if s["heading"] == "A")
        two = next(s for s in sections if s["heading"] == "B")
        self.assertEqual((one["start"], one["end"]), (1, 3))
        self.assertEqual((two["start"], two["end"]), (3, 5))


if __name__ == "__main__":
    unittest.main()
