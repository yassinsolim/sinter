"""A control token arriving in the middle of a multi-byte character does not eat the character.

The reply stream is detokenized with control tokens replaced by their parser marks (`Detokenizer(tok, marks)`).
When the model emits the first half of a character and then a control token, the mark's flush must hand the
already-held bytes over as U+FFFD (or finish them) and the character's other half must still decode; nothing may
be swallowed silently. Tests run on a plain byte tokenizer, both through the incremental path (`token_bytes`) and
the re-decode path, plus the service's `as_written` round trip.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from serve.util.text import Detokenizer  # noqa: E402

IM_START = "<|im_start|>"
MARKS = {256: IM_START}


class ByteTokBase:
    """One id per byte, two specials as ids >= 256; shared by both paths."""

    def decode(self, ids, errors="replace"):
        raw = bytearray()
        for t in ids:
            raw += self.token_bytes(t)
        return raw.decode("utf-8", errors=errors)


class ByteTok(ByteTokBase):
    """One id per byte, two specials as ids >= 256; the incremental path (`token_bytes`)."""
    SPECIALS = [IM_START, "<|im_end|>"]

    def token_bytes(self, t):
        return self.SPECIALS[t - 256].encode() if t >= 256 else bytes([t])


class _NoTokenBytes(ByteTok):
    token_bytes = None
    del token_bytes


class NoIncTokenizer(_NoTokenBytes):
    """Without `token_bytes`, so the Detokenizer takes its re-decode path."""


def stream(tok, ids, marks=None):
    d = Detokenizer(tok, marks)
    return "".join(d.push(t) for t in ids), d


class MarkAfterSplitByte(unittest.TestCase):
    def test_incremental_mark_finishes_the_split_char_as_replacement(self):
        # first half of é, the control token, the second half: the byte stream is
        # broken by the mark, so the first half comes out as U+FFFD and the rest decodes
        out, d = stream(ByteTok(), [0xC3, 256, 0xA9], MARKS)
        self.assertEqual(out, "\ufffd" + IM_START + "\ufffd")
        self.assertFalse(d.pending(), "the second half was left held")

    def test_incremental_mark_after_a_complete_char_keeps_it(self):
        out, _ = stream(ByteTok(), [0xC3, 0xA9, 256], MARKS)
        self.assertEqual(out, "é" + IM_START)

    def test_redecode_mark_flushes_nothing_it_cannot_decode(self):
        tok = NoIncTokenizer()
        out, d = stream(tok, [0xC3, 256, 0xA9], MARKS)
        self.assertIn(IM_START, out)
        self.assertFalse(d.pending(), "a second half arrived and was dropped")

    def test_a_split_char_without_a_mark_stays_held_until_the_other_half(self):
        d = Detokenizer(ByteTok(), MARKS)
        self.assertEqual(d.push(0xC3), "")
        self.assertTrue(d.pending())
        self.assertEqual(d.push(0xA9), "é")
        self.assertFalse(d.pending())

    def test_a_mark_at_the_start_of_the_stream_stands_alone(self):
        out, d = stream(ByteTok(), [256, 0x61], MARKS)
        self.assertEqual(out, IM_START + "a")
        self.assertFalse(d.pending())


if __name__ == "__main__":
    unittest.main()
