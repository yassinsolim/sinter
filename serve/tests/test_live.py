"""serve/live.py: the requests being answered, and the answer-now signal."""
import unittest

from serve.live import FINISHED_KEPT, AnswerNowRefused, LiveRequests


class AnswerNow(unittest.TestCase):
    def setUp(self):
        self.live = LiveRequests()

    def test_a_thinking_request_learns_it_should_answer(self):
        req = self.live.open("req-1", session="s1")
        req.thinking = True
        result = self.live.answer_now(request_id="req-1")
        self.assertEqual(result["state"], "queued")
        self.assertTrue(req.answer_now.is_set())

    def test_a_finished_request_says_so(self):
        req = self.live.open("req-1", session="s1")
        req.thinking = True
        self.live.close(req)
        with self.assertRaises(AnswerNowRefused) as ctx:
            self.live.answer_now(request_id="req-1")
        self.assertEqual(ctx.exception.status, 409)
        self.assertEqual(ctx.exception.state, "finished")

    def test_an_ended_request_answers_by_its_client_id(self):
        req = self.live.open("req-1", client_id="c-1")
        req.thinking = True
        self.live.close(req)
        with self.assertRaises(AnswerNowRefused) as ctx:
            self.live.answer_now(request_id="c-1")
        self.assertEqual(ctx.exception.code, "not_thinking")

    def test_an_unknown_request_is_a_404(self):
        with self.assertRaises(AnswerNowRefused) as ctx:
            self.live.answer_now(request_id="nope")
        self.assertEqual(ctx.exception.status, 404)

    def test_a_request_without_thinking_cannot_be_asked(self):
        req = self.live.open("req-1")
        req.thinking = False
        with self.assertRaises(AnswerNowRefused) as ctx:
            self.live.answer_now(request_id="req-1")
        self.assertEqual(ctx.exception.state, "queued")


class Lookup(unittest.TestCase):
    def setUp(self):
        self.live = LiveRequests()

    def test_no_target_names_the_request(self):
        with self.assertRaises(AnswerNowRefused) as ctx:
            self.live.answer_now()
        self.assertEqual(ctx.exception.code, "no_target")

    def test_the_newest_request_in_a_session_wins(self):
        first = self.live.open("a", session="s")
        second = self.live.open("b", session="s")
        result = self.live.answer_now(session="s")
        self.assertEqual(result["request_id"], second.id)
        self.assertFalse(first.answer_now.is_set())

    def test_finished_ids_are_capped(self):
        for n in range(FINISHED_KEPT + 10):
            req = self.live.open(f"r{n}")
            self.live.close(req)
        self.assertEqual(len(self.live.finished), FINISHED_KEPT)
        with self.assertRaises(AnswerNowRefused):
            self.live.answer_now(request_id="r0")


if __name__ == "__main__":
    unittest.main()
