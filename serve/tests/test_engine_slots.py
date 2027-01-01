"""serve/engine/slots.py: first-come admission to the batch slots among eligible requests."""
import unittest

from serve.engine.slots import AdmissionQueue


class TicketOrder(unittest.TestCase):
    def test_the_oldest_waiter_takes_the_next_free_slot(self):
        queue = AdmissionQueue()
        first, second = queue.join(), queue.join()
        self.assertTrue(queue.may_go(first))
        self.assertFalse(queue.may_go(second))

    def test_leaving_lets_the_next_waiter_go(self):
        queue = AdmissionQueue()
        first, second = queue.join(), queue.join()
        queue.leave(first)
        self.assertTrue(queue.may_go(second))

    def test_a_pinned_waiter_keeps_its_turn_when_the_session_is_busy(self):
        queue = AdmissionQueue()
        queue.join("busy-session")
        queue.join()
        # Both have tickets in arrival order and both stay queued
        self.assertEqual(len(queue), 2)
        self.assertTrue(queue.may_go(queue.waiters[-1], {"busy-session"}))

    def test_a_pinned_session_can_go_when_not_busy(self):
        queue = AdmissionQueue()
        first = queue.join("session-a")
        self.assertTrue(queue.may_go(first, {"session-b"}))

    def test_the_queue_counts_its_waiters(self):
        queue = AdmissionQueue()
        before = len(queue)
        queue.join()
        queue.join()
        self.assertEqual(len(queue), before + 2)


class RoomOrder(unittest.TestCase):
    def test_the_oldest_waiting_room_asker_goes_first(self):
        queue = AdmissionQueue()
        first, second = queue.arrive(), queue.arrive()
        queue.room_may_ask(first, 0, False)
        queue.room_refused(first, 1)
        # second may not jump the line while first waits for its next slot end
        self.assertFalse(queue.room_may_ask(second, 1, False))
        queue.room_leave(first)
        self.assertTrue(queue.room_may_ask(second, 1, False))

    def test_a_refused_waiter_asks_again_after_the_next_slot_end(self):
        queue = AdmissionQueue()
        waiter = queue.arrive()
        queue.room_may_ask(waiter, 0, False)
        queue.room_refused(waiter, 1)
        self.assertFalse(queue.room_may_ask(waiter, 1, False))
        self.assertTrue(queue.room_may_ask(waiter, 2, False))

    def test_leaving_the_room_promotes_the_next_waiter(self):
        queue = AdmissionQueue()
        first, second = queue.arrive(), queue.arrive()
        queue.room_may_ask(first, 0, False)
        queue.room_leave(first)
        self.assertTrue(queue.room_may_ask(second, 0, False))

    def test_a_refused_head_keeps_the_room_until_its_next_end(self):
        queue = AdmissionQueue()
        first, second = queue.arrive(), queue.arrive()
        queue.room_may_ask(first, 0, False)
        queue.room_refused(first, 3)
        self.assertTrue(queue.room_may_ask(first, 4, False))
        self.assertFalse(queue.room_may_ask(second, 4, False))


if __name__ == "__main__":
    unittest.main()
