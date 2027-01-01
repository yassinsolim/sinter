"""serve/util/lazy.py: the value is built on first use, once, by whichever thread asks first."""
import threading
import unittest

from serve.util.lazy import Lazy


class LazyValue(unittest.TestCase):
    def test_the_value_is_built_on_first_use(self):
        calls = []

        def make():
            calls.append(1)
            return "value"

        lazy = Lazy(make)
        self.assertFalse(lazy.built)
        self.assertEqual(lazy.get(), "value")
        self.assertEqual(calls, [1])
        self.assertTrue(lazy.built)

    def test_a_second_use_returns_the_first_value(self):
        calls = []
        lazy = Lazy(lambda: calls.append(1) or "value")

        self.assertEqual(lazy.get(), "value")
        self.assertEqual(lazy.get(), "value")
        self.assertEqual(len(calls), 1)

    def test_threads_share_one_build(self):
        build_lock = threading.Lock()
        built = []
        entered = threading.Barrier(2, timeout=5)

        def slow_make():
            with build_lock:
                built.append(1)
            return "shared"

        lazy = Lazy(slow_make)
        results = []

        def reader():
            lazy.get()
            entered.wait()
            results.append(lazy.get())

        threads = [threading.Thread(target=reader) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(5)

        self.assertEqual(sorted(results), ["shared", "shared"])
        self.assertEqual(len(built), 1)


if __name__ == "__main__":
    unittest.main()
