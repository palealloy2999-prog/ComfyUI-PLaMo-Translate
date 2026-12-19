import importlib.util
from pathlib import Path
import threading
import unittest
from unittest.mock import Mock, patch


spec = importlib.util.spec_from_file_location("plamo_model_cache_test", Path(__file__).parents[1] / "plamo" / "model_cache.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.cache = module.ModelCache(threading.RLock())
        self.load = Mock(side_effect=lambda: object())
        self.close = Mock()

    def tearDown(self):
        self.cache.clear()

    def test_zero_closes_immediately(self):
        with self.cache.use("a", self.load, self.close, 0) as first:
            self.close.assert_not_called()
        self.close.assert_called_once_with(first)
        self.assertIsNone(self.cache.resource)

    def test_reuse_refreshes_timer_and_stale_expiration_is_ignored(self):
        with patch.object(module.threading, "Timer") as timer:
            with self.cache.use("a", self.load, self.close, 30000) as first:
                pass
            old_token = self.cache.token
            old_timer = self.cache.timer
            with self.cache.use("a", self.load, self.close, 60000) as second:
                self.assertIs(first, second)
                self.cache._expire(old_token)
                self.close.assert_not_called()
            old_timer.cancel.assert_called()
            self.load.assert_called_once()
            self.assertEqual(timer.call_args.args[0], 60)
            self.cache._expire(old_token)
            self.assertIs(self.cache.resource, first)
            self.cache._expire(self.cache.token)
            self.close.assert_called_once_with(first)

    def test_model_switch_deadline_and_zero_replace_retained_resource(self):
        with patch.object(module.threading, "Timer"):
            with self.cache.use("cpu-a", self.load, self.close, 30000) as first:
                pass
            with self.cache.use("cuda-a", self.load, self.close, 30000) as second:
                self.close.assert_called_once_with(first)
                self.assertIsNot(second, first)
            self.cache.deadline = 0  # Covers a delayed timer firing after reuse.
            with self.cache.use("cuda-a", self.load, self.close, 0) as third:
                self.assertIsNot(third, second)
            self.assertEqual(self.load.call_count, 3)
            self.assertEqual(self.close.call_count, 3)

    def test_exception_and_interrupt_clear_model(self):
        for error in (RuntimeError("generation failed"), KeyboardInterrupt()):
            with self.assertRaises(type(error)):
                with self.cache.use("a", self.load, self.close, 30000):
                    raise error
            self.assertIsNone(self.cache.resource)
            self.assertIsNone(self.cache.timer)

    def test_real_timer_releases_idle_resource(self):
        released = threading.Event()
        with self.cache.use("a", self.load, lambda _: released.set(), 20):
            pass
        self.assertTrue(released.wait(2), "idle model was not released")
        self.assertIsNone(self.cache.resource)

    def test_expiration_cannot_release_during_inference(self):
        with patch.object(module.threading, "Timer"):
            with self.cache.use("a", self.load, self.close, 30000):
                pass
            old_token = self.cache.token
            started = threading.Event()
            def expire():
                started.set()
                self.cache._expire(old_token)
            with self.cache.use("a", self.load, self.close, 30000):
                thread = threading.Thread(target=expire)
                thread.start()
                self.assertTrue(started.wait(2))
                self.close.assert_not_called()
            thread.join(2)
            self.assertFalse(thread.is_alive())
            self.close.assert_not_called()
