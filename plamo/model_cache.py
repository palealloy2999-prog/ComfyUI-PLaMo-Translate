"""One idle model, shared by the translation backends."""

from contextlib import contextmanager
import threading
import time


class ModelCache:
    def __init__(self, lock):
        self.lock = lock
        self.key = None
        self.resource = None
        self.close = None
        self.timer = None
        self.token = None
        self.deadline = 0

    def _clear(self):
        if self.timer is not None:
            self.timer.cancel()
        self.timer = self.token = None
        resource, close = self.resource, self.close
        self.resource = self.close = self.key = None
        self.deadline = 0
        if resource is not None:
            close(resource)

    def clear(self):
        with self.lock:
            self._clear()

    def _expire(self, token):
        with self.lock:
            # A cancelled timer may already be waiting for this lock.
            if self.token is token:
                self._clear()

    @contextmanager
    def use(self, key, load, close, keep_alive):
        # The timer must never release a model while inference is using it.
        with self.lock:
            if self.resource is not None and (key != self.key or time.monotonic() >= self.deadline):
                self._clear()
            if self.timer is not None:
                self.timer.cancel()
            self.timer = self.token = None
            if self.resource is None:
                self.resource = load()
                self.key, self.close = key, close
            try:
                yield self.resource
            except BaseException:
                self._clear()
                raise
            else:
                if keep_alive == 0:
                    self._clear()
                else:
                    self.deadline = time.monotonic() + keep_alive / 1000
                    self.token = token = object()
                    self.timer = threading.Timer(keep_alive / 1000, self._expire, args=(token,))
                    self.timer.daemon = True
                    try:
                        self.timer.start()
                    except BaseException:
                        self._clear()
                        raise
