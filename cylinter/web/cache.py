"""Caching for methods that are called from several threads."""

import functools
import threading
from collections import OrderedDict


def once_per_key(maxsize):
    """Cache a method; concurrent calls for one key compute it only once."""
    def decorate(func):
        cache, locks, guard = OrderedDict(), {}, threading.Lock()

        @functools.wraps(func)
        def wrapper(*key):
            with guard:
                lock = locks.setdefault(key, threading.Lock())
            with lock:
                with guard:
                    if key in cache:
                        cache.move_to_end(key)
                        return cache[key]
                value = func(*key)
                with guard:
                    cache[key] = value
                    while len(cache) > maxsize:
                        old, _ = cache.popitem(last=False)
                        locks.pop(old, None)
                return value
        return wrapper
    return decorate
