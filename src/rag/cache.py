import hashlib
import os
import pickle
import time
from typing import Any, Callable

from rag.config import get_settings


class DiskCache:
    def __init__(self, directory: str | None = None):
        settings = get_settings()
        self.directory = directory or settings.cache_path

    def path_for(self, key: str) -> str:
        digest = hashlib.md5(key.encode()).hexdigest()
        return os.path.join(self.directory, f"{digest}.pkl")

    def get(self, key: str) -> Any | None:
        if not get_settings().cache_enabled:
            return None
        path = self.path_for(key)
        if not os.path.exists(path):
            return None
        with open(path, "rb") as f:
            return pickle.load(f)

    def set(self, key: str, value: Any) -> None:
        if not get_settings().cache_enabled:
            return
        os.makedirs(self.directory, exist_ok=True)
        with open(self.path_for(key), "wb") as f:
            pickle.dump(value, f)


def call_key(name: str, args: tuple, kwargs: dict) -> str:
    return f"{name}:{repr(args)}:{repr(sorted(kwargs.items()))}"


def cached(fn: Callable) -> Callable:
    name = fn.__name__

    def wrapper(*args, **kwargs):
        cache = DiskCache()
        key = call_key(name, args, kwargs)
        hit = cache.get(key)
        if hit is not None:
            return hit
        result = fn(*args, **kwargs)
        cache.set(key, result)
        return result

    return wrapper


class CacheWithTTL(DiskCache):
    def get_with_ttl(self, key: str, ttl_seconds: int) -> Any | None:
        if not get_settings().cache_enabled:
            return None
        path = self.path_for(key)
        if not os.path.exists(path):
            return None
        with open(path, "rb") as f:
            value, saved_at = pickle.load(f)
        if time.time() - saved_at > ttl_seconds:
            return None
        return value

    def put_with_ttl(self, key: str, value: Any) -> None:
        self.set(key, (value, time.time()))


def dict_key(prefix: str, mapping: dict) -> str:
    return f"{prefix}:{repr(sorted(mapping.items()))}"