from __future__ import annotations

from pathlib import Path

from .joblib_memory import JoblibMemoryExecutor


class InstrumentedJoblibMemoryExecutor(JoblibMemoryExecutor):
    def __init__(self, graph, root, environment):
        self.io_read = 0
        self.io_written = 0
        self.io_calls = []
        super().__init__(graph, root, environment)
        for name, cached in list(self.cached.items()):
            self.cached[name] = self._instrument(name, cached)

    def _snapshot(self):
        return {path: (path.stat().st_size, path.stat().st_mtime_ns)
                for path in self.root.rglob("*") if path.is_file()}

    def _instrument(self, name, cached):
        def invoke(*args, **kwargs):
            before = self._snapshot()
            before_calls = self.calls[name]
            value = cached(*args, **kwargs)
            hit = self.calls[name] == before_calls
            args_id = cached._get_args_id(*args, **kwargs)
            item = Path(cached.store_backend.location) / cached.func_id / args_id
            after = self._snapshot()
            read = 0
            written = 0
            if hit:
                read = sum(path.stat().st_size for path in item.rglob("*") if path.is_file())
                self.io_read += read
            else:
                for path, (size, mtime) in after.items():
                    if path not in before or before[path][1] != mtime:
                        written += size
                self.io_written += written
            self.io_calls.append({"node": name, "hit": hit, "bytes_read": read,
                                  "bytes_written": written})
            return value

        return invoke

    def execute(self, configuration):
        self.io_read = 0
        self.io_written = 0
        self.io_calls = []
        result = super().execute(configuration)
        result.metrics["store"]["bytes_read"] = self.io_read
        result.metrics["store"]["bytes_written"] = self.io_written
        result.metrics["io_calls"] = list(self.io_calls)
        result.metrics["io_semantics"] = "Joblib payload files read on hits and new/updated files written on misses"
        return result
