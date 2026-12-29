"""Local portal only. These are host-wide Windows counters, not worker faults."""

from experiments.phase14b.cpu_smoke import START_BYTES


class PagingGuard:
    SUSTAINED = 8.0
    MAX_WAIT = 20.0  # Includes the initial observation period.
    QUIET = 2.0

    def __init__(self):
        self.started = self.quiet_since = None
        self.recovering = False

    def observe(self, row, now):
        """Return True while dispatch is paused. LocalServer checks emergency limits first."""
        writing = row["page_writes_per_sec"] >= 20
        busy = writing or row["page_reads_per_sec"] >= 50
        if self.started is None:
            if not busy:
                return False
            self.started = now
        elapsed = now - self.started
        if elapsed >= self.MAX_WAIT:
            raise MemoryError("Windows hard-page I/O recovery deadline expired.")
        if busy:
            self.quiet_since = None
            if elapsed >= self.SUSTAINED:
                reserve = min(row["available_physical_bytes"],
                              row["commit_limit_bytes"] - row["committed_bytes"])
                if writing or reserve < START_BYTES:
                    raise MemoryError("Sustained Windows hard-page I/O with writes or limited reserve.")
                self.recovering = True
            return True
        if self.recovering:
            if self.quiet_since is None:
                self.quiet_since = now
            if now - self.quiet_since < self.QUIET:
                return True
        self.started = self.quiet_since = None
        self.recovering = False
        return False
