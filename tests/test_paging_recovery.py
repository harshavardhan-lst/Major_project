from unittest import TestCase
from unittest.mock import Mock, patch

from backend.paging import PagingGuard
from experiments.phase14b.cpu_smoke import START_BYTES, STOP_BYTES
from experiments.phase14c.validate import LocalServer


def sample(reads=0, writes=0, ram=START_BYTES, commit=START_BYTES):
    return dict(page_reads_per_sec=reads, page_writes_per_sec=writes,
                available_physical_bytes=ram, commit_limit_bytes=10**10,
                committed_bytes=10**10-commit)


class PagingTests(TestCase):
    def test_cancellation_during_pause_blocks_request(self):
        cancel = Mock(side_effect=[None, InterruptedError("cancelled")])
        server = LocalServer(None, None, None, None, {'memory_samples': []},
                             mmap=True, check_cancel=cancel)
        server.guard = PagingGuard()
        server.process = Mock(pid=123)
        server.process.poll.return_value = None
        server.paging = Mock()
        server.paging.sample.return_value = sample(300)
        with patch('experiments.phase14c.validate.psutil.Process'), patch(
                'experiments.phase14c.validate.sleep'), patch(
                'experiments.phase14c.validate.Thread') as thread:
            with self.assertRaises(InterruptedError):
                server.generate('', '', 1, 'test')
            thread.assert_not_called()

    def test_burst_measured_by_time(self):
        guard = PagingGuard()
        for i in range(50):
            self.assertTrue(guard.observe(sample(50), i / 100))
        self.assertFalse(guard.observe(sample(49, 19), 1))

    def test_sustained_reads_need_continuous_quiet(self):
        g = PagingGuard()
        for t, reads in [(0, 500), (8, 700), (9, 0), (10, 50), (11, 0), (12, 0)]:
            self.assertTrue(g.observe(sample(reads), t))
        self.assertFalse(g.observe(sample(), 13))

    def test_deadline_is_absolute_even_during_partial_recovery(self):
        g = PagingGuard()
        g.observe(sample(200), 0)
        g.observe(sample(400), 8)
        g.observe(sample(), 19)
        with self.assertRaisesRegex(MemoryError, 'hard-page I/O'):
            g.observe(sample(), 20)

    def test_no_extension_for_write_pressure_or_low_reserve(self):
        for row in [sample(0, 20), sample(50, ram=START_BYTES-1), sample(50, commit=START_BYTES-1)]:
            g = PagingGuard()
            g.observe(row, 0)
            with self.assertRaises(MemoryError):
                g.observe(row, 8)

    def test_emergency_during_wait_never_dispatches(self):
        for row in [sample(ram=STOP_BYTES), sample(commit=STOP_BYTES)]:
            server = LocalServer(None, None, None, None, {'memory_samples': []}, mmap=True)
            server.guard = PagingGuard()
            server.process = Mock(pid=123)
            server.process.poll.return_value = None
            server.paging = Mock()
            server.paging.sample.side_effect = [sample(300), row]
            with patch('experiments.phase14c.validate.psutil.Process'), patch(
                    'experiments.phase14c.validate.sleep'), patch(
                    'experiments.phase14c.validate.Thread') as thread:
                with self.assertRaisesRegex(MemoryError, '1 GiB'):
                    server.generate('', '', 1, 'test')
                thread.assert_not_called()
