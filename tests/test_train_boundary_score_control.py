"""Epoch-boundary stop requests use rank zero's file and one shared decision."""

from pathlib import Path
import tempfile
import unittest
from unittest import mock

import torch

from tools.train_boundary_score import stop_requested


class BoundaryScoreStopControlTest(unittest.TestCase):
    def test_without_distributed_reads_the_real_request_file(self):
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(torch.distributed, "is_available", return_value=True), \
             mock.patch.object(torch.distributed, "is_initialized", return_value=False), \
             mock.patch.object(torch.distributed, "broadcast") as broadcast:
            request = Path(directory) / "STOP_AFTER_EPOCH"
            self.assertFalse(stop_requested(directory, "cpu"))
            request.touch()
            self.assertTrue(stop_requested(directory, "cpu"))
            request.unlink()
            self.assertFalse(stop_requested(directory, "cpu"))
            broadcast.assert_not_called()

    def test_rank_zero_broadcasts_file_presence(self):
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(torch.distributed, "is_available", return_value=True), \
             mock.patch.object(torch.distributed, "is_initialized", return_value=True), \
             mock.patch.object(torch.distributed, "get_rank", return_value=0), \
             mock.patch.object(torch.distributed, "broadcast") as broadcast:
            request = Path(directory) / "STOP_AFTER_EPOCH"
            for present in (False, True):
                if present:
                    request.touch()
                self.assertEqual(stop_requested(directory, "cpu"), present)
                value = broadcast.call_args.args[0]
                self.assertEqual(value.numel(), 1)
                self.assertEqual(bool(value.item()), present)
                self.assertEqual(value.device.type, "cpu")
                self.assertEqual(broadcast.call_args.kwargs, {"src": 0})
            self.assertEqual(broadcast.call_count, 2)

    def test_nonzero_rank_uses_broadcast_and_never_reads_its_file(self):
        with mock.patch.object(torch.distributed, "is_available", return_value=True), \
             mock.patch.object(torch.distributed, "is_initialized", return_value=True), \
             mock.patch.object(torch.distributed, "get_rank", return_value=3), \
             mock.patch.object(Path, "is_file", side_effect=AssertionError("Nonzero rank read the filesystem")):
            for received in (False, True):
                def receive(value, src):
                    self.assertEqual(src, 0)
                    value.fill_(int(received))
                with mock.patch.object(torch.distributed, "broadcast", side_effect=receive) as broadcast:
                    self.assertEqual(stop_requested("unused-rank-local-path", "cpu"), received)
                    broadcast.assert_called_once()


if __name__ == "__main__":
    unittest.main()
