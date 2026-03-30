import os
import sys
import tempfile
import types
import unittest
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

if "tensorboardX" not in sys.modules:
    tensorboardx_stub = types.ModuleType("tensorboardX")

    class _SummaryWriter:
        def __init__(self, *args, **kwargs):
            pass

        def add_scalar(self, *args, **kwargs):
            pass

        def add_scalars(self, *args, **kwargs):
            pass

        def close(self):
            pass

    tensorboardx_stub.SummaryWriter = _SummaryWriter
    sys.modules["tensorboardX"] = tensorboardx_stub

from tool import train_geodvanet_modelnet40 as train_script


class PruneOldCheckpointsTests(unittest.TestCase):
    def test_list_existing_epoch_checkpoints_sorted_by_epoch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            keep = []
            for name in ["train_epoch_10.pth", "train_epoch_2.pth", "train_epoch_1.pth"]:
                path = os.path.join(tmpdir, name)
                with open(path, "w", encoding="utf-8") as f:
                    f.write("x")
                keep.append(path)
            with open(os.path.join(tmpdir, "model_best.pth"), "w", encoding="utf-8") as f:
                f.write("x")

            found = train_script._list_existing_epoch_checkpoints(tmpdir)
            expected = [
                os.path.join(tmpdir, "train_epoch_1.pth"),
                os.path.join(tmpdir, "train_epoch_2.pth"),
                os.path.join(tmpdir, "train_epoch_10.pth"),
            ]
            self.assertEqual(found, expected)

    def test_keep_all_when_keep_last_n_non_positive(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpts = []
            for idx in range(4):
                path = os.path.join(tmpdir, f"epoch_{idx}.pth")
                with open(path, "w", encoding="utf-8") as f:
                    f.write("x")
                ckpts.append(path)

            recent_ckpts = list(ckpts)
            train_script._prune_old_checkpoints(recent_ckpts, keep_last_n=0, logger=None)

            self.assertEqual(recent_ckpts, ckpts)
            self.assertTrue(all(os.path.exists(path) for path in ckpts))

    def test_prune_only_when_limit_is_positive(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpts = []
            for idx in range(4):
                path = os.path.join(tmpdir, f"epoch_{idx}.pth")
                with open(path, "w", encoding="utf-8") as f:
                    f.write("x")
                ckpts.append(path)

            recent_ckpts = list(ckpts)
            train_script._prune_old_checkpoints(recent_ckpts, keep_last_n=2, logger=None)

            self.assertEqual(recent_ckpts, ckpts[-2:])
            self.assertFalse(os.path.exists(ckpts[0]))
            self.assertFalse(os.path.exists(ckpts[1]))
            self.assertTrue(os.path.exists(ckpts[2]))
            self.assertTrue(os.path.exists(ckpts[3]))


if __name__ == "__main__":
    unittest.main()
