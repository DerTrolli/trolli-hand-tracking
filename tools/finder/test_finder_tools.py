"""Tests for the finder's Python side (patch 0007): reference decode/squeeze, the shadow report, finder.sh's settings
edits and window steps (with a fake systemctl/journalctl). Run: python3 -m unittest umeframe/finder/test_finder_tools.py
"""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import reference as ref  # noqa: E402
import shadow_report as sr  # noqa: E402


class Decode(unittest.TestCase):
    def test_matches_finder_py_rules(self):
        g = 16
        out = np.full((6, g, g), -8.0, np.float32)
        out[0, 4, 5] = 3.0
        out[1, 4, 5] = -3.0
        out[2:6, 4, 5] = 0.0
        b = ref.decode(out, 0.3, 160, 160)
        self.assertEqual(len(b), 1)
        x0, y0, x1, y1, s, pr = b[0]
        self.assertAlmostEqual((x0 + x1) / 2, (5 + 0.5) * 10, places=4)
        self.assertAlmostEqual(x1 - x0, 10.0, places=4)
        self.assertLess(pr, 0.1)
        out[0, 4, 6] = 3.0  # equal neighbour: both are peaks, as with torch max_pool == p
        self.assertEqual(len(ref.decode(out, 0.3, 160, 160)), 2)
        self.assertEqual(ref.decode(np.full((6, g, g), -8.0, np.float32), 0.3, 160, 160), [])

    def test_torch_decode_when_available(self):
        try:
            import torch  # noqa: F401
            sys.path.insert(0, os.path.join(HERE, "..", "..", "train"))
            import finder
        except Exception:
            self.skipTest("torch or train/finder.py not here")
        rng = np.random.default_rng(1)
        out = rng.normal(-3, 2, (6, 24, 24)).astype(np.float32)
        import torch
        want = finder.decode(torch.from_numpy(out[None]), 0.3)[0]
        got = ref.decode(out, 0.3, 1.0, 1.0)
        self.assertEqual(len(want), len(got))
        for a, b in zip(want, got):
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)


class Report(unittest.TestCase):
    def rows(self):
        t = 1000.0
        box = lambda p: [10, 10, 50, 50, 0.9, p]  # noqa: E731
        return [
            dict(t=t, mode="shadow", step="right", cam="slam_left", ms=30, ours=[box(0.9)], palms=[], hands=[dict(c=[30, 30], right=0.8, ours=0)]),
            dict(t=t + 1, mode="shadow", step="right", cam="slam_right", ms=40, ours=[box(0.2)], palms=[], hands=[dict(c=[30, 30], right=0.3, ours=0)]),
            dict(t=t + 2, mode="shadow", step="none", cam="slam_left", ms=30, ours=[], palms=[], hands=[]),
            dict(t=t + 3, mode="shadow", step="wave", cam="slam_left", ms=30, ours=[box(0.6)], palms=[], hands=[]),
        ]

    def test_steps_and_verdicts(self):
        text = sr.report(sr.summarise(self.rows()))
        self.assertIn("step right (shadow, 1 s): 2 searches (slam_left 1, slam_right 1)", text)
        self.assertIn("ours:      1 right, 1 left boxes, in 100% of searches   right side 50%", text)
        self.assertIn("same side 2 of 2", text)
        self.assertIn("false alarms 0", text)
        self.assertNotIn("wave (shadow, 0 s): 1 searches (slam_left 1), ours 30.0 ms median / 30 max\n  ours:      1 right, 0 left boxes, in 100% of searches   right", text)

    def test_gate_and_tries(self):
        # Dec 18 evening log format: box flags (7th value) and the finds the search tried.
        rows = [dict(t=1.0, mode="assist", step="left", cam="slam_left", ms=12, palms=[], hands=[],
                     ours=[[10, 10, 50, 50, 0.9, 0.1, 1], [60, 60, 90, 90, 0.5, 0.1, 0], [0, 0, 9, 9, 0.5, 0.9, 3]],
                     tries=[[30, 30, 60, 0, 0.12, 0], [30, 30, 60, 0, -1, -1], [30, 30, 60, 1, 0.31, 0], [30, 30, 60, 1, 0.8, 1]])]
        text = sr.report(sr.summarise(rows))
        self.assertIn("pass the assist gate (seen twice, not still): 1 of 3", text)
        self.assertIn("palm finds tried: 0 became hands, 1 refused by the landmark check, refused presence median 0.12, 1 skipped", text)
        self.assertIn("ours finds tried: 1 became hands, 1 refused by the landmark check, refused presence median 0.31, 0 skipped", text)
        # Older lines (6 values, no tries) still report, without these lines.
        self.assertNotIn("assist gate", sr.report(sr.summarise(self.rows())))

    def test_load_skips_bad_lines_and_since(self):
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
            for r in self.rows():
                f.write(json.dumps(r) + "\n")
            f.write("{broken\n")
        try:
            self.assertEqual(len(sr.load(f.name)), 4)
            self.assertEqual(len(sr.load(f.name, since=1002)), 2)
            self.assertEqual(sr.main([f.name]), 0)
        finally:
            os.unlink(f.name)


class Script(unittest.TestCase):
    """finder.sh with fake systemctl/journalctl/sha256sum-able files in a temporary HOME."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        h = self.tmp.name
        self.home = h
        os.makedirs(f"{h}/.config/frame-hand-tracking")
        os.makedirs(f"{h}/fakebin")
        self.conf = f"{h}/.config/frame-hand-tracking/handtracking.conf"
        with open(self.conf, "w") as f:
            f.write("enabled = 1\nbackend = umetrack\ntrolli_finder_threshold = 0.5\n# trolli_finder = assist (a comment stays)\n")
        self.journal = f"{h}/journal.txt"
        with open(self.journal, "w") as f:
            f.write("fht-trackerd: trolli finder: /x/finder.onnx loaded (384 px)\nfht-trackerd: 267 frames/s in (133 scene, 133 dark)\n"
                    "fht-trackerd: trolli finder (shadow, step right): 3 runs, 30.0 ms avg\n")
        with open(f"{h}/fakebin/systemctl", "w") as f:
            f.write('#!/bin/sh\n[ "$2" = show ] && echo "Thu 2026-12-17 20:00:00 CET"\nexit 0\n')
        with open(f"{h}/fakebin/journalctl", "w") as f:
            f.write(f"#!/bin/sh\ncat {self.journal}\n")
        for n in ("systemctl", "journalctl"):
            os.chmod(f"{h}/fakebin/{n}", 0o755)
        self.run_dir = f"{h}/run"
        os.makedirs(self.run_dir)

    def tearDown(self):
        self.tmp.cleanup()

    def sh(self, *args, ok=True):
        env = dict(os.environ, HOME=self.home, PATH=f"{self.home}/fakebin:" + os.environ["PATH"])
        script = os.path.join(HERE, "finder.sh")
        # the window file lives in /run/user/<uid>: point it at the temp folder
        text = open(script).read().replace('WINDOW="/run/user/$(id -u)/fht-trolli-finder"', f'WINDOW="{self.run_dir}/fht-trolli-finder"')
        test_script = os.path.join(self.home, "finder.sh")
        with open(test_script, "w") as f:
            f.write(text)
        with open(os.path.join(self.home, "shadow_report.py"), "w") as f:
            f.write(open(os.path.join(HERE, "shadow_report.py")).read())
        p = subprocess.run(["bash", test_script, *args], env=env, capture_output=True, text=True, timeout=60)
        if ok:
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        return p

    def test_allow_rewrites_only_our_keys(self):
        self.sh("allow", "shadow")
        text = open(self.conf).read()
        self.assertIn("enabled = 1\nbackend = umetrack\n", text)
        self.assertNotIn("trolli_finder_threshold", text)  # ours: dropped (the model's own threshold applies)
        self.assertIn("# trolli_finder = assist (a comment stays)", text)
        self.assertTrue(text.endswith("trolli_finder = shadow\n"))
        self.sh("allow", "off")
        self.assertTrue(open(self.conf).read().endswith("trolli_finder = off\n"))
        self.assertNotEqual(self.sh("allow", "maybe", ok=False).returncode, 0)

    def test_allow_always_writes_both_keys_and_plain_allow_drops_it(self):
        self.sh("allow", "replace", "--always")
        conf = open(self.conf).read()
        self.assertIn("trolli_finder = replace", conf)
        self.assertIn("trolli_finder_always = 1", conf)
        self.sh("allow", "replace")
        self.assertNotIn("trolli_finder_always", open(self.conf).read())
        self.sh("allow", "off", "--always")  # off never runs, so no always key
        self.assertNotIn("trolli_finder_always", open(self.conf).read())
        self.assertNotEqual(self.sh("allow", "replace", "--forever", ok=False).returncode, 0)

    def test_step_needs_allow_and_closes_window(self):
        p = self.sh("step", "right", "3", ok=False)
        self.assertIn("trolli_finder is not shadow/assist", p.stderr)
        self.sh("allow", "shadow")
        t0 = time.time()
        p = self.sh("step", "right", "3")
        self.assertGreaterEqual(time.time() - t0, 3)
        self.assertIn("3 runs", p.stdout)
        self.assertFalse(os.path.exists(f"{self.run_dir}/fht-trolli-finder"))
        for bad in (("step", "x;rm", "3"), ("step", "right", "61"), ("step", "right", "2"), ("step", "right", "5", "full")):
            self.assertNotEqual(self.sh(*bad, ok=False).returncode, 0, bad)

    def test_window_file_format(self):
        self.sh("allow", "shadow")
        env = dict(os.environ, HOME=self.home, PATH=f"{self.home}/fakebin:" + os.environ["PATH"])
        p = subprocess.Popen(["bash", os.path.join(self.home, "finder.sh"), "step", "left", "5"], env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        time.sleep(1.5)
        text = open(f"{self.run_dir}/fht-trolli-finder").read().split()
        self.assertEqual(text[0], "shadow")
        self.assertAlmostEqual(int(text[1]), time.time() + 3.5, delta=2)
        self.assertEqual(text[2], "left")
        p.terminate()
        p.wait(10)
        self.assertFalse(os.path.exists(f"{self.run_dir}/fht-trolli-finder"))  # stopped early: closed too

    def test_step_assist_capped_and_one_window_at_a_time(self):
        self.sh("allow", "shadow")
        p = self.sh("step", "both", "003", "assist")
        self.assertIn("runs as shadow", p.stdout)
        self.assertIn("step both: shadow for 3 s", p.stdout)
        with open(f"{self.run_dir}/fht-trolli-finder", "w") as f:
            f.write("shadow 99999999999 other\n")
        p = self.sh("step", "left", "3", ok=False)
        self.assertIn("already open", p.stderr)
        self.sh("close")
        self.assertFalse(os.path.exists(f"{self.run_dir}/fht-trolli-finder"))

    def test_step_replace_capped_by_allow_and_30_s(self):
        self.sh("allow", "assist")
        p = self.sh("step", "only", "3", "replace")
        self.assertIn("runs as assist", p.stdout)
        self.assertIn("step only: assist for 3 s", p.stdout)
        p = self.sh("step", "only", "31", "replace", ok=False)
        self.assertIn("at most 30 s", p.stderr)
        self.sh("allow", "replace")
        p = self.sh("step", "only", "3", "replace")
        self.assertIn("step only: replace for 3 s", p.stdout)

    def test_install_refuses_bad_artifacts_without_changes(self):
        d = os.path.join(self.home, "art")
        os.makedirs(d)
        before = open(self.conf).read()
        p = self.sh("install", d, ok=False)
        self.assertIn("missing", p.stderr)
        for n in ("fht-trackerd", "fht_finder_bench", "finder.onnx"):
            with open(os.path.join(d, n), "w") as f:
                f.write(n)
        with open(os.path.join(d, "SHA256SUMS"), "w") as f:
            f.write("0" * 64 + "  fht-trackerd\n")
        p = self.sh("install", d, "--allow", "shadow", ok=False)
        self.assertIn("checksums", p.stderr)
        self.assertEqual(open(self.conf).read(), before)
        self.assertNotEqual(self.sh("install", d, "--allow", "full", ok=False).returncode, 0)

    def test_rollback_restores_and_keeps_backup(self):
        b = os.path.join(self.home, ".local/share/frame-hand-tracking/bin")
        os.makedirs(b)
        with open(os.path.join(b, "fht-trackerd"), "w") as f:
            f.write("finder build")
        with open(os.path.join(b, "fht-trackerd.before-finder"), "w") as f:
            f.write("old build")
        self.sh("allow", "shadow")
        p = self.sh("rollback")
        self.assertIn("rolled back", p.stdout)
        self.assertEqual(open(os.path.join(b, "fht-trackerd")).read(), "old build")
        self.assertTrue(os.path.exists(os.path.join(b, "fht-trackerd.before-finder")))
        self.assertNotIn("trolli_finder", open(self.conf).read().replace("# trolli_finder = assist", ""))

    def test_no_frames_is_unhealthy(self):
        with open(self.journal, "w") as f:
            f.write("fht-trackerd: 0 frames/s in (0 scene, 0 dark)\n")
        p = self.sh("allow", "shadow", ok=False)
        self.assertIn("no camera frames", p.stdout)

    def test_step_refuses_when_running_tracker_has_no_finder(self):
        self.sh("allow", "shadow")
        with open(self.journal, "w") as f:
            f.write("fht-trackerd: 267 frames/s in (133 scene, 133 dark)\n")
        p = self.sh("step", "right", "3", ok=False)
        self.assertIn("didn't load the finder", p.stderr)

    def test_step_refuses_window_longer_than_tracker_allows(self):
        self.sh("allow", "shadow")
        with open(self.conf, "a") as f:
            f.write("trolli_finder_window_max_s = 10\n")
        # allow rewrote trolli_finder* keys before; this one was added after: the step must see it
        p = self.sh("step", "right", "20", ok=False)
        self.assertIn("shorter than 20 s", p.stderr)

    def test_rollback_without_backup_fails_cleanly(self):
        p = self.sh("rollback", ok=False)
        self.assertIn("nothing to roll back", p.stderr)


if __name__ == "__main__":
    unittest.main()
