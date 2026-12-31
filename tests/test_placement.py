"""Verify Linux worker thread masks during real inference in a restricted CPU set."""

import json
import os
import select
import subprocess
import sys
import time
import unittest
from pathlib import Path

from tests.test_native import EN_DE


def _mask(status):
    line = next(
        s for s in status.read_text().splitlines() if s.startswith("Cpus_allowed_list:")
    )
    cpus = set()
    for group in line.split()[1].split(","):
        start, _, stop = group.partition("-")
        cpus.update(range(int(start), int(stop or start) + 1))
    return cpus


@unittest.skipUnless(
    sys.platform == "linux" and EN_DE, "Requires Linux and PAIRGLOT_EN_DE"
)
class Placement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        groups = {}
        for cpu in sorted(os.sched_getaffinity(0)):
            path = Path(
                f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
            )
            groups.setdefault(path.read_text().strip(), set()).add(cpu)
        cls.groups = list(groups.values())
        cls.allowed = set.union(*cls.groups[:2])

    @staticmethod
    def command(allowed, *flags):
        script = (
            f"import os; os.sched_setaffinity(0, {allowed!r}); "
            "from pairglot.__main__ import main; raise SystemExit(main())"
        )
        return [sys.executable, "-B", "-c", script, "worker", *flags]

    def check_worker(self, option, count):
        if len(self.groups) < count:
            self.skipTest("Insufficient distinct allowed cores")
        expected = self.allowed
        env = os.environ.copy()
        if option == "--cores":
            expected = {min(group) for group in self.groups[:count]}
            # Try to pull native threads onto another logical CPU.
            other = max(self.allowed)
            env.update(
                OMP_PROC_BIND="true",
                OMP_PLACES="{" + str(other) + "}",
                KMP_AFFINITY="compact",
                GOMP_CPU_AFFINITY=str(other),
            )
        else:
            for name in (
                "OMP_PROC_BIND",
                "OMP_PLACES",
                "KMP_AFFINITY",
                "GOMP_CPU_AFFINITY",
            ):
                env.pop(name, None)

        def send(**request):
            process.stdin.write(json.dumps(request).encode() + b"\n")
            process.stdin.flush()

        command = self.command(self.allowed, option, str(count))
        with subprocess.Popen(
            command,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ) as process:
            try:
                send(op="load", path=EN_DE)
                self.assertTrue(
                    select.select([process.stdout], [], [], 20)[0], "Load did not flush"
                )
                self.assertEqual(
                    json.loads(process.stdout.readline())["result"], ["en", "de"]
                )
                send(
                    op="translate",
                    source="en",
                    target="de",
                    text="The car is red.\n" * 150,
                )
                deadline = time.monotonic() + 30
                threads = set()
                while True:
                    for task in Path(f"/proc/{process.pid}/task").iterdir():
                        mask = _mask(task / "status")
                        self.assertTrue(
                            mask and mask <= expected, (task.name, mask, expected)
                        )
                        if int(task.name) == process.pid:
                            self.assertEqual(mask, expected)
                        threads.add(task.name)
                    if select.select([process.stdout], [], [], 0.005)[0]:
                        break
                    self.assertLess(time.monotonic(), deadline, "Translation timed out")
                self.assertGreaterEqual(len(threads), 2)
                result = json.loads(process.stdout.readline())["result"]
                self.assertEqual(len(result["text"].splitlines()), 150)
                self.assertEqual(result["step_scores"], [result["score"]])
                stdout, stderr = process.communicate(timeout=10)
                self.assertEqual((process.returncode, stdout, stderr), (0, b"", b""))
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()

    def test_one_core(self):
        self.check_worker("--cores", 1)

    def test_two_cores(self):
        self.check_worker("--cores", 2)

    def test_threads_leave_placement_unchanged(self):
        self.check_worker("--threads", 1)

    def test_two_logical_siblings_cannot_supply_two_cores(self):
        siblings = next((group for group in self.groups if len(group) >= 2), None)
        if siblings is None:
            self.skipTest("No accessible sibling threads")
        result = subprocess.run(
            self.command(siblings, "--cores", "2"),
            input=b"",
            capture_output=True,
            check=False,
            timeout=10,
        )
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, b"")
        self.assertIn(b"distinct cores", result.stderr)
