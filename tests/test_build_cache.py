import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WRAPPER = ROOT / "scripts" / "sccache-wrapper.sh"
SCCACHE = Path("/usr/bin/sccache")
CC = Path("/usr/bin/cc")


class TestSccacheWrapperCache(unittest.TestCase):
    def test_worktree_paths_share_sccache_entries(self) -> None:
        if not (SCCACHE.is_file() and os.access(SCCACHE, os.X_OK) and
                CC.is_file() and os.access(CC, os.X_OK)):
            self.skipTest("sccache or host C compiler not installed")
        with tempfile.TemporaryDirectory(prefix="aurora-sccache-") as td:
            base = Path(td)
            cache = base / "cache"
            cache.mkdir()
            port = 4400 + (os.getpid() % 300)
            env = dict(os.environ)
            env.update({
                "SCCACHE_DIR": str(cache),
                "SCCACHE_CACHE_SIZE": "1G",
                "SCCACHE_SERVER_PORT": str(port),
            })
            try:
                for name in ("wt-a", "wt-b"):
                    root = base / name
                    (root / "scripts").mkdir(parents=True)
                    (root / "src").mkdir()
                    (root / "build").mkdir()
                    shutil.copy2(WRAPPER, root / "scripts" / "sccache-wrapper.sh")
                    (root / "src" / "foo.c").write_text(
                        "int f(int x) { return x + 1; }\n")
                    wrapper = root / "scripts" / "sccache-wrapper.sh"
                    source = root / "src" / "foo.c"
                    subprocess.run(
                        [str(wrapper), str(CC), "-O2", "-MD", "-MF",
                         "foo.d", "-c", str(source), "-o", "foo.o"],
                        cwd=root / "build", env=env, check=True,
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                    # The normalized command line keeps the macro path valid
                    # through the .aurora-root symlink in the build directory.
                    self.assertTrue((root / "build" / "foo.o").is_file())
                    self.assertTrue((root / ".aurora-root").is_symlink())
                raw = subprocess.check_output(
                    [str(SCCACHE), "--show-stats", "--stats-format=json"],
                    env=env, text=True)
                stats = json.loads(raw)
                self.assertGreaterEqual(
                    stats["stats"]["cache_hits"]["counts"].get("C/C++", 0), 1)
            finally:
                subprocess.run(
                    [str(SCCACHE), "--stop-server"], env=env,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


if __name__ == "__main__":
    unittest.main()
