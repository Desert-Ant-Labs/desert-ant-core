import importlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import unittest.mock
from unittest.mock import patch

import repo_cleanup as rc


class TestHumanSize(unittest.TestCase):
    def test_units(self):
        self.assertEqual(rc.human_size(0), "0.0 B")
        self.assertEqual(rc.human_size(1023), "1023.0 B")
        self.assertEqual(rc.human_size(1536), "1.5 KB")
        self.assertEqual(rc.human_size(int(1024 * 1024 * 2.5)), "2.5 MB")
        self.assertEqual(rc.human_size(1024**3), "1.0 GB")
        self.assertEqual(rc.human_size(1024**4), "1.0 TB")


class TestFormatAge(unittest.TestCase):
    def test_buckets(self):
        now = time.time()
        self.assertEqual(rc.format_age(now), "just now")
        self.assertEqual(rc.format_age(now - 90), "1 min ago")
        self.assertEqual(rc.format_age(now - 3599), "59 min ago")
        self.assertEqual(rc.format_age(now - 3600), "1 hours ago")
        self.assertEqual(rc.format_age(now - 86400), "1 days ago")
        self.assertEqual(rc.format_age(now - 604800), "1 weeks ago")
        self.assertEqual(rc.format_age(now - 2592000), "1 months ago")


class TmpDirCase(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)

    def write(self, *parts, size=4000):
        path = os.path.join(self.tmpdir, *parts)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(b"z" * size)
        return path


class TestDirSize(TmpDirCase):
    def test_empty_dir(self):
        self.assertEqual(rc.dir_size(self.tmpdir), 0)

    def test_counts_nested_files(self):
        self.write("a.txt")
        self.write("sub", "b.txt")
        self.assertGreater(rc.dir_size(self.tmpdir), rc.dir_size(os.path.join(self.tmpdir, "sub")))

    def test_hard_link_across_directories_counted_once(self):
        one = self.write("one", "a.txt")
        single = rc.dir_size(self.tmpdir)
        os.makedirs(os.path.join(self.tmpdir, "two"))
        os.link(one, os.path.join(self.tmpdir, "two", "b.txt"))
        self.assertEqual(rc.dir_size(self.tmpdir), single)

    def test_distinct_files_in_different_directories_both_count(self):
        self.write("one", "a.txt")
        single = rc.dir_size(self.tmpdir)
        self.write("two", "b.txt")
        self.assertGreater(rc.dir_size(self.tmpdir), single)

    def test_falls_back_to_st_size_without_st_blocks(self):
        self.write("a.txt", size=1234)
        real = os.stat(os.path.join(self.tmpdir, "a.txt"))
        stat = unittest.mock.Mock(st_dev=real.st_dev, st_ino=real.st_ino, st_size=1234,
                                  spec=["st_dev", "st_ino", "st_size"])
        entry = unittest.mock.Mock()
        entry.path = os.path.join(self.tmpdir, "a.txt")
        entry.is_dir.return_value = False
        entry.is_file.return_value = True
        entry.stat.return_value = stat
        with patch.object(rc.os, "scandir", return_value=[entry]):
            self.assertEqual(rc.dir_size(self.tmpdir), 1234)


    def test_files_without_inode_numbers_all_count(self):
        # Windows DirEntry.stat() reports st_ino == 0 for every file.
        entries = []
        for name in ("a.txt", "b.txt"):
            entry = unittest.mock.Mock()
            entry.path = os.path.join(self.tmpdir, name)
            entry.is_dir.return_value = False
            entry.is_file.return_value = True
            entry.stat.return_value = unittest.mock.Mock(
                st_dev=0, st_ino=0, st_size=100, spec=["st_dev", "st_ino", "st_size"])
            entries.append(entry)
        with patch.object(rc.os, "scandir", return_value=entries):
            self.assertEqual(rc.dir_size(self.tmpdir), 200)


class TestNoCurses(unittest.TestCase):
    def test_module_imports_without_curses(self):
        with patch.dict(sys.modules, {"curses": None}):
            module = importlib.reload(rc)
            self.assertIsNone(module.curses)
        importlib.reload(rc)


def fake_run(ls_files="", ls_files_rc=0, ignored=True):
    """Stand-in for rc.run answering ls-files and check-ignore."""
    def _run(cmd):
        r = unittest.mock.MagicMock()
        if cmd[:2] == ["git", "check-ignore"]:
            r.returncode = 0 if ignored else 1
            r.stdout = ""
        else:
            r.returncode = ls_files_rc
            r.stdout = ls_files
        return r
    return _run


class TestIsSafeToDelete(unittest.TestCase):
    def test_ignored_and_untracked(self):
        with patch.object(rc, "run", fake_run()):
            self.assertTrue(rc.is_safe_to_delete("/some/untracked/dir"))

    def test_tracked_files_present(self):
        with patch.object(rc, "run", fake_run(ls_files="tracked/file.txt\n")):
            self.assertFalse(rc.is_safe_to_delete("/some/tracked/dir"))

    def test_not_ignored_is_unsafe(self):
        with patch.object(rc, "run", fake_run(ignored=False)):
            self.assertFalse(rc.is_safe_to_delete("/some/untracked/dir"))

    def test_git_error_fails_closed(self):
        with patch.object(rc, "run", fake_run(ls_files_rc=128)):
            self.assertTrue(rc.has_tracked_files("/outside/repo"))
            self.assertFalse(rc.is_safe_to_delete("/outside/repo"))


def grouping(paths, **kwargs):
    return rc.Grouping(key="t", label="T", consequence="", platforms="", paths=paths, **kwargs)


class TestProbeGroupings(TmpDirCase):
    def probe(self, g):
        with patch.object(rc, "REPO_ROOT", self.tmpdir), \
                patch.object(rc, "is_safe_to_delete", return_value=True):
            rc.probe_groupings([g])

    def test_discovers_directory(self):
        self.write("cache", "file.txt")
        g = grouping(["cache"])
        self.probe(g)
        self.assertTrue(g.exists)
        self.assertGreater(g.size, 0)
        self.assertEqual([d.rel_path for d in g.dirs], ["cache"])

    def test_empty_grouping(self):
        g = grouping(["nothing-here/*"])
        self.probe(g)
        self.assertFalse(g.exists)
        self.assertEqual((g.size, g.dirs), (0, []))

    def test_dedupes_overlapping_globs(self):
        self.write("cache", "file.txt")
        g = grouping(["cache", "cache/", "c*"])
        self.probe(g)
        self.assertEqual(len(g.dirs), 1)

    def test_trailing_slash_is_stripped(self):
        self.write("cache", "file.txt")
        g = grouping(["cache/"])
        self.probe(g)
        self.assertFalse(g.dirs[0].path.endswith(os.sep))

    def test_windows_style_separator_is_stripped(self):
        # glob keeps the "/" of a pattern; on Windows os.sep is "\\", so it must not be the only thing stripped.
        self.write("cache", "file.txt")
        g = grouping(["cache/"])
        match = os.path.join(self.tmpdir, "cache") + "/"
        with patch.object(rc.glob, "glob", return_value=[match]), \
                patch.object(rc.os, "sep", "\\"):
            self.probe(g)
        self.assertEqual(len(g.dirs), 1)
        self.assertFalse(g.dirs[0].path.endswith("/"))

    def test_symlinked_directory_is_not_offered(self):
        outside = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, outside, ignore_errors=True)
        with open(os.path.join(outside, "precious.txt"), "w") as fh:
            fh.write("keep")
        os.symlink(outside, os.path.join(self.tmpdir, "cache"))
        g = grouping(["cache/"])
        self.probe(g)
        self.assertEqual(g.dirs, [])


class TestExecute(TmpDirCase):
    def setUp(self):
        super().setUp()
        self.victim = os.path.join(self.tmpdir, "victim")
        os.makedirs(self.victim)
        self.entry = rc.DirEntry(path=self.victim, rel_path="victim", size=10,
                                 mtime=0, selected=True)
        self.g = grouping([], dirs=[self.entry])

    def test_dry_run_deletes_nothing(self):
        with patch.object(rc, "is_safe_to_delete", return_value=True):
            msgs = rc.execute([self.g], dry_run=True)
        self.assertTrue(os.path.isdir(self.victim))
        self.assertEqual(len(msgs), 1)

    def test_deletes_selected(self):
        with patch.object(rc, "is_safe_to_delete", return_value=True):
            rc.execute([self.g])
        self.assertFalse(os.path.exists(self.victim))

    def test_skips_unselected(self):
        self.entry.selected = False
        with patch.object(rc, "is_safe_to_delete", return_value=True):
            rc.execute([self.g])
        self.assertTrue(os.path.isdir(self.victim))

    def test_skips_unsafe_at_delete_time(self):
        with patch.object(rc, "is_safe_to_delete", return_value=False):
            msgs = rc.execute([self.g])
        self.assertTrue(os.path.isdir(self.victim))
        self.assertIn("SKIP", msgs[0])

    def test_never_empties_a_symlink_target(self):
        outside = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, outside, ignore_errors=True)
        precious = os.path.join(outside, "precious.txt")
        with open(precious, "w") as fh:
            fh.write("keep")
        link = os.path.join(self.tmpdir, "link")
        os.symlink(outside, link)
        self.entry.path = link + os.sep
        with patch.object(rc, "is_safe_to_delete", return_value=True):
            msgs = rc.execute([self.g])
        self.assertTrue(os.path.exists(precious))
        self.assertIn("symlink", msgs[0])


@unittest.skipIf(shutil.which("git") is None, "git is not installed")
class TestAgainstRealGit(TmpDirCase):
    def git(self, *args):
        subprocess.run(["git", "-c", "user.email=t@example.com", "-c", "user.name=t", *args],
                       cwd=self.tmpdir, check=True, capture_output=True)

    def test_ignored_cache_is_deleted_and_symlink_target_survives(self):
        self.git("init", "-q", ".")
        with open(os.path.join(self.tmpdir, ".gitignore"), "w") as fh:
            fh.write(".build-host/\nVendor/\n")
        self.git("add", ".gitignore")
        self.git("commit", "-qm", "init")
        self.write(".build-host", "obj.o")
        outside = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, outside, ignore_errors=True)
        with open(os.path.join(outside, "precious.txt"), "w") as fh:
            fh.write("keep")
        os.symlink(outside, os.path.join(self.tmpdir, "Vendor"))

        g = grouping([".build-host/", "Vendor/"])
        with patch.object(rc, "REPO_ROOT", self.tmpdir):
            rc.probe_groupings([g])
            self.assertEqual([d.rel_path for d in g.dirs], [".build-host"])
            g.set_all(True)
            rc.execute([g])
        self.assertFalse(os.path.exists(os.path.join(self.tmpdir, ".build-host")))
        self.assertTrue(os.path.exists(os.path.join(outside, "precious.txt")))


class TestMakeGroupings(unittest.TestCase):
    def test_each_call_is_independent(self):
        first = rc.make_groupings()
        first[0].set_all(True)
        first[0].dirs.append(rc.DirEntry("a", "a", 1, 0, selected=True))
        first[0].expanded = True
        second = rc.make_groupings()
        self.assertEqual(second[0].dirs, [])
        self.assertFalse(second[0].expanded)

    def all_paths(self):
        return [p for g in rc.make_groupings() for p in g.paths]

    def test_every_ignored_build_dir_in_gitignore_is_covered(self):
        gitignore = os.path.join(rc.REPO_ROOT, ".gitignore")
        if not os.path.exists(gitignore):
            self.skipTest("no .gitignore")
        covered = {p.rstrip("/") for p in self.all_paths()}
        with open(gitignore, encoding="utf-8") as fh:
            ignored = [ln.strip().rstrip("/") for ln in fh if ln.startswith(".build")]
        self.assertEqual([n for n in ignored if n not in covered], [])

    def test_gradle_and_default_swiftpm_cache_are_listed(self):
        paths = self.all_paths()
        self.assertIn(".build", paths)
        self.assertIn(".gradle/", paths)

    def test_default_build_has_no_trailing_slash(self):
        # With a slash, a symlinked .build would be handled as a directory.
        self.assertNotIn(".build/", self.all_paths())

    def test_no_path_is_listed_twice(self):
        paths = self.all_paths()
        self.assertEqual(len(paths), len(set(paths)))

    def test_vendor_grouping_describes_redownload_on_every_platform(self):
        vendor = next(g for g in rc.make_groupings() if g.key == "vendor")
        self.assertIn("downloads", vendor.consequence)
        for platform in ("Linux", "Android", "WebAssembly", "Windows"):
            self.assertIn(platform, vendor.platforms)

    def test_help_epilog_lists_every_grouping(self):
        epilog = rc.help_epilog()
        for g in rc.make_groupings():
            self.assertIn(g.label, epilog)


class TestScrollTop(unittest.TestCase):
    def items(self, n_groups, dirs_each=0):
        out = []
        for _ in range(n_groups):
            g = grouping([])
            out.append(rc.DisplayItem("group", grouping=g))
            for _ in range(dirs_each):
                out.append(rc.DisplayItem("dir", grouping=g))
        return out

    def test_no_scroll_when_it_fits(self):
        self.assertEqual(rc.scroll_top(self.items(3), 0, 2, 9), 0)

    def test_scrolls_by_rows_not_items(self):
        # 10 headers at 3 rows each; 9 rows fit 3 headers, so idx 5 needs top 3.
        self.assertEqual(rc.scroll_top(self.items(10), 0, 5, 9), 3)

    def test_scrolls_up(self):
        self.assertEqual(rc.scroll_top(self.items(10), 6, 2, 9), 2)

    def test_empty(self):
        self.assertEqual(rc.scroll_top([], 5, 0, 9), 0)


class TestSelectedDirs(unittest.TestCase):
    def test_counts_each_dir_once(self):
        d1 = rc.DirEntry("a", "a", 5, 0, selected=True)
        d2 = rc.DirEntry("b", "b", 7, 0, selected=True)
        g = grouping([], dirs=[d1, d2])
        self.assertEqual(sum(d.size for d in rc.selected_dirs([g])), 12)


class TestDetectTheme(unittest.TestCase):
    def test_colorfgbg_three_fields(self):
        with patch.dict(os.environ, {"COLORFGBG": "15;default;0", "DAL_CLEANUP_THEME": ""}):
            self.assertEqual(rc.detect_theme(), "dark")
        with patch.dict(os.environ, {"COLORFGBG": "0;default;15", "DAL_CLEANUP_THEME": ""}):
            self.assertEqual(rc.detect_theme(), "light")


if __name__ == "__main__":
    unittest.main()
