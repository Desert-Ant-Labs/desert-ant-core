#!/usr/bin/env python3
"""Reclaim disk space from git-ignored build output, interactively.

Run `mise run cleanup`, or this file directly. `--help` lists the groupings,
keys, themes and safety notes.
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

try:
    import curses
except ImportError:  # stock Windows Python has no curses: the plain menu is used
    curses = None

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

__version__ = "1.2.0"


class Theme:
    WARNING = 1
    SELECTED = 2
    SIZE = 4
    PLATFORM = 5
    CONSEQUENCE = 6
    DIR_MARK_SELECTED = 7
    DIR_MARK_UNSELECTED = 8


def detect_macos_theme() -> Optional[str]:
    if sys.platform != "darwin":
        return None
    try:
        result = subprocess.run(
            ["defaults", "read", "-g", "AppleInterfaceStyle"],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0 and "Dark" in result.stdout:
            return "dark"
        return "light"
    except (OSError, subprocess.SubprocessError):
        return None


def detect_theme() -> str:
    forced = os.environ.get("DAL_CLEANUP_THEME", "").strip().lower()
    if forced in ("dark", "light", "none"):
        return forced

    colorfgbg = os.environ.get("COLORFGBG", "")
    if ";" in colorfgbg:
        try:
            # "fg;bg" or "fg;default;bg": the background is the last field.
            return "dark" if int(colorfgbg.split(";")[-1]) <= 7 else "light"
        except ValueError:
            pass

    macos_theme = detect_macos_theme()
    if macos_theme is not None:
        return macos_theme

    # Reads acceptably on a light terminal too, unlike the reverse.
    return "dark"


def setup_colors(theme: str) -> None:
    try:
        if not curses.has_colors():
            return
        curses.start_color()
        try:
            curses.use_default_colors()
        except curses.error:
            pass
    except curses.error:
        return

    if theme == "none":
        return

    red = curses.COLOR_RED
    green = curses.COLOR_GREEN
    if theme == "light":
        size_color = curses.COLOR_BLUE
        consequence_color = curses.COLOR_BLACK
        dir_mark_unsel = curses.COLOR_BLACK
    else:
        size_color = curses.COLOR_CYAN
        consequence_color = curses.COLOR_WHITE
        dir_mark_unsel = curses.COLOR_WHITE

    pairs = [
        (Theme.WARNING, red, -1),
        (Theme.SELECTED, green, -1),
        (Theme.SIZE, size_color, -1),
        (Theme.PLATFORM, curses.COLOR_MAGENTA, -1),
        (Theme.CONSEQUENCE, consequence_color, -1),
        (Theme.DIR_MARK_SELECTED, green, -1),
        (Theme.DIR_MARK_UNSELECTED, dir_mark_unsel, -1),
    ]
    for pair_id, fg, bg in pairs:
        try:
            curses.init_pair(pair_id, fg, bg)
        except curses.error:
            pass


def color_attr(theme: str, pair_id: int, bold: bool = False, dim: bool = False) -> int:
    if theme == "none":
        attr = 0
    else:
        try:
            attr = curses.color_pair(pair_id)
        except curses.error:
            attr = 0
    if bold:
        attr |= curses.A_BOLD
    # Dim text on a light background has poor contrast.
    if dim and theme != "light":
        attr |= curses.A_DIM
    return attr


@dataclass
class DirEntry:
    path: str          # absolute, no trailing separator
    rel_path: str
    size: int
    mtime: float
    selected: bool = False


@dataclass
class Grouping:
    key: str
    label: str
    consequence: str
    platforms: str
    paths: list[str]        # glob patterns relative to REPO_ROOT
    dirs: list[DirEntry] = field(default_factory=list)
    expanded: bool = False  # TUI only
    size: int = 0
    exists: bool = False

    @property
    def selection_state(self) -> Optional[bool]:
        if not self.dirs:
            return False
        all_sel = all(d.selected for d in self.dirs)
        any_sel = any(d.selected for d in self.dirs)
        if all_sel:
            return True
        if any_sel:
            return None
        return False

    def set_all(self, value: bool) -> None:
        for d in self.dirs:
            d.selected = value


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)


def dir_size(path: str, seen: Optional[set[tuple[int, int]]] = None) -> int:
    """On-disk bytes under ``path``, each hard-linked inode counted once.

    ``seen`` is shared down the recursion so a link in another subdirectory is
    not counted twice. Where the OS reports ``st_blocks`` (macOS, Linux) it is
    used instead of ``st_size``, so sparse files report their real footprint
    like `du`; Windows has no ``st_blocks`` and falls back to ``st_size``.
    """
    if seen is None:
        seen = set()
    total = 0
    try:
        for entry in os.scandir(path):
            try:
                if entry.is_dir(follow_symlinks=False):
                    total += dir_size(entry.path, seen)
                elif entry.is_file(follow_symlinks=False):
                    stat = entry.stat(follow_symlinks=False)
                    # DirEntry.stat() reports inode 0 on Windows: nothing to dedupe on.
                    if stat.st_ino:
                        key = (stat.st_dev, stat.st_ino)
                        if key in seen:
                            continue
                        seen.add(key)
                    blocks = getattr(stat, "st_blocks", None)
                    total += blocks * 512 if blocks is not None else stat.st_size
            except OSError:
                continue
    except OSError:
        pass
    return total


def human_size(num_bytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if num_bytes < 1024:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024
    return f"{num_bytes:.1f} PB"


def format_age(mtime: float) -> str:
    age = time.time() - mtime
    if age < 60:
        return "just now"
    if age < 3600:
        return f"{int(age / 60)} min ago"
    if age < 86400:
        return f"{int(age / 3600)} hours ago"
    if age < 604800:
        return f"{int(age / 86400)} days ago"
    if age < 2592000:
        return f"{int(age / 604800)} weeks ago"
    return f"{int(age / 2592000)} months ago"


def has_tracked_files(path: str) -> bool:
    """True if git tracks any file under ``path``.

    Fails closed: if git errors (outside a repo, bad pathspec), the answer is
    True so the path is never offered for deletion.
    """
    result = run(["git", "ls-files", "--", path])
    if result.returncode != 0:
        return True
    return bool(result.stdout.strip())


def is_ignored(path: str) -> bool:
    return run(["git", "check-ignore", "-q", "--", path]).returncode == 0


def is_safe_to_delete(path: str) -> bool:
    return is_ignored(path) and not has_tracked_files(path)


def is_dirty() -> bool:
    result = run(["git", "status", "--porcelain"])
    return bool(result.stdout.strip())


def probe_groupings(groupings: list[Grouping]) -> None:
    for g in groupings:
        found: list[DirEntry] = []
        seen: set[str] = set()
        for pat in g.paths:
            for match in glob.glob(os.path.join(REPO_ROOT, pat)):
                # Patterns ending in "/" keep it in the match (also on Windows, where
                # os.sep is "\\"), and os.path.islink("link/") follows the link and says False.
                abs_path = match.rstrip("/" + os.sep)
                if abs_path in seen or not os.path.exists(abs_path):
                    continue
                # A symlinked cache would have its target emptied, not the link removed.
                if os.path.islink(abs_path):
                    continue
                if not is_safe_to_delete(abs_path):
                    continue
                seen.add(abs_path)
                try:
                    mtime = os.path.getmtime(abs_path)
                except OSError:
                    mtime = time.time()
                found.append(
                    DirEntry(
                        path=abs_path,
                        rel_path=os.path.relpath(abs_path, REPO_ROOT),
                        size=dir_size(abs_path),
                        mtime=mtime,
                    )
                )
        g.dirs = found
        g.size = sum(d.size for d in found)
        g.exists = bool(found)


def selected_dirs(groupings: list[Grouping]) -> list[DirEntry]:
    return [d for g in groupings for d in g.dirs if d.selected]


def make_groupings() -> list[Grouping]:
    """Fresh groupings: selections and sizes are mutated while the tool runs."""
    return [
        Grouping(
            key="android_gradle",
            label="Android Gradle build caches",
            consequence="Next Android/Gradle build will recompile from scratch and take longer.",
            platforms="Android · Kotlin/JVM",
            paths=[
                "androidtest/build",
                "androidconsumer/build",
                "androidconsumer/app/build",
                "androidconsumer/handshake/build",
                "kotlin/build",
                "build",
                "packages/*/build",
            ],
        ),
        Grouping(
            key="android_native",
            label="Android native libs (jniLibs)",
            consequence="Next Android build must recompile native libraries, so native compilation takes longer.",
            platforms="Android",
            paths=[
                "packages/*/src/main/jniLibs",
                "kotlin/src/main/jniLibs",
                "androidtest/src/main/jniLibs",
            ],
        ),
        Grouping(
            key="macos_ios_host",
            label="macOS / iOS host build cache",
            consequence="Next macOS/iOS Swift build will recompile from scratch; Xcode indexing is reset.",
            platforms="macOS · iOS",
            paths=[".build-host/", "DerivedData/"],
        ),
        Grouping(
            key="android_swiftpm",
            label="Android SwiftPM build cache",
            consequence="Next Android SwiftPM-based build recompiles from scratch.",
            platforms="Android",
            paths=[".build-android/", ".build-androidtest/"],
        ),
        Grouping(
            key="webassembly",
            label="WebAssembly build cache",
            consequence="Next WebAssembly build recompiles from scratch; browser demos are unaffected unless rebuilt.",
            platforms="WebAssembly · Web",
            paths=[
                ".build-wasm-pkg/",
                ".build-wasm-ant-relaxed/",
                ".build-wasm-ant-simd128/",
                ".build-wasm-cores/",
                ".build-browser/",
            ],
        ),
        Grouping(
            key="swiftpm_default",
            label="SwiftPM default and variant build caches",
            consequence="Next SwiftPM build recompiles from scratch; the default .build is usually the largest cache.",
            platforms="All SwiftPM targets",
            # No trailing slash on .build: Tools/dal.sh can make it a symlink, which is then skipped.
            paths=[".build", ".build-universal/", ".build-antpar/", ".build-xet/"],
        ),
        Grouping(
            key="gradle",
            label="Gradle caches",
            consequence="Next Gradle build re-resolves and recompiles; slower.",
            platforms="Android · Kotlin/JVM",
            paths=[".gradle/", "kotlin/.gradle/", "androidtest/.gradle/"],
        ),
        Grouping(
            key="wasi",
            label="WASI build cache",
            consequence="Next WASI build recompiles from scratch; used by cross-platform tooling.",
            platforms="WASI · cross-platform tooling",
            paths=[".build-wasi/"],
        ),
        Grouping(
            key="kotlin_floor",
            label="Kotlin floor build cache",
            consequence="Next floor-compatibility Kotlin build recompiles; slower.",
            platforms="Kotlin/JVM (all targets)",
            paths=[".build-floor/"],
        ),
        Grouping(
            key="node_modules",
            label="Node.js dependencies",
            consequence="Next JavaScript/Web/Node build or test requires `npm install` first.",
            platforms="JavaScript · Web · Node",
            paths=["node_modules/"],
        ),
        Grouping(
            key="package_outputs",
            label="Built model package outputs",
            consequence="Next build of affected model packages must regenerate compiled outputs.",
            platforms="All model packages (JS / WASM / Swift)",
            paths=[
                "packages/*/dist/",
                "packages/*/native/",
                "packages/*/natives/",
            ],
        ),
        Grouping(
            key="model_cache",
            label="Model cache / test fixtures",
            consequence="Tests re-download model fixtures on next run, requiring network.",
            platforms="All (test tooling)",
            paths=["packages/*/test/.model-cache/"],
        ),
        Grouping(
            key="vendor",
            label="Vendor ML runtimes",
            consequence="Next build that needs them downloads the pinned AntKernels archives again, requiring network.",
            platforms="Linux · Android · WebAssembly · Windows",
            paths=["Vendor/"],
        ),
    ]


def execute(groupings: list[Grouping], dry_run: bool = False) -> list[str]:
    messages: list[str] = []
    for g in groupings:
        for d in g.dirs:
            path = d.path.rstrip("/" + os.sep)
            if not d.selected or not os.path.exists(path):
                continue
            # Re-checked here because the tree may have changed since the probe.
            if os.path.islink(path):
                messages.append(f"  SKIP (symlink): {d.rel_path}")
                continue
            if not is_safe_to_delete(path):
                messages.append(f"  SKIP (tracked files present): {d.rel_path}")
                continue
            if dry_run:
                messages.append(f"  {d.rel_path}   ({human_size(d.size)})")
                continue
            try:
                if os.path.isdir(path):
                    shutil.rmtree(path)
                else:
                    os.remove(path)
                messages.append(f"  {d.rel_path}   ({human_size(d.size)} freed)")
            except OSError as exc:
                messages.append(f"  FAILED {d.rel_path}: {exc}")
    return messages


def render_menu(groupings: list[Grouping], dirty: bool, dry_run: bool = False) -> str:
    lines: list[str] = []
    if dirty:
        lines.append("WARNING: working tree has uncommitted changes.")
        lines.append("Review before deleting.")
        lines.append("")
    lines.append("Repo Cleanup" + ("  [DRY RUN]" if dry_run else ""))
    lines.append("=" * 40)
    lines.append("Select groupings to clean (estimated savings shown):")
    lines.append("")
    chosen = selected_dirs(groupings)
    total_selected = sum(d.size for d in chosen)
    for i, g in enumerate(groupings, 1):
        if not g.exists:
            continue
        mark = "[x]" if g.selection_state is True else (
            "[-]" if g.selection_state is None else "[ ]"
        )
        lines.append(f"{mark} {i}. {g.label:<38s} {human_size(g.size):>9s}")
        lines.append(f"    > {g.consequence}")
        lines.append(f"    > Platforms: {g.platforms}")
        for d in g.dirs:
            dmark = "[x]" if d.selected else "[ ]"
            lines.append(
                f"      {dmark} {d.rel_path:<52s} {human_size(d.size):>9s}"
                f"   modified {format_age(d.mtime)}"
            )
    lines.append("")
    lines.append(
        f"Selected: {len(chosen)} item(s)  ·  Est. total: {human_size(total_selected)}"
    )
    lines.append("")
    lines.append("Commands: <number> to toggle,  'a' toggle all,  'n' toggle none,")
    lines.append("          'x' execute selected,  'q' quit")
    lines.append("")
    return "\n".join(lines)


def plain_menu(groupings: list[Grouping], dry_run: bool, dirty: bool) -> None:
    while True:
        print(render_menu(groupings, dirty, dry_run))
        try:
            choice = input("> ").strip().lower()
        except EOFError:
            print("\nAborted.")
            return
        if choice == "q":
            print("Aborted.")
            return
        elif choice == "a":
            for g in groupings:
                if g.exists:
                    g.set_all(True)
        elif choice == "n":
            for g in groupings:
                g.set_all(False)
        elif choice == "x":
            selected = selected_dirs(groupings)
            if not selected:
                input("Nothing selected. Press Enter to continue...")
                continue
            total = sum(d.size for d in selected)
            print(f"\nAbout to clean {len(selected)} item(s), est. {human_size(total)}.")
            confirm_choice = input("Proceed? [y/N]: ").strip().lower()
            if confirm_choice != "y":
                print("Cancelled.")
                input("Press Enter to continue...")
                continue
            for m in execute(groupings, dry_run=dry_run):
                print(m)
            probe_groupings(groupings)
            input("Done. Press Enter to continue...")
        else:
            try:
                idx = int(choice) - 1
            except ValueError:
                print("Unknown command.")
                input("Press Enter to continue...")
                continue
            if 0 <= idx < len(groupings):
                g = groupings[idx]
                if g.exists:
                    cur = g.selection_state
                    g.set_all(not cur if cur is not None else True)
            else:
                print("Unknown command.")
                input("Press Enter to continue...")


class DisplayItem:
    __slots__ = ("kind", "grouping", "dir_entry", "indent")

    def __init__(self, kind, grouping=None, dir_entry=None, indent=0):
        self.kind = kind
        self.grouping = grouping
        self.dir_entry = dir_entry
        self.indent = indent


def build_display(groupings: list[Grouping]) -> list[DisplayItem]:
    items: list[DisplayItem] = []
    for g in groupings:
        if not g.exists:
            continue
        items.append(DisplayItem("group", grouping=g, indent=0))
        if g.expanded:
            for d in g.dirs:
                items.append(DisplayItem("dir", grouping=g, dir_entry=d, indent=2))
    return items


def title_text(dry_run: bool) -> str:
    return "Repo Cleanup" + ("  [DRY RUN: nothing will be deleted]" if dry_run else "")


def draw_deleting(stdscr, count: int, total_size: int, theme: str = "none",
                  dry_run: bool = False) -> None:
    w = stdscr.getmaxyx()[1]
    stdscr.erase()
    stdscr.addnstr(0, 0, title_text(dry_run), w - 1,
                   color_attr(theme, Theme.SELECTED, bold=True))
    verb = "Checking" if dry_run else "Deleting"
    stdscr.addnstr(1, 0, f"{verb} {count} item(s) ({human_size(total_size)})...",
                   w - 1, color_attr(theme, Theme.WARNING, bold=True))
    stdscr.addnstr(2, 0, "Please wait. This may take a while for large directories.", w - 1,
                   color_attr(theme, Theme.CONSEQUENCE, dim=True))
    stdscr.refresh()


def item_height(item: DisplayItem) -> int:
    return 3 if item.kind == "group" else 1


def scroll_top(items: list[DisplayItem], top: int, idx: int, avail_rows: int) -> int:
    """First item to draw so that ``items[idx]`` is fully visible.

    Counts screen rows, not items, because headers are taller than dirs.
    """
    if not items:
        return 0
    top = max(0, min(top, len(items) - 1))
    if idx < top:
        return idx
    while top < idx and sum(item_height(i) for i in items[top:idx + 1]) > avail_rows:
        top += 1
    return top


HEADER_ROWS = 3   # title, subtitle, divider (+1 when the dirty warning shows)
FOOTER_ROWS = 3   # transient warning, status line, legend


def draw_curses(stdscr, items, top, idx, groupings, dry_run, dirty,
                warning_msg: str = "", theme: str = "none") -> None:
    stdscr.erase()
    h, w = stdscr.getmaxyx()

    # Deliberate: modern terminals are at least 100 columns, so rows and the
    # legend are laid out for 100 and not squeezed to fit 80.
    min_h, min_w = 24, 100
    if h < min_h or w < min_w:
        stdscr.addnstr(0, 0, "Terminal too small. Please resize (min 100x24).", w - 1)
        stdscr.refresh()
        return

    def put(y: int, x: int, text: str, attr: int = 0) -> None:
        try:
            stdscr.addnstr(y, x, text, max(0, w - 1 - x), attr)
        except curses.error:
            pass

    put(0, 0, title_text(dry_run), color_attr(theme, Theme.SELECTED, bold=True))

    y = 1
    if dirty:
        put(y, 0, "WARNING: working tree has uncommitted changes.",
            color_attr(theme, Theme.WARNING, bold=True))
        y += 1

    put(y, 0, "Select items to clean (estimated savings shown):")
    y += 1
    put(y, 0, "-" * min(w - 1, 66), color_attr(theme, Theme.CONSEQUENCE, dim=True))
    y += 1

    body_bottom = h - FOOTER_ROWS
    for i in range(top, len(items)):
        item = items[i]
        if y + item_height(item) > body_bottom:
            break
        attr = curses.A_REVERSE if i == idx else curses.A_NORMAL

        if item.kind == "group":
            g = item.grouping
            mark = (
                "[x]" if g.selection_state is True else
                "[-]" if g.selection_state is None else "[ ]"
            )
            expand = "[-]" if g.expanded else "[+]"
            put(y, 0, f"{mark} {expand} {g.label:<32s} {human_size(g.size):>9s}", attr)
            put(y + 1, 0, f"   > {g.consequence}",
                color_attr(theme, Theme.CONSEQUENCE, dim=True))
            put(y + 2, 0, f"   > Platforms: {g.platforms}",
                color_attr(theme, Theme.PLATFORM))
            y += 3
        else:
            d = item.dir_entry
            dmark = "[x]" if d.selected else "[ ]"
            prefix = " " * item.indent + dmark + " "
            mark_attr = (
                color_attr(theme, Theme.DIR_MARK_SELECTED, bold=True)
                if d.selected else
                color_attr(theme, Theme.DIR_MARK_UNSELECTED, dim=True)
            )
            put(y, 0, prefix, attr | mark_attr)
            put(y, len(prefix),
                f"{d.rel_path:<50s} {human_size(d.size):>9s}   modified {format_age(d.mtime)}",
                attr)
            y += 1

    # Totals cover every selected dir, including ones scrolled out of view.
    chosen = selected_dirs(groupings)
    total_selected = sum(d.size for d in chosen)

    if warning_msg:
        put(h - 3, 0, warning_msg, color_attr(theme, Theme.WARNING, dim=True))

    status = f"Selected: {len(chosen)} item(s) · Est. total: {human_size(total_selected)}"
    put(h - 2, 0, status, color_attr(theme, Theme.SELECTED, bold=True))

    legend = "↑↓ move  ·  [space]/enter toggle select  ·  e expand/collapse  ·  x execute  ·  q quit"
    put(h - 1, 0, legend, color_attr(theme, Theme.CONSEQUENCE, dim=True))

    stdscr.refresh()


def confirm(stdscr, message: str, theme: str = "none") -> bool:
    h, w = stdscr.getmaxyx()
    box_w = min(w - 4, len(message) + 14)
    box_h = 5
    start_y = max(0, h // 2 - box_h // 2)
    start_x = max(0, w // 2 - box_w // 2)

    win = curses.newwin(box_h, box_w, start_y, start_x)
    win.box()
    win.addnstr(
        1, 2, message[: box_w - 4], box_w - 4,
        color_attr(theme, Theme.SELECTED, bold=True),
    )
    win.addnstr(3, 2, "Proceed? [y/N]", box_w - 4, color_attr(theme, Theme.CONSEQUENCE, dim=True))
    win.refresh()

    while True:
        c = win.getch()
        if c in (ord("y"), ord("Y")):
            return True
        if c in (ord("n"), ord("N"), 27, ord("q")):
            return False


def show_results(stdscr, messages: list[str], theme: str = "none",
                 dry_run: bool = False) -> None:
    h, w = stdscr.getmaxyx()
    stdscr.erase()
    stdscr.addnstr(0, 0, "Results (dry run)" if dry_run else "Results", w - 1,
                   color_attr(theme, Theme.SELECTED, bold=True))
    y = 2
    for m in messages:
        if y >= h - 2:
            break
        try:
            stdscr.addnstr(y, 0, m[: w - 1], w - 1)
        except curses.error:
            pass
        y += 1
    stdscr.addnstr(h - 2, 0, "Press any key to return...", w - 1,
                   color_attr(theme, Theme.CONSEQUENCE, dim=True))
    stdscr.refresh()
    stdscr.getch()


_SPINNER_FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
_SPINNER_ROW = 3


def draw_loading(stdscr, theme: str = "none") -> None:
    w = stdscr.getmaxyx()[1]
    stdscr.erase()
    stdscr.addnstr(0, 0, "Repo Cleanup", w - 1,
                   color_attr(theme, Theme.SELECTED, bold=True))
    stdscr.addnstr(1, 0, "Probing filesystem and measuring sizes...", w - 1)
    stdscr.addnstr(2, 0, "This may take a few seconds on large repos.", w - 1,
                   color_attr(theme, Theme.CONSEQUENCE, dim=True))
    stdscr.refresh()


def probe_with_spinner(stdscr, groupings, theme: str = "none") -> None:
    """Probe on a background thread so the screen shows life, not a freeze."""
    stop = threading.Event()

    def spinner() -> None:
        i = 0
        while not stop.is_set():
            frame = _SPINNER_FRAMES[i % len(_SPINNER_FRAMES)]
            w = stdscr.getmaxyx()[1]
            try:
                stdscr.addnstr(_SPINNER_ROW, 0, frame, w - 1,
                               color_attr(theme, Theme.SELECTED))
            except curses.error:
                pass
            stdscr.refresh()
            i += 1
            stop.wait(0.1)

    thread = threading.Thread(target=probe_groupings, args=(groupings,), daemon=True)
    thread.start()

    spinner_thread = threading.Thread(target=spinner, daemon=True)
    spinner_thread.start()

    thread.join()
    stop.set()
    spinner_thread.join()

    try:
        w = stdscr.getmaxyx()[1]
        stdscr.addnstr(_SPINNER_ROW, 0, " " * w, w - 1)
    except curses.error:
        pass
    stdscr.refresh()


def curses_main(stdscr, dry_run: bool, dirty: bool, theme: str) -> int:
    curses.curs_set(0)
    stdscr.keypad(True)

    setup_colors(theme)

    draw_loading(stdscr, theme)

    groupings = make_groupings()
    probe_with_spinner(stdscr, groupings, theme)

    idx = 0
    top = 0
    warning_msg = ""

    while True:
        items = build_display(groupings)
        idx = max(0, min(idx, len(items) - 1))

        h, w = stdscr.getmaxyx()
        header_rows = HEADER_ROWS + (1 if dirty else 0)
        avail_rows = max(3, h - header_rows - FOOTER_ROWS)
        top = scroll_top(items, top, idx, avail_rows)

        draw_curses(stdscr, items, top, idx, groupings, dry_run, dirty, warning_msg, theme)
        warning_msg = ""
        c = stdscr.getch()

        if c in (ord("q"), ord("Q")):
            selected = selected_dirs(groupings)
            if selected:
                if confirm(
                    stdscr,
                    f"You have {len(selected)} item(s) selected. Quit anyway?",
                    theme,
                ):
                    return 0
                continue
            return 0
        elif not items:
            continue
        elif c in (curses.KEY_UP, ord("k"), ord("K")):
            idx = (idx - 1) % len(items)
        elif c in (curses.KEY_DOWN, ord("j"), ord("J")):
            idx = (idx + 1) % len(items)
        elif c in (ord(" "), curses.KEY_ENTER, 10, 13):
            item = items[idx]
            if item.kind == "group":
                g = item.grouping
                cur = g.selection_state
                g.set_all(not cur if cur is not None else True)
            elif item.kind == "dir":
                d = item.dir_entry
                d.selected = not d.selected
        elif c in (ord("e"), ord("E")):
            item = items[idx]
            if item.kind == "group":
                item.grouping.expanded = not item.grouping.expanded
        elif c in (ord("a"), ord("A")):
            for g in groupings:
                if g.exists:
                    g.set_all(True)
        elif c in (ord("n"), ord("N")):
            for g in groupings:
                g.set_all(False)
        elif c in (ord("x"), ord("X")):
            selected = selected_dirs(groupings)
            if not selected:
                warning_msg = "Nothing selected."
                continue
            total = sum(d.size for d in selected)
            if confirm(
                stdscr,
                f"{'Dry run for' if dry_run else 'Clean'} {len(selected)} item(s), est. {human_size(total)}?",
                theme,
            ):
                draw_deleting(stdscr, len(selected), total, theme, dry_run)
                messages = execute(groupings, dry_run=dry_run)
                probe_groupings(groupings)
                for g in groupings:
                    g.set_all(False)
                    g.expanded = False
                show_results(stdscr, messages, theme, dry_run)


HELP_EPILOG = """\
safety:
  A directory is only offered if git ignores it and tracks no file under it;
  if git errors, it is skipped. Symlinks are never followed or removed. The
  tracked tree, remote, branches and stash are never touched. A dirty working
  tree shows a warning. Sizes are on-disk usage with hard links counted once
  (like du; where the OS reports no block count, file size).

groupings (estimated savings are shown for each in the UI):
{groupings}

TUI keys:
  up/down, j/k   move
  space, enter   toggle: a header selects all its dirs, a dir toggles itself
  e              expand/collapse a grouping's directories
  a / n          select all / none
  x              execute selected (asks for confirmation)
  q              quit (asks first if anything is selected)
  Needs a terminal of at least 100x24. Without a TTY (piped, CI) or without
  curses (stock Windows Python) a numbered plain-text menu is used instead:
  <number> toggle, a, n, x, q.

theme:
  DAL_CLEANUP_THEME=dark|light|none forces a color scheme. Otherwise it is
  read from $COLORFGBG, then the macOS appearance, and defaults to dark.

tests:
  mise run test:cleanup

exit status: 0 on quit or completion, 1 on error.
"""


def help_epilog() -> str:
    rows = "\n".join(
        f"  {g.label:<32s} {g.platforms}\n    {g.consequence}" for g in make_groupings()
    )
    return HELP_EPILOG.format(groupings=rows)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="repo-cleanup",
        description=(
            "Reclaim disk space from git-ignored build output. "
            "Nothing is deleted until you confirm."
        ),
        epilog=help_epilog(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    parser.add_argument(
        "--dry-run",
        "-n",
        action="store_true",
        help="show what would be deleted without deleting anything",
    )
    args = parser.parse_args(argv)

    dirty = is_dirty()

    if curses is None or not sys.stdout.isatty():
        groupings = make_groupings()
        probe_groupings(groupings)
        plain_menu(groupings, args.dry_run, dirty)
        return 0

    return curses.wrapper(curses_main, args.dry_run, dirty, detect_theme())


if __name__ == "__main__":
    sys.exit(main())
