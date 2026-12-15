// A runner that keeps its build directories between runs builds incrementally, and SwiftPM's incremental build does
// not notice everything that changes its output: a header added to a C target's include directory, a new toolchain, a
// different C flag. A build on stale output fails, or links objects that trap at run time. So the kept build output is
// keyed on what decides it: Package.swift, Package.resolved, every file under Sources/, mise.toml and mise-tasks/
// (the toolchains each task pins and the flags it passes), the Swift toolchain on PATH, the C and linker flags in the
// environment, and the system headers the build compiles against. Any difference wipes it. The caches beside it that
// do not depend on the package stay.
//
//   node Tools/build-key.mjs [root]   wipe stale build output under root (default: the current directory)

import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

export const KEY_FILE = path.join(".build", "ci-build-key");

// Entries of a .build* directory that are not Swift build output: Hub downloads, installed Swift SDKs, the SDK's
// state, the Android compatibility results, and the key itself.
export const KEPT = new Set(["hub", "swift-sdks", "dal-state", "android-compat", "ci-build-key"]);

// Output set aside by an earlier wipe whose removal did not finish.
const STALE = "stale-";

// The system headers the build compiles against. An OS update that changes them (apt upgrading libc6-dev, a new
// Xcode SDK) leaves clang's module cache built from the old files, and the next build fails with "has been modified
// since the module file was built" instead of rebuilding.
export function systemHeaderDirs() {
  if (process.platform === "linux") return ["/usr/include"];
  if (process.platform === "darwin") {
    try {
      return [path.join(execFileSync("xcrun", ["--show-sdk-path"], { encoding: "utf8" }).trim(), "usr", "include")];
    } catch {
      return [];
    }
  }
  return [];
}

// Every file under dirs by path, size and modification time, and every link by its target: what clang checks a
// module file against.
export function treeStamp(dirs) {
  const hash = createHash("sha256");
  const walk = (dir) => {
    let entries;
    try {
      entries = fs.readdirSync(dir, { withFileTypes: true });
    } catch {
      hash.update(`missing ${dir}\n`);
      return;
    }
    entries.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
    for (const entry of entries) {
      const file = path.join(dir, entry.name);
      if (entry.isDirectory()) walk(file);
      else if (entry.isSymbolicLink()) hash.update(`${file} -> ${fs.readlinkSync(file)}\n`);
      else {
        const stat = fs.statSync(file);
        hash.update(`${file} ${stat.size} ${stat.mtimeMs}\n`);
      }
    }
  };
  for (const dir of dirs) walk(dir);
  return hash.digest("hex");
}

// The Swift toolchain on PATH, as `swift --version` names it. The tasks that pin their own toolchain name it in
// mise-tasks/, which the key covers.
export function swiftVersion() {
  try {
    return execFileSync("swift", ["--version"], { encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] }).trim();
  } catch {
    return "no swift on PATH";
  }
}

// The environment variables that change what the compilers and the package build: the C, C++, Swift and linker
// flags, and the switches Package.swift and the build tasks read.
export const FLAG_VARIABLES = [
  "CFLAGS", "CPPFLAGS", "CXXFLAGS", "LDFLAGS", "SWIFTFLAGS",
  "DAL_WASM_BUILD", "DAL_WASM_SIMD", "DAL_MLX_BUILD", "DAL_WINDOWS_ARM64", "SWIFT_ANDROID_STATIC_BUILD",
];

export function flagsOf(env = process.env) {
  return FLAG_VARIABLES.map((name) => `${name}=${env[name] ?? ""}`).join("\n");
}

// What the key reads from the host. Tests pass their own.
export function hostInputs() {
  return { headerDirs: systemHeaderDirs(), toolchain: swiftVersion(), flags: flagsOf() };
}

// The git index's mode, blob and path of every package input, so that part follows the checkout and not file times,
// then the toolchain, the flags and the system headers' stamp.
export function buildKey(root, inputs = hostInputs()) {
  const listed = execFileSync(
    "git",
    ["ls-files", "-s", "--", "Package.swift", "Package.resolved", "kernels.lock.json", "Sources", "mise.toml", "mise-tasks"],
    { cwd: root, encoding: "utf8" },
  );
  return createHash("sha256")
    .update(listed)
    .update(`toolchain ${inputs.toolchain}\n`)
    .update(`flags ${inputs.flags}\n`)
    .update(`system headers ${treeStamp(inputs.headerDirs)}\n`)
    .digest("hex");
}

// The root's .build* directories.
export function buildDirs(root) {
  return fs
    .readdirSync(root, { withFileTypes: true })
    .filter((entry) => entry.isDirectory() && entry.name.startsWith(".build"))
    .map((entry) => path.join(root, entry.name));
}

// Removes a tree, and reports instead of throwing when another process keeps writing into it.
function removeTree(target) {
  try {
    fs.rmSync(target, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
    return true;
  } catch (error) {
    console.warn(`${target} is still in use (${error.code}), so it stays until a later run: ${error.message}`);
    return false;
  }
}

// Moves the output out of the build's way first: a rename is one step, and a process still writing into the old
// tree (Xcode's build service in DerivedData, say) follows it there instead of filling the path the next build uses.
// Where the rename is refused, the tree is removed where it is, and a failure there stops the run.
function setAside(dir, name, index) {
  const target = path.join(dir, name);
  const aside = path.join(dir, `${STALE}${process.pid}-${index}-${name}`);
  try {
    fs.renameSync(target, aside);
  } catch {
    fs.rmSync(target, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
    return;
  }
  removeTree(aside);
}

// Wipes the build output when the key differs from the one stored, or none is stored, and stores the new key.
// Returns what was removed, relative to root.
export function wipeStale(root, inputs = hostInputs()) {
  for (const dir of buildDirs(root)) {
    for (const name of fs.readdirSync(dir)) if (name.startsWith(STALE)) removeTree(path.join(dir, name));
  }
  const key = buildKey(root, inputs);
  const keyFile = path.join(root, KEY_FILE);
  let stored = null;
  try {
    stored = fs.readFileSync(keyFile, "utf8").trim();
  } catch {}
  if (stored === key) return [];
  const removed = [];
  let index = 0;
  for (const dir of buildDirs(root)) {
    for (const name of fs.readdirSync(dir)) {
      if (KEPT.has(name) || name.startsWith(STALE)) continue;
      setAside(dir, name, index++);
      removed.push(path.relative(root, path.join(dir, name)));
    }
  }
  fs.mkdirSync(path.dirname(keyFile), { recursive: true });
  fs.writeFileSync(keyFile, `${key}\n`);
  return removed;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const removed = wipeStale(path.resolve(process.argv[2] ?? "."));
  console.log(
    removed.length === 0
      ? "The kept build output matches the package, its sources, the toolchain, the flags and the system headers."
      : `The package, its sources, the toolchain, the flags or the system headers changed, so the build output starts over: removed ${removed.join(", ")}.`,
  );
}
