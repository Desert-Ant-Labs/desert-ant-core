import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import { buildKey, FLAG_VARIABLES, flagsOf, hostInputs, KEY_FILE, treeStamp, wipeStale } from "./build-key.mjs";

// Fixed host inputs, so a test reads no toolchain, environment or system headers of the machine it runs on.
const host = (over = {}) => ({ headerDirs: [], toolchain: "Swift version 6.2.1", flags: flagsOf({}), ...over });

// A repository with a package, one C target's header and kept build directories.
function repo() {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "build-key-"));
  const git = (...args) => execFileSync("git", args, { cwd: root, stdio: "pipe" });
  const write = (file, text) => {
    fs.mkdirSync(path.dirname(path.join(root, file)), { recursive: true });
    fs.writeFileSync(path.join(root, file), text);
  };
  write("Package.swift", "// swift-tools-version:6.0\n");
  write("Package.resolved", "{}\n");
  write("Sources/CKernels/include/kernels.h", "int one(void);\n");
  write("Sources/Kernels/Kernels.swift", "let a = 1\n");
  write("mise-tasks/build/wasm", "#MISE tools={swift=\"6.2.1\"}\n");
  git("init", "-q");
  git("add", "-A");
  const kept = () => {
    write(".build/debug/Kernels.o", "object");
    write(".build/hub/model.bin", "weights");
    write(".build-android/swift-sdks/sdk.json", "sdk");
    write(".build-android/arm64/out.o", "object");
    write(".build-host/release/tool", "binary");
  };
  return { root, git, write, kept, exists: (file) => fs.existsSync(path.join(root, file)) };
}

test("a first run wipes the build output, keeps the caches, and stores the key", () => {
  const r = repo();
  r.kept();
  const removed = wipeStale(r.root, host());
  assert.deepEqual(removed.sort(), [".build-android/arm64", ".build-host/release", ".build/debug"].map(path.normalize).sort());
  assert.ok(r.exists(".build/hub/model.bin"));
  assert.ok(r.exists(".build-android/swift-sdks/sdk.json"));
  assert.equal(fs.readFileSync(path.join(r.root, KEY_FILE), "utf8").trim(), buildKey(r.root, host()));
});

test("an unchanged package keeps the build output", () => {
  const r = repo();
  wipeStale(r.root, host());
  r.kept();
  assert.deepEqual(wipeStale(r.root, host()), []);
  assert.ok(r.exists(".build/debug/Kernels.o"));
});

test("a new header in a C target's include directory wipes the build output", () => {
  const r = repo();
  wipeStale(r.root, host());
  r.kept();
  r.write("Sources/CKernels/include/kernels_audio.h", "typedef struct shape { int n; } shape;\n");
  r.git("add", "-A");
  assert.ok(wipeStale(r.root, host()).includes(path.normalize(".build/debug")));
  assert.ok(!r.exists(".build/debug/Kernels.o"));
  assert.ok(r.exists(".build/hub/model.bin"));
});

test("a changed header, Package.swift or Package.resolved wipes it too", () => {
  for (const file of ["Sources/CKernels/include/kernels.h", "Package.swift", "Package.resolved"]) {
    const r = repo();
    wipeStale(r.root, host());
    r.kept();
    r.write(file, "changed\n");
    r.git("add", "-A");
    assert.ok(wipeStale(r.root, host()).length > 0, file);
    assert.ok(!r.exists(".build/debug/Kernels.o"), file);
  }
});

test("a changed or added source file, or a task's pinned toolchain, wipes the build output", () => {
  for (const file of ["Sources/Kernels/Kernels.swift", "Sources/CKernels/kernels.c", "mise-tasks/build/wasm", "mise.toml"]) {
    const r = repo();
    wipeStale(r.root, host());
    r.kept();
    r.write(file, "changed\n");
    r.git("add", "-A");
    assert.ok(wipeStale(r.root, host()).includes(path.normalize(".build/debug")), file);
    assert.ok(!r.exists(".build/debug/Kernels.o"), file);
    assert.ok(r.exists(".build/hub/model.bin"), file);
  }
});

test("a file outside the build's inputs keeps the build output", () => {
  const r = repo();
  wipeStale(r.root, host());
  r.kept();
  r.write("README.md", "docs\n");
  r.write("Tests/KernelsTests/KernelsTests.swift", "let t = 1\n");
  r.git("add", "-A");
  assert.deepEqual(wipeStale(r.root, host()), []);
  assert.ok(r.exists(".build/debug/Kernels.o"));
});

test("another Swift toolchain on PATH wipes the build output", () => {
  const r = repo();
  wipeStale(r.root, host());
  r.kept();
  assert.deepEqual(wipeStale(r.root, host()), []);
  assert.ok(wipeStale(r.root, host({ toolchain: "Swift version 6.4.1" })).includes(path.normalize(".build/debug")));
  assert.ok(!r.exists(".build/debug/Kernels.o"));
  assert.ok(r.exists(".build/hub/model.bin"));
});

test("each flag variable, set or changed, wipes the build output; other variables keep it", () => {
  for (const name of FLAG_VARIABLES) {
    const r = repo();
    wipeStale(r.root, host());
    r.kept();
    assert.ok(wipeStale(r.root, host({ flags: flagsOf({ [name]: "-march=znver4" }) })).length > 0, `${name} set`);
    r.kept();
    assert.ok(wipeStale(r.root, host({ flags: flagsOf({ [name]: "-march=znver5" }) })).length > 0, `${name} changed`);
  }
  const r = repo();
  wipeStale(r.root, host());
  r.kept();
  assert.deepEqual(wipeStale(r.root, host({ flags: flagsOf({ HOME: "/elsewhere", HF_TOKEN: "x" }) })), []);
});

test("the host's inputs name its toolchain and flags", () => {
  const inputs = hostInputs();
  assert.equal(typeof inputs.toolchain, "string");
  assert.ok(inputs.toolchain.length > 0);
  for (const name of FLAG_VARIABLES) assert.ok(inputs.flags.includes(`${name}=`), name);
});

test("a deep, non-empty tree such as DerivedData is wiped", () => {
  const r = repo();
  for (let i = 0; i < 50; i++) r.write(`.build/ios-deriveddata/Build/Intermediates.noindex/T${i % 5}/obj/f${i}.o`, "x");
  r.write(".build/ios-deriveddata/Logs/Build/LogStoreManifest.plist", "log");
  wipeStale(r.root, host());
  assert.ok(!r.exists(".build/ios-deriveddata"));
  assert.deepEqual(fs.readdirSync(path.join(r.root, ".build")).sort(), ["ci-build-key"]);
});

// A process that still writes into the tree, as Xcode's build service can in DerivedData after its build: the wipe
// must not fail, and the path the next build uses must be empty. Windows refuses to rename a directory a process
// works in, so there the wipe removes it in place and this case does not arise.
test("a tree another process keeps writing into is set aside, and its rest goes on a later run", { skip: process.platform === "win32" }, async () => {
  const r = repo();
  wipeStale(r.root, host());
  r.write(".build/ios-deriveddata/Logs/start", "x");
  r.write("Package.resolved", "{\"pins\":[]}\n");
  r.git("add", "-A");
  const { spawn } = await import("node:child_process");
  const writer = spawn(process.execPath, ["-e", `
    process.chdir(${JSON.stringify(path.join(r.root, ".build", "ios-deriveddata", "Logs"))});
    const fs = require("node:fs");
    let i = 0;
    console.log("writing");
    setInterval(() => { for (let k = 0; k < 20; k++) fs.writeFileSync("f" + i++, "x"); }, 1);
  `]);
  await new Promise((resolve) => writer.stdout.once("data", resolve));
  try {
    await new Promise((resolve) => setTimeout(resolve, 50));
    assert.doesNotThrow(() => wipeStale(r.root, host()));
    assert.ok(!r.exists(".build/ios-deriveddata"));
  } finally {
    writer.kill("SIGKILL");
    await new Promise((resolve) => writer.once("exit", resolve));
  }
  assert.deepEqual(wipeStale(r.root, host()), []);
  assert.deepEqual(fs.readdirSync(path.join(r.root, ".build")).sort(), ["ci-build-key"]);
});

// A system include directory, outside the repository, as /usr/include is.
function systemHeaders() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "build-key-include-"));
  fs.mkdirSync(path.join(dir, "netinet"));
  fs.writeFileSync(path.join(dir, "netinet", "in.h"), "struct in_addr;\n");
  return dir;
}

test("a system header an OS update changed wipes the build output", () => {
  const r = repo();
  const include = systemHeaders();
  wipeStale(r.root, host({ headerDirs: [include] }));
  r.kept();
  assert.deepEqual(wipeStale(r.root, host({ headerDirs: [include] })), []);
  const header = path.join(include, "netinet", "in.h");
  fs.writeFileSync(header, "struct in_addr { unsigned s_addr; };\n");
  fs.utimesSync(header, new Date(), new Date(Date.now() + 60_000));
  assert.ok(wipeStale(r.root, host({ headerDirs: [include] })).includes(path.normalize(".build/debug")));
  assert.ok(!r.exists(".build/debug/Kernels.o"));
  assert.ok(r.exists(".build/hub/model.bin"));
});

test("a system header added, removed or touched changes the stamp; an unchanged tree keeps it", () => {
  const include = systemHeaders();
  const first = treeStamp([include]);
  assert.equal(treeStamp([include]), first);
  fs.writeFileSync(path.join(include, "stdint.h"), "typedef int int32_t;\n");
  const added = treeStamp([include]);
  assert.notEqual(added, first);
  fs.utimesSync(path.join(include, "stdint.h"), new Date(), new Date(Date.now() + 60_000));
  assert.notEqual(treeStamp([include]), added);
  fs.rmSync(path.join(include, "stdint.h"));
  assert.equal(treeStamp([include]), first);
  assert.notEqual(treeStamp([path.join(include, "absent")]), treeStamp([]));
});
