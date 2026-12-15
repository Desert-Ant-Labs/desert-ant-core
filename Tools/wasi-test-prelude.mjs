// The test runners' prelude for `mise run test:wasi` (PackageToJS --prelude): the page's kernel-thread imports
// (`antpar`, packages/ant-web/src/antpar.js) answering one thread, so a core built with the Ant Kernels
// (DAL_WASM_SIMD) instantiates under Node and runs every kernel on its own thread. Without it such a runner fails
// at instantiate ("module=\"antpar\": module is not an object or function") and none of its tests run.
//
// It also gives Node's WASI file system, which starts empty, the repo's test fixtures at their host path (where
// `#filePath` puts them) and a /tmp, so the suites that read fixture files and write temporary ones run on wasm too.
import { readdirSync, readFileSync } from "node:fs";
import { dirname, join, sep } from "node:path";
import { fileURLToPath } from "node:url";

const fixtures = join(dirname(dirname(fileURLToPath(import.meta.url))), "Tests", "Fixtures");

/** The preopened root's Directory, and the shim's Directory and File classes, taken from the runner's own objects. */
function shimFileSystem(wasi) {
  const root = wasi?.fds?.find((fd) => fd?.prestat_name === "/")?.dir;
  const File = wasi?.fds?.[0]?.file?.constructor;
  if (!root?.contents || !File) throw new Error("test:wasi prelude: the runner's WASI file system has changed shape");
  return { root, Directory: root.constructor, File };
}

function mirror(dir, path, shim) {
  for (const entry of readdirSync(path, { withFileTypes: true })) {
    const at = join(path, entry.name);
    if (entry.isDirectory()) {
      const child = new shim.Directory(new Map());
      dir.contents.set(entry.name, child);
      mirror(child, at, shim);
    } else if (entry.isFile()) {
      dir.contents.set(entry.name, new shim.File(readFileSync(at), { readonly: true }));
    }
  }
}

function addFixtures(wasi) {
  if (!wasi) return; // a browser runner, which has no WASI file system to fill
  const shim = shimFileSystem(wasi);
  let dir = shim.root;
  for (const name of fixtures.split(sep).filter(Boolean)) {
    let child = dir.contents.get(name);
    if (!child) dir.contents.set(name, (child = new shim.Directory(new Map())));
    dir = child;
  }
  mirror(dir, fixtures, shim);
  if (!shim.root.contents.has("tmp")) shim.root.contents.set("tmp", new shim.Directory(new Map()));
}

export function setupOptions(options) {
  addFixtures(options.wasi);
  const add = options.addToCoreImports;
  return {
    ...options,
    addToCoreImports(imports, context) {
      add?.(imports, context);
      imports.antpar = { threads: () => 1, run: () => { throw new Error("no kernel threads in the test runner"); } };
    },
  };
}
