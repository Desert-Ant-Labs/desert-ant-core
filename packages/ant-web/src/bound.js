// A model that runs through its core's binding payloads (the native SDK's FFI payloads): Clips, Title.
import { AntRuntime, AntError } from "../index.js";
import { FfiReader } from "./ffi.js";
import { modelBase, hubToken } from "./catalog.js";

/// Load `name` into a runtime of its own (or `runtime`): its files from `modelBaseUrl`, or from its Hugging Face repo at
/// the pinned revision when the page serves none.
export async function loadBound(name, memoryMB, { modelBaseUrl, variant = null, runtime, build, threads, lowMemory, assetsUrl, cache = true, stallSeconds, fetchSeconds, onProgress } = {}) {
  const baseUrl = modelBase(name, modelBaseUrl);
  const rt = runtime ?? await AntRuntime.load({ build, threads, lowMemory, memoryMB, model: name, assetsUrl });
  try {
    const hfRepoSuffix = typeof globalThis.__dalHfRepoSuffix === "string" ? globalThis.__dalHfRepoSuffix : undefined;
    const info = await rt.call("loadModel", { name, baseUrl, customBase: modelBaseUrl != null, variant, cache, memoryMB, hfToken: hubToken(), ...(hfRepoSuffix !== undefined ? { hfRepoSuffix } : {}), ...downloadLimits({ stallSeconds, fetchSeconds }) },
      (p) => onProgress?.(p.loaded / p.total));
    return { rt, info: { ...rt.info, ...info } };
  } catch (e) { if (!runtime) rt.dispose(); throw e; }
}

/// A load's download limits: its own, else the page's DesertAnt.setDownloadLimits (@desert-ant-labs/core keeps them in
/// `__dalStallSeconds` and `__dalFetchSeconds`), else the runtime's defaults. The worker checks them.
/// A limit set nowhere is left out, so the worker's default applies and the options carry no undefined keys.
export function downloadLimits({ stallSeconds, fetchSeconds } = {}) {
  const limits = { stallSeconds: stallSeconds ?? globalThis.__dalStallSeconds, fetchSeconds: fetchSeconds ?? globalThis.__dalFetchSeconds };
  return Object.fromEntries(Object.entries(limits).filter(([, v]) => v !== undefined));
}

/// Run one call: the result's reader, seconds and memory. `deviceId` names the call's end-user device for licensing.
export async function runBound(rt, input, options, deviceId) {
  const r = await rt.call("run", { input, options, deviceId: checkDeviceId(deviceId) });
  return { reader: new FfiReader(r.bytes), seconds: r.seconds, memoryMB: r.memoryMB };
}

/// A call's `deviceId`: a string, a function that returns one, or nothing.
export function checkDeviceId(device) {
  const id = typeof device === "function" ? device() : device;
  if (id != null && typeof id !== "string") throw new AntError("options", "deviceId is a string, or a function that returns one");
  return id ?? null;
}
