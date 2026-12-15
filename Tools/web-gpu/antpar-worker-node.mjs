// antpar-worker.js for Node's worker_threads.
import { parentPort } from "node:worker_threads";
parentPort.on("message", async ({ module, memory, sp }) => {
  let inst = null;
  try {
    inst = await WebAssembly.instantiate(module, { env: { memory } });
    inst.exports.__stack_pointer.value = sp;
    inst.exports.ant_par_init();
    parentPort.postMessage("ready");
    inst.exports.ant_par_worker();
  } catch (err) { inst?.exports.ant_par_fail?.(); parentPort.postMessage({ error: String(err?.stack ?? err) }); }
});
