// One kernel thread in a Web Worker: the kernel module on the core's shared memory, then ant_par_worker, which takes
// jobs until ant_par_stop. Message: { module, memory, sp }.
self.onmessage = async (e) => {
  let inst = null;
  try {
    const { module, memory, sp } = e.data;
    inst = await WebAssembly.instantiate(module, { env: { memory } });
    inst.exports.__stack_pointer.value = sp;
    inst.exports.ant_par_init();
    self.postMessage("ready");
    inst.exports.ant_par_worker();
  } catch (err) { inst?.exports.ant_par_fail?.(); self.postMessage({ error: String(err?.stack ?? err) }); }
};
