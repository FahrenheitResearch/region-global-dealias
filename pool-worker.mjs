// Worker body for `pool.mjs`. One WebAssembly instance per thread, kept warm
// across tilts so the scratch buffers are reused.
//
// Deliberately free of top-level `await`: a module graph containing one cannot
// be loaded by Node's `require(esm)` bridge, and keeping the whole package
// TLA-free means a CommonJS consumer is never blocked by this file.

import { parentPort } from "node:worker_threads";

import { createDealiaser } from "./index.mjs";

let dealiaser = null;
const backlog = [];

function handle(message) {
  const { id, input } = message;
  try {
    const { velocity, stats } = dealiaser.dealias(input);
    // The result is ours alone, so hand the buffer over instead of copying it.
    parentPort.postMessage({ type: "result", id, velocity, stats }, [
      velocity.buffer,
    ]);
  } catch (error) {
    parentPort.postMessage({
      type: "error",
      id,
      message: error?.message ?? String(error),
      code: error?.code ?? null,
    });
  }
}

parentPort.on("message", (message) => {
  if (message?.type !== "dealias") return;
  // The pool waits for `ready` before dispatching, but buffering costs nothing
  // and removes the ordering assumption.
  if (dealiaser) handle(message);
  else backlog.push(message);
});

createDealiaser().then(
  (instance) => {
    dealiaser = instance;
    parentPort.postMessage({ type: "ready" });
    for (const message of backlog.splice(0)) handle(message);
  },
  (error) => {
    // Rethrow from a fresh tick so this becomes an uncaughtException — and so
    // an `error` event on the parent Worker — instead of depending on the
    // process-wide unhandled-rejection mode. The pool turns that event into a
    // rejection for every job assigned to this thread.
    setImmediate(() => {
      throw error;
    });
  },
);
