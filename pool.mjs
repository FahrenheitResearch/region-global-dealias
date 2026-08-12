// A Node worker_threads pool for dealiasing many tilts concurrently.
//
// Region Global is single-threaded, so a backend that dealiases a whole volume
// — or several sites at once — wants the tilts running in parallel and off the
// event loop. Each worker holds its own WebAssembly instance; nothing is
// shared, so there is no lock and no shared memory.

import os from "node:os";
import { Worker } from "node:worker_threads";

import { DealiasError } from "./index.mjs";

const WORKER_URL = new URL("./pool-worker.mjs", import.meta.url);

/** `availableParallelism` landed in Node 18.14; fall back for 18.0–18.13. */
function defaultSize() {
  const cores =
    typeof os.availableParallelism === "function"
      ? os.availableParallelism()
      : (os.cpus()?.length ?? 2);
  return Math.max(1, cores - 1);
}

/**
 * Start a pool of dealiasing workers.
 *
 * `size` defaults to one worker per core less one, leaving a core for the
 * caller's event loop. Await the returned promise before submitting work: it
 * resolves once every worker has compiled the module. If any worker fails to
 * start, the whole pool is torn down before the rejection propagates, so a
 * failed construction never leaks threads.
 */
export async function createDealiaserPool(options = {}) {
  const size = options.size ?? defaultSize();
  if (!Number.isInteger(size) || size < 1) {
    throw new DealiasError(`pool size must be a positive integer, got ${size}`);
  }
  const pool = new DealiaserPool(size);
  try {
    await pool.ready;
  } catch (error) {
    await pool.destroy();
    throw error;
  }
  return pool;
}

/** @see createDealiaserPool */
export class DealiaserPool {
  #workers = [];
  #idle = [];
  #queue = [];
  #pending = new Map();
  #nextId = 1;
  #destroyed = false;

  constructor(size) {
    const readies = [];
    for (let index = 0; index < size; index += 1) {
      // Workers inherit `process.execArgv`, and `--input-type` is only legal
      // for `--eval`/stdin input — inheriting it makes a file-backed worker
      // fail to start. Everything else the host chose is passed through.
      const worker = new Worker(WORKER_URL, {
        execArgv: process.execArgv.filter(
          (arg) => !arg.startsWith("--input-type"),
        ),
      });
      readies.push(
        new Promise((resolve, reject) => {
          const onMessage = (message) => {
            if (message?.type === "ready") {
              worker.off("message", onMessage);
              resolve();
            }
          };
          worker.on("message", onMessage);
          // A worker that dies during startup must reject rather than leave
          // `ready` pending forever.
          worker.once("error", reject);
          worker.once("exit", (code) =>
            reject(new DealiasError(`worker exited during startup (code ${code})`)),
          );
        }),
      );
      worker.on("message", (message) => this.#onMessage(worker, message));
      worker.on("error", (error) => this.#retireWorker(worker, error));
      // `exit` fires even when no 'error' was emitted (a hard process kill, or
      // an explicit terminate), so an in-flight job cannot hang forever.
      worker.on("exit", (code) => {
        if (!this.#destroyed) {
          this.#retireWorker(worker, new Error(`worker exited (code ${code})`));
        }
      });
      this.#workers.push(worker);
      this.#idle.push(worker);
    }
    // Workers stay ref'd until the pool is ready, so awaiting `ready` cannot
    // race the event loop draining. From then on a worker is ref'd only while
    // it holds a job, which keeps an idle pool from pinning the process open.
    this.ready = Promise.all(readies).then(() => {
      for (const worker of this.#idle) worker.unref();
      return this;
    });
    // A construction failure is surfaced through `createDealiaserPool`; swallow
    // the duplicate here so it is never an unhandled rejection.
    this.ready.catch(() => {});
    /** Number of live workers. */
    this.size = size;
  }

  /** Tilts submitted but not yet finished. */
  get pending() {
    return this.#pending.size;
  }

  /**
   * Dealias one tilt on the next free worker. Resolves to
   * `{ velocity, stats }`.
   *
   * Input arrays are copied to the worker by default. Pass
   * `{ transfer: true }` to hand the underlying buffers over instead — faster
   * for large sweeps, but it detaches the caller's arrays, so only do it when
   * you will not read them again.
   */
  dealias(input, options = {}) {
    return this.#submit("dealias", input, options);
  }

  /** Dealias one tilt with opt-in RIFT-VDA refinement. */
  dealiasRift(input, options = {}) {
    return this.#submit("dealiasRift", input, options);
  }

  #submit(method, input, options) {
    if (this.#destroyed) {
      return Promise.reject(new DealiasError("this pool was destroyed"));
    }
    if (this.#workers.length === 0) {
      return Promise.reject(new DealiasError("every pool worker has failed"));
    }
    return new Promise((resolve, reject) => {
      const job = {
        id: this.#nextId++,
        method,
        input,
        transfer: !!options.transfer,
        resolve,
        reject,
      };
      // The worker is ref'd while work is outstanding so Node cannot exit with
      // a job in flight, and unref'd again once the pool goes idle.
      const worker = this.#idle.pop();
      if (worker) this.#dispatch(worker, job);
      else this.#queue.push(job);
    });
  }

  #transferListFor(input) {
    const list = [];
    const values = [input.velocity, input.azimuth, input.nyquist];
    const context = input.context;
    if (context) {
      values.push(context.reflectivity, context.spectrumWidth, context.rhoHv);
      for (const reference of context.references ?? []) {
        values.push(reference?.velocity, reference?.quality);
      }
    }
    for (const value of values) {
      if (!ArrayBuffer.isView(value)) continue;
      const buffer = value.buffer;
      // Only a whole, non-shared, non-detached buffer is safely transferable;
      // a view onto a larger buffer would hand over more than this job owns,
      // and a SharedArrayBuffer is not transferable at all.
      if (typeof SharedArrayBuffer !== "undefined" && buffer instanceof SharedArrayBuffer) {
        continue;
      }
      if (
        value.byteOffset === 0 &&
        buffer.byteLength === value.byteLength &&
        !list.includes(buffer)
      ) {
        list.push(buffer);
      }
    }
    return list;
  }

  #dispatch(worker, job) {
    this.#pending.set(job.id, { job, worker });
    worker.ref();
    try {
      worker.postMessage(
        { type: job.method, id: job.id, input: job.input },
        job.transfer ? this.#transferListFor(job.input) : [],
      );
    } catch (error) {
      // A structured-clone failure (an unclonable input, an already-detached
      // buffer) must reject this job and return the worker to service, not
      // strand the pending entry and silently lose a thread.
      this.#pending.delete(job.id);
      this.#settleIdle(worker);
      job.reject(
        new DealiasError(`could not send tilt to worker: ${error?.message ?? error}`),
      );
    }
  }

  /** Hand the worker its next job, or park it as idle. */
  #settleIdle(worker) {
    if (this.#destroyed || !this.#workers.includes(worker)) return;
    const next = this.#queue.shift();
    if (next) {
      this.#dispatch(worker, next);
      return;
    }
    worker.unref();
    if (!this.#idle.includes(worker)) this.#idle.push(worker);
  }

  #onMessage(worker, message) {
    if (message?.type !== "result" && message?.type !== "error") return;
    const entry = this.#pending.get(message.id);
    if (!entry) return;
    this.#pending.delete(message.id);

    if (message.type === "result") {
      entry.job.resolve(
        entry.job.method === "dealiasRift"
          ? {
              velocity: message.velocity,
              folds: message.folds,
              confidence: message.confidence,
              reasons: message.reasons,
              stats: message.stats,
            }
          : { velocity: message.velocity, stats: message.stats },
      );
    } else {
      entry.job.reject(new DealiasError(message.message, message.code));
    }
    this.#settleIdle(worker);
  }

  /**
   * A worker that dies takes its in-flight job with it. Reject that job rather
   * than leaving the caller's promise hanging, drop the worker so later jobs
   * are not dispatched into a dead thread, and — if it was the last one — fail
   * the queue instead of letting it wait for a worker that will never return.
   */
  #retireWorker(worker, error) {
    if (!this.#workers.includes(worker)) return;
    this.#workers = this.#workers.filter((candidate) => candidate !== worker);
    this.#idle = this.#idle.filter((candidate) => candidate !== worker);
    this.size = this.#workers.length;

    for (const [id, entry] of this.#pending) {
      if (entry.worker !== worker) continue;
      this.#pending.delete(id);
      entry.job.reject(
        new DealiasError(`worker failed: ${error?.message ?? error}`),
      );
    }

    if (this.#workers.length === 0) {
      for (const job of this.#queue.splice(0)) {
        job.reject(new DealiasError("every pool worker has failed"));
      }
      return;
    }
    // Redistribute anything still queued to whoever is free.
    while (this.#queue.length > 0 && this.#idle.length > 0) {
      this.#dispatch(this.#idle.pop(), this.#queue.shift());
    }
  }

  /** Terminate every worker. Queued and in-flight jobs reject. */
  async destroy() {
    this.#destroyed = true;
    for (const job of this.#queue.splice(0)) {
      job.reject(new DealiasError("this pool was destroyed"));
    }
    for (const [id, entry] of this.#pending) {
      this.#pending.delete(id);
      entry.job.reject(new DealiasError("this pool was destroyed"));
    }
    const workers = this.#workers.splice(0);
    this.#idle = [];
    this.size = 0;
    await Promise.all(workers.map((worker) => worker.terminate()));
  }
}
