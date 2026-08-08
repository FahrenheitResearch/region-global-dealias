// BowEcho Region Global velocity dealiasing, as a self-contained WebAssembly
// module. See README.md for the algorithm and its provenance.

import { WASM_BASE64 } from "./wasm-inline.mjs";

/** ABI this wrapper speaks. `createDealiaser` refuses a module that disagrees. */
export const ABI_VERSION = 1;

const BW_OK = 0;
const ERROR_MESSAGES = {
  [-1]: "a required array was null",
  [-2]: "rows/gates were zero, overflowed, or exceeded the 2^22 (4,194,304) gate ceiling",
  [-3]: "an array was not 4-byte aligned",
  [-4]: "the module returned an unexpected encoding (version mismatch?)",
};

const BYTES_PER_F32 = 4;
const STATS_FIELDS = 5;
const STATS_BYTES = STATS_FIELDS * 4;
/** Mirrors `BW_MAX_GATES` in the Rust module (2^22). */
const MAX_GATES = 1 << 22;

/** Thrown for both caller mistakes and non-zero return codes from the module. */
export class DealiasError extends Error {
  constructor(message, code) {
    super(message);
    this.name = "DealiasError";
    /** Negative `BW_ERR_*` code, or `null` when validation failed in JS. */
    this.code = code ?? null;
  }
}

function base64ToBytes(base64) {
  // Node/Bun have Buffer; browsers, Deno, and Workers have atob. One of the two
  // is present in every runtime this package targets.
  if (typeof Buffer !== "undefined" && typeof Buffer.from === "function") {
    const buf = Buffer.from(base64, "base64");
    return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  }
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

/**
 * Instantiate the dealiaser.
 *
 * By default the module is decoded from bytes embedded in this package, so no
 * fetch, filesystem access, or bundler plugin is involved. Pass `module` (a
 * pre-compiled `WebAssembly.Module`) or `wasm` (bytes) to load it yourself —
 * on Cloudflare Workers, `import wasm from "./dealias.wasm"` then
 * `createDealiaser({ module: wasm })`.
 */
export async function createDealiaser(options = {}) {
  let instance;
  if (options.module) {
    instance = new WebAssembly.Instance(options.module, {});
  } else {
    const bytes = options.wasm ?? base64ToBytes(WASM_BASE64);
    ({ instance } = await WebAssembly.instantiate(bytes, {}));
  }

  const abi = instance.exports.bw_abi_version();
  if (abi !== ABI_VERSION) {
    throw new DealiasError(
      `module ABI ${abi} does not match this wrapper's ABI ${ABI_VERSION}`,
    );
  }
  return new Dealiaser(instance);
}

function asFloat32(value, length, name) {
  // A string is array-like and would silently convert to a run of NaN, which
  // reads as "no data" rather than as the mistake it is.
  if (value == null || typeof value === "string" || typeof value.length !== "number") {
    throw new DealiasError(`${name} must be a Float32Array or array-like`);
  }
  if (value.length !== length) {
    throw new DealiasError(
      `${name} has ${value.length} entries, expected ${length}`,
    );
  }
  if (value instanceof Float32Array) return value;

  const converted = Float32Array.from(value);
  // `Float32Array.from` follows the iterator when there is one, which can
  // yield a different count than `length` advertised. Re-check rather than
  // let a short array leave stale scratch bytes in the result.
  if (converted.length !== length) {
    throw new DealiasError(
      `${name} yielded ${converted.length} values, expected ${length}`,
    );
  }
  return converted;
}

function positiveInt(value, name) {
  if (!Number.isInteger(value) || value <= 0) {
    throw new DealiasError(`${name} must be a positive integer, got ${value}`);
  }
  return value;
}

/**
 * One dealiaser bound to one WebAssembly instance.
 *
 * Not safe for concurrent use: a single instance owns one set of scratch
 * buffers. Use one `Dealiaser` per worker, or `createDealiaserPool`.
 */
export class Dealiaser {
  #exports;
  #memory;
  #slots = null;
  #disposed = false;

  constructor(instance) {
    this.#exports = instance.exports;
    this.#memory = instance.exports.memory;
  }

  /**
   * Grow the module-side scratch buffers to fit this sweep, reusing them when
   * the shape is unchanged — the common case for a live feed, where every tilt
   * of a volume has the same geometry.
   */
  #ensureSlots(rows, total) {
    if (this.#slots && this.#slots.rows === rows && this.#slots.total === total) {
      return this.#slots;
    }
    this.#freeSlots();
    const { bw_alloc: alloc } = this.#exports;
    const slots = {
      rows,
      total,
      velBytes: total * BYTES_PER_F32,
      rayBytes: rows * BYTES_PER_F32,
      vel: 0,
      azim: 0,
      nyq: 0,
      out: 0,
      stats: 0,
    };
    slots.vel = alloc(slots.velBytes);
    slots.azim = alloc(slots.rayBytes);
    slots.nyq = alloc(slots.rayBytes);
    slots.out = alloc(slots.velBytes);
    slots.stats = alloc(STATS_BYTES);
    if (!slots.vel || !slots.azim || !slots.nyq || !slots.out || !slots.stats) {
      this.#slots = slots;
      this.#freeSlots();
      throw new DealiasError(
        `could not allocate ${(2 * slots.velBytes) / 1024 / 1024} MiB for a ${rows}-ray sweep`,
      );
    }
    this.#slots = slots;
    return slots;
  }

  #freeSlots() {
    const slots = this.#slots;
    if (!slots) return;
    const { bw_free: free } = this.#exports;
    if (slots.vel) free(slots.vel, slots.velBytes);
    if (slots.azim) free(slots.azim, slots.rayBytes);
    if (slots.nyq) free(slots.nyq, slots.rayBytes);
    if (slots.out) free(slots.out, slots.velBytes);
    if (slots.stats) free(slots.stats, STATS_BYTES);
    this.#slots = null;
  }

  /**
   * Dealias one tilt, writing into `out` when supplied (and allocating a fresh
   * `Float32Array` otherwise). Returns `{ velocity, stats }`.
   */
  dealias(input, out) {
    if (this.#disposed) throw new DealiasError("this Dealiaser was disposed");

    const rows = positiveInt(input.rows, "rows");
    const gates = positiveInt(input.gates, "gates");
    const total = rows * gates;
    // Mirrors BW_MAX_GATES in the module. Checked here as well so an
    // over-large request is rejected before #ensureSlots grows the
    // WebAssembly heap for buffers the module would then refuse — linear
    // memory never shrinks, so that growth would be permanent.
    if (!Number.isSafeInteger(total) || total > MAX_GATES) {
      throw new DealiasError(
        `rows * gates (${rows} * ${gates} = ${total}) exceeds the ${MAX_GATES} gate ceiling`,
      );
    }

    const velocity = asFloat32(input.velocity, total, "velocity");
    const azimuth = asFloat32(input.azimuth, rows, "azimuth");
    const nyquist =
      typeof input.nyquist === "number"
        ? new Float32Array(rows).fill(input.nyquist)
        : asFloat32(input.nyquist, rows, "nyquist");

    if (out !== undefined && !(out instanceof Float32Array)) {
      throw new DealiasError("out must be a Float32Array");
    }
    if (out !== undefined && out.length !== total) {
      throw new DealiasError(
        `out has ${out.length} entries, expected ${total}`,
      );
    }

    const slots = this.#ensureSlots(rows, total);

    // Views are taken fresh here and again after the call: `bw_dealias`
    // allocates internally, and any growth of the WebAssembly memory detaches
    // every existing view of `memory.buffer`.
    const buffer = this.#memory.buffer;
    new Float32Array(buffer, slots.vel, total).set(velocity);
    new Float32Array(buffer, slots.azim, rows).set(azimuth);
    new Float32Array(buffer, slots.nyq, rows).set(nyquist);

    const code = this.#exports.bw_dealias(
      slots.vel,
      slots.azim,
      slots.nyq,
      rows,
      gates,
      slots.out,
      slots.stats,
    );
    if (code !== BW_OK) {
      throw new DealiasError(
        ERROR_MESSAGES[code] ?? `dealias failed with code ${code}`,
        code,
      );
    }

    const after = this.#memory.buffer;
    const result = out ?? new Float32Array(total);
    result.set(new Float32Array(after, slots.out, total));
    const raw = new Uint32Array(after, slots.stats, STATS_FIELDS);

    return {
      velocity: result,
      stats: {
        gatesTotal: raw[0],
        gatesFinite: raw[1],
        gatesModified: raw[2],
        maxAbsFold: raw[3],
        /**
         * Whether the ray order closed a full sweep. `false` means a partial
         * sector was solved without the wrap-around adjacency between the last
         * and first ray. See the README's "Sector feeds" note.
         */
        wraps: raw[4] === 1,
      },
    };
  }

  /**
   * Release the module-side scratch buffers. The instance is spent afterwards
   * — further `dealias` calls throw. Calling it twice is harmless.
   */
  dispose() {
    this.#freeSlots();
    this.#disposed = true;
  }
}
