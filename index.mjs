// BowEcho Region Global velocity dealiasing, as a self-contained WebAssembly
// module. See README.md for the algorithm and its provenance.

import { WASM_BASE64 } from "./wasm-inline.mjs";

/** ABI this wrapper speaks. `createDealiaser` refuses a module that disagrees. */
export const ABI_VERSION = 1;
/** Additive RIFT-VDA API version understood by this wrapper. */
export const RIFT_API_VERSION = 1;
/** Per-gate reason bits returned by `dealiasRift()`. */
export const RIFT_REASONS = Object.freeze({
  RESIDUE_TRIGGER: 1 << 0,
  BRANCH_UNSTABLE: 1 << 1,
  TEMPORAL_ANCHOR: 1 << 2,
  VERTICAL_ANCHOR: 1 << 3,
  ENVIRONMENTAL_ANCHOR: 1 << 4,
  CALLER_ANCHOR: 1 << 5,
  VORTEX_PROPOSAL: 1 << 6,
  FUSION_ACCEPTED: 1 << 7,
  CONFLICTING_REFERENCES: 1 << 8,
  LOW_COVERAGE: 1 << 9,
  ABSTAINED: 1 << 10,
  BUDGET_EXCEEDED: 1 << 11,
  NYQUIST_TRANSITION: 1 << 12,
});

const BW_OK = 0;
const ERROR_MESSAGES = {
  [-1]: "a required array was null",
  [-2]: "rows/gates were zero, overflowed, or exceeded the 2^22 (4,194,304) gate ceiling",
  [-3]: "an array was not 4-byte aligned",
  [-4]: "the RIFT options version or flags are not supported",
  [-5]: "a RIFT array length does not match the sweep",
  [-6]: "a RIFT safety budget is outside its supported range",
  [-7]: "a RIFT reference field or kind is invalid",
  [-8]: "RIFT input and output memory ranges overlap",
  [-9]: "automatic RIFT requires finite, physical range geometry",
};

const BYTES_PER_F32 = 4;
const STATS_FIELDS = 5;
const STATS_BYTES = STATS_FIELDS * 4;
const RIFT_OPTIONS_FIELDS = 12;
const RIFT_OPTIONS_BYTES = RIFT_OPTIONS_FIELDS * 4;
const RIFT_STATS_FIELDS = 16;
const RIFT_STATS_BYTES = RIFT_STATS_FIELDS * 4;
const BYTES_PER_U16 = 2;
const MAX_REFERENCES = 4;
const MAX_RIFT_BUDGET = 262_144;
const RIFT_FLAG_DISABLE_AUTOMATIC_SINGLE_SWEEP = 1 << 0;
const REFERENCE_KINDS = {
  caller: 0,
  temporal: 1,
  vertical: 2,
  environmental: 3,
};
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

function asUint8(value, length, name) {
  if (value == null || typeof value === "string" || typeof value.length !== "number") {
    throw new DealiasError(`${name} must be a Uint8Array or array-like`);
  }
  if (value.length !== length) {
    throw new DealiasError(`${name} has ${value.length} entries, expected ${length}`);
  }
  if (value instanceof Uint8Array) return value;
  const converted = Uint8Array.from(value);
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

function boundedInt(value, name, minimum, maximum) {
  if (!Number.isInteger(value) || value < minimum || value > maximum) {
    throw new DealiasError(
      `${name} must be an integer from ${minimum} through ${maximum}, got ${value}`,
    );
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
      rift: null,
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
    this.#freeRiftSlots(slots);
    const { bw_free: free } = this.#exports;
    if (slots.vel) free(slots.vel, slots.velBytes);
    if (slots.azim) free(slots.azim, slots.rayBytes);
    if (slots.nyq) free(slots.nyq, slots.rayBytes);
    if (slots.out) free(slots.out, slots.velBytes);
    if (slots.stats) free(slots.stats, STATS_BYTES);
    this.#slots = null;
  }

  #freeRiftSlots(slots) {
    const rift = slots.rift;
    if (!rift) return;
    const { bw_free: free } = this.#exports;
    for (const [pointer, bytes] of [
      [rift.references, rift.referenceBytes],
      [rift.quality, rift.qualityBytes],
      [rift.kinds, rift.kindBytes],
      [rift.reflectivity, rift.reflectivityBytes],
      [rift.spectrumWidth, rift.spectrumWidthBytes],
      [rift.rhoHv, rift.rhoHvBytes],
      [rift.options, RIFT_OPTIONS_BYTES],
      [rift.folds, slots.total],
      [rift.confidence, slots.total],
      [rift.reasons, slots.total * BYTES_PER_U16],
      [rift.stats, RIFT_STATS_BYTES],
    ]) {
      if (pointer) free(pointer, bytes);
    }
    slots.rift = null;
  }

  #ensureRiftSlots(slots, referenceCount, hasQuality, momentMask) {
    const key = `${referenceCount}:${hasQuality ? 1 : 0}:${momentMask}`;
    if (slots.rift?.key === key) return slots.rift;
    this.#freeRiftSlots(slots);

    const { bw_alloc: alloc } = this.#exports;
    const rift = {
      key,
      referenceBytes: referenceCount * slots.velBytes,
      qualityBytes: hasQuality ? referenceCount * slots.total : 0,
      kindBytes: referenceCount,
      reflectivityBytes: momentMask & 1 ? slots.velBytes : 0,
      spectrumWidthBytes: momentMask & 2 ? slots.velBytes : 0,
      rhoHvBytes: momentMask & 4 ? slots.velBytes : 0,
      references: 0,
      quality: 0,
      kinds: 0,
      reflectivity: 0,
      spectrumWidth: 0,
      rhoHv: 0,
      options: 0,
      folds: 0,
      confidence: 0,
      reasons: 0,
      stats: 0,
    };
    const allocate = (bytes) => (bytes === 0 ? 0 : alloc(bytes));
    rift.references = allocate(rift.referenceBytes);
    rift.quality = allocate(rift.qualityBytes);
    rift.kinds = allocate(rift.kindBytes);
    rift.reflectivity = allocate(rift.reflectivityBytes);
    rift.spectrumWidth = allocate(rift.spectrumWidthBytes);
    rift.rhoHv = allocate(rift.rhoHvBytes);
    rift.options = alloc(RIFT_OPTIONS_BYTES);
    rift.folds = alloc(slots.total);
    rift.confidence = alloc(slots.total);
    rift.reasons = alloc(slots.total * BYTES_PER_U16);
    rift.stats = alloc(RIFT_STATS_BYTES);
    slots.rift = rift;

    const required = [
      [rift.references, rift.referenceBytes],
      [rift.quality, rift.qualityBytes],
      [rift.kinds, rift.kindBytes],
      [rift.reflectivity, rift.reflectivityBytes],
      [rift.spectrumWidth, rift.spectrumWidthBytes],
      [rift.rhoHv, rift.rhoHvBytes],
      [rift.options, RIFT_OPTIONS_BYTES],
      [rift.folds, slots.total],
      [rift.confidence, slots.total],
      [rift.reasons, slots.total * BYTES_PER_U16],
      [rift.stats, RIFT_STATS_BYTES],
    ];
    if (required.some(([pointer, bytes]) => bytes > 0 && !pointer)) {
      const requested = required.reduce((sum, [, bytes]) => sum + bytes, 0);
      this.#freeRiftSlots(slots);
      throw new DealiasError(
        `could not allocate ${requested / 1024 / 1024} MiB of RIFT buffers`,
      );
    }
    return rift;
  }

  /**
   * Dealias one tilt, writing into `out` when supplied (and allocating a fresh
   * `Float32Array` otherwise). Returns `{ velocity, stats }`.
   */
  dealias(input, out) {
    const prepared = this.#prepare(input, out);
    const { rows, gates, total, velocity, azimuth, nyquist, slots } = prepared;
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
        wraps: raw[4] === 1,
      },
    };
  }

  /**
   * Dealias one tilt with opt-in gate-resolution RIFT-VDA refinement. Reference
   * fields supplied in `input.context` must already share the current grid.
   */
  dealiasRift(input, out) {
    const solve = this.#exports.bw_dealias_rift_v1;
    const version = this.#exports.bw_rift_api_version;
    if (
      typeof solve !== "function" ||
      typeof version !== "function" ||
      version() !== RIFT_API_VERSION
    ) {
      throw new DealiasError("this module does not support the RIFT-VDA v1 API");
    }
    const prepared = this.#prepare(input, out);
    const { rows, gates, total, velocity, azimuth, nyquist, slots } = prepared;
    const context = input.context ?? {};
    if (context == null || typeof context !== "object") {
      throw new DealiasError("context must be an object");
    }
    const referenceInputs = context.references ?? [];
    if (
      typeof referenceInputs === "string" ||
      typeof referenceInputs.length !== "number"
    ) {
      throw new DealiasError("context.references must be an array-like collection");
    }
    if (referenceInputs.length > MAX_REFERENCES) {
      throw new DealiasError(
        `context.references has ${referenceInputs.length} fields; at most ${MAX_REFERENCES} are supported`,
      );
    }
    const references = Array.from(referenceInputs, (reference, index) => {
      if (reference == null || typeof reference !== "object") {
        throw new DealiasError(`context.references[${index}] must be an object`);
      }
      const kind = REFERENCE_KINDS[reference.kind];
      if (kind === undefined) {
        throw new DealiasError(
          `context.references[${index}].kind must be caller, temporal, vertical, or environmental`,
        );
      }
      return {
        kind,
        velocity: asFloat32(
          reference.velocity,
          total,
          `context.references[${index}].velocity`,
        ),
        quality:
          reference.quality === undefined
            ? null
            : asUint8(
                reference.quality,
                total,
                `context.references[${index}].quality`,
              ),
      };
    });
    const reflectivity =
      context.reflectivity === undefined
        ? null
        : asFloat32(context.reflectivity, total, "context.reflectivity");
    const spectrumWidth =
      context.spectrumWidth === undefined
        ? null
        : asFloat32(context.spectrumWidth, total, "context.spectrumWidth");
    const rhoHv =
      context.rhoHv === undefined
        ? null
        : asFloat32(context.rhoHv, total, "context.rhoHv");

    const requested = input.rift ?? {};
    if (requested == null || typeof requested !== "object") {
      throw new DealiasError("rift must be an object");
    }
    const options = {
      maxAbsFold: boundedInt(requested.maxAbsFold ?? 4, "rift.maxAbsFold", 1, 8),
      maxRois: boundedInt(requested.maxRois ?? 4, "rift.maxRois", 1, 16),
      maxRoiGates: boundedInt(
        requested.maxRoiGates ?? 65_536,
        "rift.maxRoiGates",
        1,
        MAX_RIFT_BUDGET,
      ),
      maxTotalRoiGates: boundedInt(
        requested.maxTotalRoiGates ?? 0,
        "rift.maxTotalRoiGates",
        0,
        MAX_RIFT_BUDGET,
      ),
      minConfidence: boundedInt(
        requested.minConfidence ?? 160,
        "rift.minConfidence",
        0,
        255,
      ),
      automaticSingleSweep: requested.automaticSingleSweep ?? true,
      firstGateMeters: requested.firstGateMeters,
      gateSpacingMeters: requested.gateSpacingMeters,
    };
    if (typeof options.automaticSingleSweep !== "boolean") {
      throw new DealiasError("rift.automaticSingleSweep must be a boolean");
    }
    if (
      options.automaticSingleSweep &&
      (!Number.isFinite(options.firstGateMeters) ||
        options.firstGateMeters < 0 ||
        !Number.isFinite(options.gateSpacingMeters) ||
        options.gateSpacingMeters <= 0)
    ) {
      throw new DealiasError(
        "rift.firstGateMeters must be finite and non-negative, and rift.gateSpacingMeters must be finite and positive, when automaticSingleSweep is enabled",
      );
    }

    const hasQuality = references.some((reference) => reference.quality !== null);
    const momentMask =
      (reflectivity ? 1 : 0) | (spectrumWidth ? 2 : 0) | (rhoHv ? 4 : 0);
    const rift = this.#ensureRiftSlots(
      slots,
      references.length,
      hasQuality,
      momentMask,
    );
    const buffer = this.#memory.buffer;
    new Float32Array(buffer, slots.vel, total).set(velocity);
    new Float32Array(buffer, slots.azim, rows).set(azimuth);
    new Float32Array(buffer, slots.nyq, rows).set(nyquist);
    references.forEach((reference, index) => {
      new Float32Array(
        buffer,
        rift.references + index * slots.velBytes,
        total,
      ).set(reference.velocity);
    });
    if (rift.quality) {
      const quality = new Uint8Array(buffer, rift.quality, rift.qualityBytes);
      quality.fill(255);
      references.forEach((reference, index) => {
        if (reference.quality) {
          quality.set(reference.quality, index * total);
        }
      });
    }
    if (rift.kinds) {
      new Uint8Array(buffer, rift.kinds, references.length).set(
        references.map((reference) => reference.kind),
      );
    }
    if (reflectivity) {
      new Float32Array(buffer, rift.reflectivity, total).set(reflectivity);
    }
    if (spectrumWidth) {
      new Float32Array(buffer, rift.spectrumWidth, total).set(spectrumWidth);
    }
    if (rhoHv) new Float32Array(buffer, rift.rhoHv, total).set(rhoHv);
    const encodedOptions = new Uint32Array(
      buffer,
      rift.options,
      RIFT_OPTIONS_FIELDS,
    );
    encodedOptions.set([
      RIFT_OPTIONS_BYTES,
      options.automaticSingleSweep
        ? 0
        : RIFT_FLAG_DISABLE_AUTOMATIC_SINGLE_SWEEP,
      options.maxAbsFold,
      options.maxRois,
      options.maxRoiGates,
      options.maxTotalRoiGates,
      options.minConfidence,
      0,
      0,
      0,
      0,
      0,
    ]);
    const encodedGeometry = new Float32Array(
      buffer,
      rift.options,
      RIFT_OPTIONS_FIELDS,
    );
    encodedGeometry[7] = options.firstGateMeters ?? Number.NaN;
    encodedGeometry[8] = options.gateSpacingMeters ?? Number.NaN;

    const code = solve(
      slots.vel,
      slots.azim,
      slots.nyq,
      rows,
      gates,
      rift.references,
      rift.quality,
      rift.kinds,
      references.length,
      rift.reflectivity,
      rift.spectrumWidth,
      rift.rhoHv,
      rift.options,
      slots.out,
      rift.folds,
      rift.confidence,
      rift.reasons,
      rift.stats,
    );
    if (code !== BW_OK) {
      throw new DealiasError(
        ERROR_MESSAGES[code] ?? `RIFT dealias failed with code ${code}`,
        code,
      );
    }

    const after = this.#memory.buffer;
    const result = out ?? new Float32Array(total);
    result.set(new Float32Array(after, slots.out, total));
    const raw = new Uint32Array(after, rift.stats, RIFT_STATS_FIELDS);
    if (raw[0] !== RIFT_STATS_BYTES) {
      throw new DealiasError(
        `module returned a ${raw[0]}-byte RIFT stats record; expected ${RIFT_STATS_BYTES}`,
        -4,
      );
    }
    return {
      velocity: result,
      folds: new Int8Array(new Int8Array(after, rift.folds, total)),
      confidence: new Uint8Array(new Uint8Array(after, rift.confidence, total)),
      reasons: new Uint16Array(new Uint16Array(after, rift.reasons, total)),
      stats: {
        gatesTotal: raw[1],
        gatesFinite: raw[2],
        gatesModified: raw[3],
        maxAbsFold: raw[4],
        wraps: raw[5] === 1,
        roisDetected: raw[6],
        roisSolved: raw[7],
        roisAccepted: raw[8],
        gatesRefined: raw[9],
        gatesAmbiguous: raw[10],
        budgetAborts: raw[11],
        reasonFlags: raw[12],
        abstainFlags: raw[13],
      },
    };
  }

  #prepare(input, out) {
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

    return {
      rows,
      gates,
      total,
      velocity,
      azimuth,
      nyquist,
      slots: this.#ensureSlots(rows, total),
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
