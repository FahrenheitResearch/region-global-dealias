/** ABI version this wrapper speaks. */
export declare const ABI_VERSION: 1;

/** Thrown for caller mistakes and for non-zero return codes from the module. */
export declare class DealiasError extends Error {
  name: "DealiasError";
  /** Negative `BW_ERR_*` code, or `null` when validation failed in JS. */
  code: number | null;
}

/** Per-solve diagnostics. */
export interface DealiasStats {
  /** `rows * gates`. */
  gatesTotal: number;
  /** Gates that carried a finite velocity on input. */
  gatesFinite: number;
  /** Gates moved by at least one Nyquist interval. */
  gatesModified: number;
  /** Largest `|fold|` applied anywhere on the sweep. */
  maxAbsFold: number;
  /**
   * Whether the ray order closed a full sweep. `false` means a partial sector
   * was solved without the wrap-around adjacency between the last and first
   * ray. See the README's "Sector feeds" note for when to trust this.
   */
  wraps: boolean;
}

export interface DealiasInput {
  /** `rows * gates` velocities in m/s, row-major by ray. Non-finite = no data. */
  velocity: Float32Array | ArrayLike<number>;
  /** One azimuth in degrees per ray. */
  azimuth: Float32Array | ArrayLike<number>;
  /**
   * Nyquist velocity in m/s: one value for the whole sweep, or one per ray for
   * split-cut / dual-PRF data. Non-finite or non-positive means "unknown", and
   * that ray falls back to the sweep median.
   */
  nyquist: number | Float32Array | ArrayLike<number>;
  /** Number of rays. */
  rows: number;
  /** Number of gates per ray. */
  gates: number;
}

export interface DealiasResult {
  /** Dealiased velocities in m/s, non-finite where the input had no data. */
  velocity: Float32Array;
  stats: DealiasStats;
}

export interface CreateDealiaserOptions {
  /** A pre-compiled module — the right choice on Cloudflare Workers. */
  module?: WebAssembly.Module;
  /** Raw module bytes, if you would rather load `dealias.wasm` yourself. */
  wasm?: BufferSource;
}

/**
 * One dealiaser bound to one WebAssembly instance.
 *
 * Not safe for concurrent use: a single instance owns one set of scratch
 * buffers. Use one per worker, or {@link createDealiaserPool}.
 */
export declare class Dealiaser {
  /** Construct via {@link createDealiaser}, which compiles the module first. */
  private constructor();
  /** Dealias one tilt, optionally writing into a caller-owned `out` array. */
  dealias(input: DealiasInput, out?: Float32Array): DealiasResult;
  /** Release the module-side scratch buffers. */
  dispose(): void;
}

/**
 * Instantiate the dealiaser. With no options the module is decoded from bytes
 * embedded in this package, so no fetch, filesystem access, or bundler plugin
 * is involved.
 */
export declare function createDealiaser(
  options?: CreateDealiaserOptions,
): Promise<Dealiaser>;
