/** ABI version this wrapper speaks. */
export declare const ABI_VERSION: 1;
/** Additive RIFT-VDA API version understood by this wrapper. */
export declare const RIFT_API_VERSION: 1;
/** Per-gate reason bits returned by {@link Dealiaser.dealiasRift}. */
export declare const RIFT_REASONS: Readonly<{
  RESIDUE_TRIGGER: 1;
  BRANCH_UNSTABLE: 2;
  TEMPORAL_ANCHOR: 4;
  VERTICAL_ANCHOR: 8;
  ENVIRONMENTAL_ANCHOR: 16;
  CALLER_ANCHOR: 32;
  VORTEX_PROPOSAL: 64;
  FUSION_ACCEPTED: 128;
  CONFLICTING_REFERENCES: 256;
  LOW_COVERAGE: 512;
  ABSTAINED: 1024;
  BUDGET_EXCEEDED: 2048;
  NYQUIST_TRANSITION: 4096;
}>;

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

/** RIFT-specific diagnostics appended to the ordinary solve statistics. */
export interface RiftStats extends DealiasStats {
  roisDetected: number;
  roisSolved: number;
  roisAccepted: number;
  gatesRefined: number;
  gatesAmbiguous: number;
  budgetAborts: number;
  /** OR of every per-gate reason bit in this solve. */
  reasonFlags: number;
  /** Abstention-related subset of `reasonFlags`. */
  abstainFlags: number;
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

export type RiftReferenceKind =
  | "caller"
  | "temporal"
  | "vertical"
  | "environmental";

/** A true radial-velocity reference already projected onto the current grid. */
export interface RiftReference {
  kind: RiftReferenceKind;
  /** `rows * gates` true radial velocities in m/s. Non-finite = absent. */
  velocity: Float32Array | ArrayLike<number>;
  /** Optional per-gate reference quality, 0..255. Omitted = 255 when finite. */
  quality?: Uint8Array | ArrayLike<number>;
}

/** Optional context used for branch selection, never as a truth mask. */
export interface RiftContext {
  /** Up to four current-grid reference fields, resolved by stable kind priority. */
  references?: readonly RiftReference[];
  /** Reserved contextual moment; accepted by v1 but not yet used as a truth mask. */
  reflectivity?: Float32Array | ArrayLike<number>;
  /** Reserved contextual moment; accepted by v1 but not yet used as a truth mask. */
  spectrumWidth?: Float32Array | ArrayLike<number>;
  /** Reserved contextual moment; accepted by v1 but not yet used as a truth mask. */
  rhoHv?: Float32Array | ArrayLike<number>;
}

export interface RiftOptions {
  /** Absolute fold safety cap. Default 4; allowed 1..8. */
  maxAbsFold?: number;
  /** Maximum candidate ROIs. Default 4; allowed 1..16. */
  maxRois?: number;
  /** Maximum gates in one ROI. Default 65,536; hard maximum 262,144. */
  maxRoiGates?: number;
  /** Total ROI budget; 0 selects the solver's adaptive default. */
  maxTotalRoiGates?: number;
  /** Minimum accepted proposal confidence, 0..255. Default 160. */
  minConfidence?: number;
  /**
   * Run automatic velocity-only single-sweep proposals. Defaults to `true` in
   * JavaScript. Set `false` for reference-only refinement without geometry.
   */
  automaticSingleSweep?: boolean;
  /** Slant range to gate zero in metres. Required and >= 0 when automatic. */
  firstGateMeters?: number;
  /** Gate-center spacing in metres. Required and > 0 when automatic. */
  gateSpacingMeters?: number;
}

export interface RiftInput extends DealiasInput {
  context?: RiftContext;
  rift?: RiftOptions;
}

export interface RiftResult {
  /** RIFT-refined velocities in m/s. */
  velocity: Float32Array;
  /** Final absolute Nyquist fold at every gate. */
  folds: Int8Array;
  /** Accepted-refinement confidence. Baseline/unmodified gates are zero. */
  confidence: Uint8Array;
  /** Per-gate OR-ed flags from {@link RIFT_REASONS}. */
  reasons: Uint16Array;
  stats: RiftStats;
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
  /** Opt-in RIFT-VDA gate-resolution refinement. */
  dealiasRift(input: RiftInput, out?: Float32Array): RiftResult;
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
