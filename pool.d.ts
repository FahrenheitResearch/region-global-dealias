import type {
  DealiasInput,
  DealiasResult,
  RiftInput,
  RiftResult,
} from "./index.js";

export interface CreateDealiaserPoolOptions {
  /** Workers to start. Defaults to one per core less one. */
  size?: number;
}

export interface PoolDealiasOptions {
  /**
   * Hand the input buffers to the worker instead of copying them. Faster for
   * large sweeps, but it detaches the caller's arrays — only set it when you
   * will not read them again.
   */
  transfer?: boolean;
}

/** A pool of Node worker threads, one WebAssembly instance each. */
export declare class DealiaserPool {
  /**
   * Prefer {@link createDealiaserPool}, which awaits {@link ready} and tears
   * the pool down if any worker fails to start. Constructing directly leaves
   * both of those to you.
   */
  constructor(size: number);
  /** Resolves once every worker has compiled the module. */
  readonly ready: Promise<DealiaserPool>;
  /** Live worker count. Drops if a worker dies. */
  readonly size: number;
  /** Tilts submitted but not yet finished. */
  readonly pending: number;
  /** Dealias one tilt on the next free worker. */
  dealias(
    input: DealiasInput,
    options?: PoolDealiasOptions,
  ): Promise<DealiasResult>;
  /** Dealias one tilt with opt-in RIFT-VDA refinement. */
  dealiasRift(
    input: RiftInput,
    options?: PoolDealiasOptions,
  ): Promise<RiftResult>;
  /** Terminate every worker. Queued and in-flight jobs reject. */
  destroy(): Promise<void>;
}

export declare function createDealiaserPool(
  options?: CreateDealiaserPoolOptions,
): Promise<DealiaserPool>;
