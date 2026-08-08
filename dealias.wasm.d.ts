/**
 * Type for `import module from "@fahrenheitresearch/dealias-wasm/dealias.wasm"`.
 *
 * Bundlers that compile WebAssembly at build time — Wrangler for Cloudflare
 * Workers is the one that requires this path — resolve the import to an
 * already-compiled `WebAssembly.Module`. Pass it straight to
 * `createDealiaser({ module })`.
 *
 * Bundlers configured to emit the asset as a URL instead will produce a string
 * at runtime; in that case fetch it yourself and use `createDealiaser({ wasm })`.
 */
declare const module: WebAssembly.Module;
export default module;
