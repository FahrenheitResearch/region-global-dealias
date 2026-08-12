import assert from "node:assert/strict";
import { after, describe, it } from "node:test";

import {
  ABI_VERSION,
  RIFT_API_VERSION,
  RIFT_REASONS,
  DealiasError,
  createDealiaser,
} from "../index.mjs";
import { createDealiaserPool } from "../pool.mjs";

const NYQUIST = 22.5;

/** Wrap a true velocity into the ±Nyquist window a radar would report. */
function foldValue(value, nyquist) {
  const interval = 2 * nyquist;
  return (((value + nyquist) % interval) + interval) % interval - nyquist;
}

/**
 * A synthetic sweep whose true velocity ramps well past Nyquist along every
 * ray, with an azimuthal component and scattered no-data gates.
 */
function foldedSweep(rows = 72, gates = 200) {
  const velocity = new Float32Array(rows * gates);
  const azimuth = new Float32Array(rows);
  const nyquist = new Float32Array(rows).fill(NYQUIST);
  for (let ray = 0; ray < rows; ray += 1) {
    azimuth[ray] = (ray * 360) / rows;
    for (let gate = 0; gate < gates; gate += 1) {
      const truth =
        -62 + 124 * (gate / gates) + 8 * Math.sin((ray * 2 * Math.PI) / rows);
      velocity[ray * gates + gate] =
        gate % 37 === 0 ? Number.NaN : foldValue(truth, NYQUIST);
    }
  }
  return { velocity, azimuth, nyquist, rows, gates };
}

/** Largest jump between adjacent gates along a ray; the fold-residue measure. */
function maxAdjacentJump(field, rows, gates) {
  let worst = 0;
  for (let ray = 0; ray < rows; ray += 1) {
    for (let gate = 1; gate < gates; gate += 1) {
      const a = field[ray * gates + gate - 1];
      const b = field[ray * gates + gate];
      if (Number.isFinite(a) && Number.isFinite(b)) {
        worst = Math.max(worst, Math.abs(a - b));
      }
    }
  }
  return worst;
}

function fnv1a(float32) {
  const bytes = new Uint8Array(
    float32.buffer,
    float32.byteOffset,
    float32.byteLength,
  );
  let hash = 0x811c9dc5 >>> 0;
  for (const byte of bytes) {
    hash = (hash ^ byte) >>> 0;
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return hash;
}

describe("createDealiaser", () => {
  it("instantiates from the embedded module and reports its ABI", async () => {
    const dealiaser = await createDealiaser();
    assert.equal(ABI_VERSION, 1);
    assert.ok(dealiaser);
    dealiaser.dispose();
  });

  it("accepts caller-supplied module bytes", async () => {
    const { readFile } = await import("node:fs/promises");
    const bytes = await readFile(new URL("../dealias.wasm", import.meta.url));
    const dealiaser = await createDealiaser({ wasm: bytes });
    const sweep = foldedSweep(36, 80);
    assert.equal(dealiaser.dealias(sweep).velocity.length, 36 * 80);
    dealiaser.dispose();
  });

  it("accepts a pre-compiled module, the Cloudflare Workers path", async () => {
    const { readFile } = await import("node:fs/promises");
    const bytes = await readFile(new URL("../dealias.wasm", import.meta.url));
    const module = await WebAssembly.compile(bytes);
    const dealiaser = await createDealiaser({ module });
    const sweep = foldedSweep(36, 80);
    assert.equal(dealiaser.dealias(sweep).velocity.length, 36 * 80);
    dealiaser.dispose();
  });
});

describe("dealias", () => {
  it("removes fold discontinuities", async () => {
    const dealiaser = await createDealiaser();
    const sweep = foldedSweep();

    // The test is vacuous unless the fixture really is aliased.
    const before = maxAdjacentJump(sweep.velocity, sweep.rows, sweep.gates);
    assert.ok(before > NYQUIST, `fixture is not aliased (${before})`);

    const { velocity } = dealiaser.dealias(sweep);
    const after = maxAdjacentJump(velocity, sweep.rows, sweep.gates);
    assert.ok(after < NYQUIST, `left a ${after} m/s jump`);
    dealiaser.dispose();
  });

  it("reports stats that describe the solve", async () => {
    const dealiaser = await createDealiaser();
    const sweep = foldedSweep();
    const { stats } = dealiaser.dealias(sweep);
    assert.equal(stats.gatesTotal, sweep.rows * sweep.gates);
    assert.ok(stats.gatesFinite > 0 && stats.gatesFinite < stats.gatesTotal);
    assert.ok(stats.gatesModified > 0);
    assert.ok(stats.maxAbsFold >= 1);
    assert.equal(stats.wraps, true);
    dealiaser.dispose();
  });

  it("is bit-for-bit reproducible across calls", async () => {
    const dealiaser = await createDealiaser();
    const sweep = foldedSweep();
    const first = dealiaser.dealias(sweep).velocity;
    const second = dealiaser.dealias(sweep).velocity;
    assert.deepEqual(new Uint32Array(first.buffer), new Uint32Array(second.buffer));
    dealiaser.dispose();
  });

  /**
   * Golden value. A change here means the engine's output moved — which may be
   * intentional, but must never happen silently, since downstream products are
   * built on these velocities.
   */
  it("matches the pinned golden checksum", async () => {
    const dealiaser = await createDealiaser();
    const { velocity, stats } = dealiaser.dealias(foldedSweep());
    assert.equal(fnv1a(velocity), 0xbdc65c01);
    assert.deepEqual(stats, {
      gatesTotal: 14400,
      gatesFinite: 13968,
      gatesModified: 8890,
      maxAbsFold: 2,
      wraps: true,
    });
    dealiaser.dispose();
  });

  it("treats a scalar Nyquist as a per-ray constant", async () => {
    const dealiaser = await createDealiaser();
    const sweep = foldedSweep();
    const perRay = dealiaser.dealias(sweep).velocity;
    const scalar = dealiaser.dealias({ ...sweep, nyquist: NYQUIST }).velocity;
    assert.deepEqual(
      new Uint32Array(perRay.buffer),
      new Uint32Array(scalar.buffer),
    );
    dealiaser.dispose();
  });

  it("passes no-data gates through as non-finite", async () => {
    const dealiaser = await createDealiaser();
    const sweep = foldedSweep(36, 80);
    const { velocity } = dealiaser.dealias(sweep);
    for (let i = 0; i < sweep.velocity.length; i += 1) {
      if (!Number.isFinite(sweep.velocity[i])) {
        assert.ok(!Number.isFinite(velocity[i]), `gate ${i} should be no-data`);
      }
    }
    dealiaser.dispose();
  });

  it("writes into a caller-supplied output array", async () => {
    const dealiaser = await createDealiaser();
    const sweep = foldedSweep(36, 80);
    const out = new Float32Array(36 * 80);
    const result = dealiaser.dealias(sweep, out);
    assert.equal(result.velocity, out);
    assert.ok(out.some((v) => Number.isFinite(v)));
    dealiaser.dispose();
  });

  it("reports an open seam for a partial sector", async () => {
    const dealiaser = await createDealiaser();
    const sweep = foldedSweep(180, 100);
    // A 90 degree sector at the native 0.5 degree ray spacing.
    for (let ray = 0; ray < sweep.rows; ray += 1) sweep.azimuth[ray] = ray * 0.5;
    const { stats } = dealiaser.dealias(sweep);
    assert.equal(stats.wraps, false);
    dealiaser.dispose();
  });

  /**
   * Reusing one instance across shapes exercises the reallocation path, and a
   * bigger sweep after a smaller one grows the WebAssembly memory — which
   * detaches every existing view. A stale view would show up as zeros here.
   */
  it("survives shape changes and memory growth", async () => {
    const dealiaser = await createDealiaser();
    for (const [rows, gates] of [[36, 80], [720, 1200], [36, 80], [360, 600]]) {
      const sweep = foldedSweep(rows, gates);
      const { velocity, stats } = dealiaser.dealias(sweep);
      assert.equal(velocity.length, rows * gates);
      assert.equal(stats.gatesTotal, rows * gates);
      assert.ok(
        velocity.some((v) => Number.isFinite(v) && v !== 0),
        `${rows}x${gates} produced no finite output`,
      );
    }
    dealiaser.dispose();
  });

  it("rejects malformed input", async () => {
    const dealiaser = await createDealiaser();
    const sweep = foldedSweep(36, 80);
    const cases = [
      [{ ...sweep, rows: 0 }, "rows must be a positive integer"],
      [{ ...sweep, gates: -1 }, "gates must be a positive integer"],
      [{ ...sweep, rows: 1.5 }, "rows must be a positive integer"],
      [{ ...sweep, velocity: new Float32Array(3) }, "velocity has 3 entries"],
      [{ ...sweep, azimuth: new Float32Array(2) }, "azimuth has 2 entries"],
      [{ ...sweep, nyquist: new Float32Array(2) }, "nyquist has 2 entries"],
      [{ ...sweep, velocity: "nope" }, "velocity must be a Float32Array"],
    ];
    for (const [input, expected] of cases) {
      assert.throws(() => dealiaser.dealias(input), (error) => {
        assert.ok(error instanceof DealiasError, `${expected}: wrong type`);
        assert.match(error.message, new RegExp(expected.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")));
        return true;
      });
    }
    dealiaser.dispose();
  });

  it("refuses to run after dispose", async () => {
    const dealiaser = await createDealiaser();
    dealiaser.dispose();
    assert.throws(
      () => dealiaser.dealias(foldedSweep(36, 80)),
      /disposed/,
    );
  });

  it("rejects a sweep past the gate ceiling without growing memory", async () => {
    const dealiaser = await createDealiaser();
    const before = dealiaser.dealias(foldedSweep(36, 80)).velocity.length;
    assert.throws(
      () =>
        dealiaser.dealias({
          velocity: new Float32Array(0),
          azimuth: new Float32Array(0),
          nyquist: NYQUIST,
          rows: 4096,
          gates: 1025, // 4,198,400 > 2^22
        }),
      /gate ceiling/,
    );
    // Still usable afterwards.
    assert.equal(dealiaser.dealias(foldedSweep(36, 80)).velocity.length, before);
    dealiaser.dispose();
  });

  it("accepts a generic array-like, not just Array and TypedArray", async () => {
    const dealiaser = await createDealiaser();
    const sweep = foldedSweep(36, 80);
    const arrayLike = { length: sweep.rows, ...Array.from(sweep.azimuth) };
    const { velocity } = dealiaser.dealias({ ...sweep, azimuth: arrayLike });
    assert.equal(velocity.length, 36 * 80);
    dealiaser.dispose();
  });

  /**
   * Unlike a fixed-point radar product, this solver returns exact f32: a gate
   * it did not move must come back bit-identical to what was supplied.
   */
  it("returns untouched gates bit-identically", async () => {
    const dealiaser = await createDealiaser();
    const sweep = foldedSweep(36, 80);
    const { velocity } = dealiaser.dealias(sweep);
    let untouched = 0;
    for (let i = 0; i < sweep.velocity.length; i += 1) {
      const before = sweep.velocity[i];
      const after = velocity[i];
      if (!Number.isFinite(before) || !Number.isFinite(after)) continue;
      if (before === after) {
        untouched += 1;
        continue;
      }
      // Anything that did move must have moved by whole Nyquist intervals.
      const folds = (after - before) / (2 * NYQUIST);
      assert.ok(
        Math.abs(folds - Math.round(folds)) < 1e-3,
        `${before} -> ${after} is not a whole number of folds`,
      );
    }
    assert.ok(untouched > 0, "no gate was left untouched");
    dealiaser.dispose();
  });

  it("accepts plain arrays as well as typed arrays", async () => {
    const dealiaser = await createDealiaser();
    const sweep = foldedSweep(36, 80);
    const { velocity } = dealiaser.dealias({
      ...sweep,
      velocity: Array.from(sweep.velocity),
      azimuth: Array.from(sweep.azimuth),
    });
    assert.equal(velocity.length, 36 * 80);
    dealiaser.dispose();
  });
});

describe("dealiasRift", () => {
  it("returns folds, confidence, reasons, and versioned stats", async () => {
    const dealiaser = await createDealiaser();
    assert.equal(RIFT_API_VERSION, 1);
    assert.equal(RIFT_REASONS.FUSION_ACCEPTED, 128);
    assert.equal(RIFT_REASONS.NYQUIST_TRANSITION, 4096);
    const rows = 16;
    const gates = 64;
    const total = rows * gates;
    const input = {
      velocity: new Float32Array(total).fill(5),
      azimuth: Float32Array.from(
        { length: rows },
        (_, row) => (row * 360) / rows,
      ),
      nyquist: NYQUIST,
      rows,
      gates,
    };
    const result = dealiaser.dealiasRift({
      ...input,
      rift: { automaticSingleSweep: false },
    });
    assert.ok(result.velocity instanceof Float32Array);
    assert.ok(result.folds instanceof Int8Array);
    assert.ok(result.confidence instanceof Uint8Array);
    assert.ok(result.reasons instanceof Uint16Array);
    assert.equal(result.velocity.length, total);
    assert.equal(result.folds.length, total);
    assert.equal(result.confidence.length, total);
    assert.equal(result.reasons.length, total);
    assert.ok(result.folds.every((fold) => fold === 0));
    assert.ok(result.confidence.every((value) => value === 0));
    assert.ok(result.reasons.every((value) => value === 0));
    assert.equal(result.stats.gatesTotal, total);
    assert.equal(result.stats.gatesRefined, 0);
    dealiaser.dispose();
  });

  it("accepts flat caller context and a caller-owned velocity output", async () => {
    const dealiaser = await createDealiaser();
    const sweep = foldedSweep(36, 80);
    const total = sweep.rows * sweep.gates;
    const reference = new Float32Array(total);
    const quality = new Uint8Array(total).fill(220);
    const baseline = dealiaser.dealias(sweep).velocity;
    reference.set(baseline);
    const out = new Float32Array(total);
    const result = dealiaser.dealiasRift(
      {
        ...sweep,
        context: {
          references: [{ kind: "caller", velocity: reference, quality }],
          reflectivity: new Float32Array(total).fill(40),
        },
        rift: {
          maxAbsFold: 4,
          minConfidence: 160,
          automaticSingleSweep: false,
        },
      },
      out,
    );
    assert.equal(result.velocity, out);
    assert.equal(result.stats.gatesTotal, total);
    assert.ok(Number.isInteger(result.stats.reasonFlags));
    dealiaser.dispose();
  });

  it("reports an automatic Nyquist-transition abstention", async () => {
    const dealiaser = await createDealiaser();
    const sweep = foldedSweep(16, 32);
    const nyquist = new Float32Array(sweep.rows).fill(NYQUIST);
    nyquist[7] += 0.001;
    const result = dealiaser.dealiasRift({
      ...sweep,
      nyquist,
      rift: { firstGateMeters: 0, gateSpacingMeters: 250 },
    });
    const expected =
      RIFT_REASONS.NYQUIST_TRANSITION | RIFT_REASONS.ABSTAINED;
    for (let index = 0; index < result.reasons.length; index += 1) {
      assert.equal(
        result.reasons[index],
        Number.isFinite(sweep.velocity[index]) ? expected : 0,
      );
    }
    assert.equal(result.stats.abstainFlags & expected, expected);
    assert.equal(result.stats.gatesRefined, 0);
    dealiaser.dispose();
  });

  it("validates references and safety budgets before allocating", async () => {
    const dealiaser = await createDealiaser();
    const sweep = foldedSweep(16, 32);
    const total = sweep.rows * sweep.gates;
    assert.throws(
      () =>
        dealiaser.dealiasRift({
          ...sweep,
          context: {
            references: [
              { kind: "future", velocity: new Float32Array(total) },
            ],
          },
        }),
      /kind must be caller, temporal, vertical, or environmental/,
    );
    assert.throws(
      () =>
        dealiaser.dealiasRift({
          ...sweep,
          context: {
            references: [
              { kind: "temporal", velocity: new Float32Array(3) },
            ],
          },
        }),
      /velocity has 3 entries/,
    );
    assert.throws(
      () => dealiaser.dealiasRift({ ...sweep, rift: { maxAbsFold: 9 } }),
      /rift\.maxAbsFold/,
    );
    assert.throws(
      () => dealiaser.dealiasRift(sweep),
      /firstGateMeters.*gateSpacingMeters/,
    );
    const automatic = dealiaser.dealiasRift({
      ...sweep,
      rift: { firstGateMeters: 0, gateSpacingMeters: 250 },
    });
    assert.equal(automatic.velocity.length, total);
    dealiaser.dispose();
  });
});

describe("createDealiaserPool", () => {
  const pools = [];
  after(async () => {
    await Promise.all(pools.map((pool) => pool.destroy()));
  });

  it("produces the same bytes as the single-threaded path", async () => {
    const pool = await createDealiaserPool({ size: 2 });
    pools.push(pool);
    const dealiaser = await createDealiaser();
    const sweep = foldedSweep(72, 150);
    const expected = dealiaser.dealias(sweep).velocity;
    const actual = await pool.dealias(sweep);
    assert.deepEqual(
      new Uint32Array(actual.velocity.buffer),
      new Uint32Array(expected.buffer),
    );
    assert.equal(actual.stats.wraps, true);
    dealiaser.dispose();
  });

  it("runs more tilts than it has workers", async () => {
    const pool = await createDealiaserPool({ size: 2 });
    pools.push(pool);
    const sweeps = Array.from({ length: 6 }, (_, index) =>
      foldedSweep(36 + index, 80),
    );
    const results = await Promise.all(sweeps.map((sweep) => pool.dealias(sweep)));
    assert.equal(results.length, 6);
    results.forEach((result, index) => {
      assert.equal(result.velocity.length, (36 + index) * 80);
      assert.ok(result.stats.gatesModified > 0);
    });
    assert.equal(pool.pending, 0);
  });

  it("returns RIFT diagnostics through a worker", async () => {
    const pool = await createDealiaserPool({ size: 1 });
    pools.push(pool);
    const sweep = foldedSweep(16, 64);
    const result = await pool.dealiasRift({
      ...sweep,
      rift: { automaticSingleSweep: false },
    });
    assert.ok(result.folds instanceof Int8Array);
    assert.ok(result.confidence instanceof Uint8Array);
    assert.ok(result.reasons instanceof Uint16Array);
    assert.equal(result.folds.length, sweep.rows * sweep.gates);
    assert.equal(result.stats.gatesTotal, sweep.rows * sweep.gates);
  });

  it("transfers input buffers when asked, detaching the caller's arrays", async () => {
    const pool = await createDealiaserPool({ size: 1 });
    pools.push(pool);
    const sweep = foldedSweep(36, 80);
    const { velocity } = await pool.dealias(sweep, { transfer: true });
    assert.equal(velocity.length, 36 * 80);
    // A transferred buffer is detached on this side.
    assert.equal(sweep.velocity.length, 0);
  });

  it("surfaces solver errors as rejections", async () => {
    const pool = await createDealiaserPool({ size: 1 });
    pools.push(pool);
    await assert.rejects(
      () => pool.dealias({ ...foldedSweep(36, 80), rows: 0 }),
      /rows must be a positive integer/,
    );
  });

  it("rejects work after destroy, and destroy is idempotent", async () => {
    const pool = await createDealiaserPool({ size: 1 });
    await pool.destroy();
    await pool.destroy();
    await assert.rejects(() => pool.dealias(foldedSweep(36, 80)), /destroyed/);
    assert.equal(pool.size, 0);
  });

  /**
   * An unclonable input used to strand the pending entry and silently lose the
   * worker; it must reject that one job and leave the pool healthy.
   */
  it("survives an input that cannot be sent to a worker", async () => {
    const pool = await createDealiaserPool({ size: 1 });
    pools.push(pool);
    const sweep = foldedSweep(36, 80);
    await assert.rejects(
      () => pool.dealias({ ...sweep, velocity: new Proxy({ length: 2880 }, {}) }),
      /could not send tilt to worker|must be a Float32Array|entries/,
    );
    const after = await pool.dealias(sweep);
    assert.equal(after.velocity.length, 36 * 80);
    assert.equal(pool.size, 1);
  });
});
