//! C-ABI surface over [`solver`], built for `wasm32-unknown-unknown` (and
//! usable as a plain shared library).
//!
//! Everything crosses the boundary as flat arrays of `f32` in linear memory, so
//! a host needs no `wasm-bindgen` glue and no generated JavaScript:
//!
//! ```text
//! bw_abi_version() -> u32
//! bw_alloc(len) -> ptr            // 16-byte aligned, or null
//! bw_free(ptr, len)
//! bw_dealias(vel, azim, nyq, rows, gates, out, stats) -> i32
//! ```
//!
//! `vel` and `out` are `rows * gates` floats in **row-major ray order** (ray
//! 0's gates first). `azim` and `nyq` are `rows` floats. A non-finite velocity
//! means "no data" and is passed through untouched; a non-finite or
//! non-positive Nyquist means that ray's Nyquist is unknown, and the solver
//! falls back to the sweep median.
//!
//! Return codes are [`BW_OK`] and the negative `BW_ERR_*` constants.

use std::alloc::Layout;

pub mod solver;

/// Bumped on any breaking change to the exported function signatures or to the
/// [`BwStats`] layout. Hosts should refuse a module whose value they don't know.
pub const BW_ABI_VERSION: u32 = 1;

/// Alignment every [`bw_alloc`] block is handed out at. Comfortably above the
/// 4 bytes an `f32` view needs, so a host can safely place `Float32Array`,
/// `Uint32Array`, or `Float64Array` views on any returned pointer.
const BW_ALIGN: usize = 16;

/// Upper bound on `rows * gates`.
///
/// A NEXRAD super-resolution velocity sweep is ~0.86 M gates (720 x 1192), and
/// the widest realistic sweep of any kind is ~1.3 M. This allows ~4.9x the
/// former, so no plausible radar data is rejected, while bounding the damage a
/// corrupt length can do: solver memory scales with the number of *regions*,
/// which on pathological (non-radar) input approaches one per gate at roughly
/// 185 bytes each. A larger ceiling would permit a multi-gigabyte allocation —
/// on wasm32, an unrecoverable abort rather than an error return.
const BW_MAX_GATES: usize = 1 << 22;

/// Success.
pub const BW_OK: i32 = 0;
/// A required pointer was null.
pub const BW_ERR_NULL: i32 = -1;
/// `rows`/`gates` were zero, overflowed, or exceeded the gate ceiling.
pub const BW_ERR_DIMS: i32 = -2;
/// A pointer was not 4-byte aligned, so it cannot be read as `f32`.
pub const BW_ERR_ALIGN: i32 = -3;

/// Per-call diagnostics, written through the optional `stats` out-pointer.
///
/// `#[repr(C)]` with five `u32`s: 20 bytes, no padding, so a host can read it
/// as a `Uint32Array` of length 5.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BwStats {
    /// `rows * gates`.
    pub gates_total: u32,
    /// Gates that carried a finite velocity on input.
    pub gates_finite: u32,
    /// Gates the solver moved by at least one Nyquist interval.
    pub gates_modified: u32,
    /// Largest `|fold|` applied anywhere on the sweep.
    pub max_abs_fold: u32,
    /// `1` when the ray order closed a full sweep, so the seam between the last
    /// and first ray was available as an adjacency; `0` for a partial sector,
    /// which is solved without that edge. A caller streaming sector chunks can
    /// watch this to know whether it is handing over whole sweeps.
    pub wraps: u32,
}

/// The ABI version this module was built with.
#[unsafe(no_mangle)]
pub extern "C" fn bw_abi_version() -> u32 {
    BW_ABI_VERSION
}

/// Allocate `len` bytes, aligned to [`BW_ALIGN`]. Returns null for `len == 0`
/// or on allocation failure.
///
/// The caller owns the block and must return it to [`bw_free`] with the same
/// `len`.
#[unsafe(no_mangle)]
pub extern "C" fn bw_alloc(len: usize) -> *mut u8 {
    if len == 0 {
        return std::ptr::null_mut();
    }
    match Layout::from_size_align(len, BW_ALIGN) {
        // SAFETY: `len` is non-zero, so the layout has non-zero size.
        Ok(layout) => unsafe { std::alloc::alloc(layout) },
        Err(_) => std::ptr::null_mut(),
    }
}

/// Release a block from [`bw_alloc`].
///
/// # Safety
/// `ptr` must be null, or a pointer returned by [`bw_alloc`] that has not been
/// freed, and `len` must be the exact length it was allocated with.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bw_free(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    if let Ok(layout) = Layout::from_size_align(len, BW_ALIGN) {
        // SAFETY: the caller guarantees `ptr` came from `bw_alloc` with this
        // same `len`, and `BW_ALIGN` is the alignment it was allocated at.
        unsafe { std::alloc::dealloc(ptr, layout) }
    }
}

/// Dealias one sweep.
///
/// Writes `rows * gates` floats to `out` (non-finite where the input had no
/// data) and, when `stats` is non-null, a [`BwStats`] describing the solve.
///
/// Returns [`BW_OK`], or a negative `BW_ERR_*` code, in which case nothing is
/// written.
///
/// # Safety
/// - `vel` must point to `rows * gates` readable, 4-byte-aligned `f32`s.
/// - `azim` and `nyq` must each point to `rows` readable, aligned `f32`s.
/// - `out` must point to `rows * gates` writable, aligned `f32`s, and must not
///   alias `vel`.
/// - `stats`, if non-null, must point to a writable, 4-byte-aligned [`BwStats`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bw_dealias(
    vel: *const f32,
    azim: *const f32,
    nyq: *const f32,
    rows: usize,
    gates: usize,
    out: *mut f32,
    stats: *mut BwStats,
) -> i32 {
    if vel.is_null() || azim.is_null() || nyq.is_null() || out.is_null() {
        return BW_ERR_NULL;
    }
    if !aligned4(vel) || !aligned4(azim) || !aligned4(nyq) || !aligned4(out) || !aligned4(stats) {
        return BW_ERR_ALIGN;
    }
    let Some(total) = checked_total(rows, gates) else {
        return BW_ERR_DIMS;
    };

    // SAFETY: the caller guarantees these lengths and alignments; both were
    // checked above, and `total` is `rows * gates` without overflow.
    let (vel, azim, nyq) = unsafe {
        (
            std::slice::from_raw_parts(vel, total),
            std::slice::from_raw_parts(azim, rows),
            std::slice::from_raw_parts(nyq, rows),
        )
    };

    // `solver` normalizes nothing about azimuths, so match the convention the
    // seam test expects before handing them over.
    let normalized: Vec<f32> = azim.iter().map(|a| a.rem_euclid(360.0)).collect();
    let solved = solver::dealias_sweep(vel, nyq, rows, gates, &normalized);

    // SAFETY: `out` is valid for `total` writable, aligned floats per the
    // contract, and does not alias `vel`.
    let out = unsafe { std::slice::from_raw_parts_mut(out, total) };
    out.copy_from_slice(&solved);

    if !stats.is_null() {
        let computed = summarize(vel, out, nyq, rows, gates, &normalized);
        // SAFETY: non-null and aligned (checked above), and `BwStats` is a
        // plain `#[repr(C)]` POD.
        unsafe { stats.write(computed) };
    }
    BW_OK
}

fn aligned4<T>(ptr: *const T) -> bool {
    ptr.is_null() || (ptr as usize).is_multiple_of(4)
}

fn checked_total(rows: usize, gates: usize) -> Option<usize> {
    let total = rows.checked_mul(gates)?;
    (total > 0 && total <= BW_MAX_GATES).then_some(total)
}

fn summarize(
    vel: &[f32],
    out: &[f32],
    nyq: &[f32],
    rows: usize,
    gates: usize,
    normalized_azimuths: &[f32],
) -> BwStats {
    let resolved = solver::resolve_nyquist(nyq, rows);
    let mut stats = BwStats {
        gates_total: u32::try_from(vel.len()).unwrap_or(u32::MAX),
        wraps: u32::from(solver::sweep_wraps(normalized_azimuths)),
        ..BwStats::default()
    };

    for (row, &n) in resolved.iter().enumerate().take(rows) {
        let interval = if n.is_finite() && n > 0.0 {
            2.0 * n
        } else {
            f32::NAN
        };
        for gate in 0..gates {
            let index = row * gates + gate;
            let (before, after) = (vel[index], out[index]);
            if !before.is_finite() {
                continue;
            }
            stats.gates_finite += 1;
            if !after.is_finite() || !interval.is_finite() {
                continue;
            }
            let fold = ((after - before) / interval).round().abs();
            if fold >= 1.0 {
                stats.gates_modified += 1;
                stats.max_abs_fold = stats.max_abs_fold.max(fold as u32);
            }
        }
    }
    stats
}

#[cfg(test)]
mod tests {
    use super::*;

    const NYQUIST: f32 = 20.0;

    /// Wrap a true velocity into the +/- Nyquist window the radar would report.
    fn fold(value: f32, nyquist: f32) -> f32 {
        let interval = 2.0 * nyquist;
        (value + nyquist).rem_euclid(interval) - nyquist
    }

    /// A sweep whose true velocity ramps well past Nyquist along each ray, so
    /// the observed field necessarily contains fold discontinuities.
    fn folded_ramp(rows: usize, gates: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut vel = vec![f32::NAN; rows * gates];
        for row in 0..rows {
            for gate in 0..gates {
                let truth = -55.0 + 110.0 * (gate as f32 / gates as f32);
                vel[row * gates + gate] = fold(truth, NYQUIST);
            }
        }
        let azim = (0..rows)
            .map(|row| row as f32 * 360.0 / rows as f32)
            .collect();
        let nyq = vec![NYQUIST; rows];
        (vel, azim, nyq)
    }

    fn run(
        vel: &[f32],
        azim: &[f32],
        nyq: &[f32],
        rows: usize,
        gates: usize,
    ) -> (i32, Vec<f32>, BwStats) {
        let mut out = vec![0.0f32; rows * gates];
        let mut stats = BwStats::default();
        let code = unsafe {
            bw_dealias(
                vel.as_ptr(),
                azim.as_ptr(),
                nyq.as_ptr(),
                rows,
                gates,
                out.as_mut_ptr(),
                &mut stats,
            )
        };
        (code, out, stats)
    }

    /// The property that matters: after unfolding, no two adjacent gates along
    /// a ray jump by more than a Nyquist interval. Returns the largest jump.
    fn max_adjacent_jump(field: &[f32], rows: usize, gates: usize) -> f32 {
        let mut worst = 0.0f32;
        for row in 0..rows {
            for gate in 1..gates {
                let a = field[row * gates + gate - 1];
                let b = field[row * gates + gate];
                if a.is_finite() && b.is_finite() {
                    worst = worst.max((a - b).abs());
                }
            }
        }
        worst
    }

    #[test]
    fn removes_fold_discontinuities() {
        let (rows, gates) = (36, 120);
        let (vel, azim, nyq) = folded_ramp(rows, gates);

        // The test is only meaningful if the input really is folded.
        let raw_jump = max_adjacent_jump(&vel, rows, gates);
        assert!(
            raw_jump > NYQUIST,
            "fixture is not aliased (max jump {raw_jump})"
        );

        let (code, out, stats) = run(&vel, &azim, &nyq, rows, gates);
        assert_eq!(code, BW_OK);
        let jump = max_adjacent_jump(&out, rows, gates);
        assert!(jump < NYQUIST, "left a {jump} m/s jump");
        assert_eq!(stats.gates_total, (rows * gates) as u32);
        assert_eq!(stats.gates_finite, (rows * gates) as u32);
        assert!(stats.gates_modified > 0, "solver changed nothing");
        assert!(stats.max_abs_fold >= 1);
        assert_eq!(stats.wraps, 1, "a full sweep should report a closed seam");
    }

    #[test]
    fn is_deterministic() {
        let (rows, gates) = (36, 120);
        let (vel, azim, nyq) = folded_ramp(rows, gates);
        let (_, first, first_stats) = run(&vel, &azim, &nyq, rows, gates);
        let (_, second, second_stats) = run(&vel, &azim, &nyq, rows, gates);
        assert_eq!(
            first.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            second.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "output is not byte-identical across runs"
        );
        assert_eq!(first_stats, second_stats);
    }

    /// A partial sector must still solve, and must say the seam was missing.
    #[test]
    fn partial_sector_solves_and_reports_open_seam() {
        let (rows, gates) = (36, 120);
        let (vel, _, nyq) = folded_ramp(rows, gates);
        // 2 deg spacing over a 70 deg sector — the ray density a real sector
        // feed has, rather than a handful of rays smeared across the arc.
        let azim: Vec<f32> = (0..rows).map(|row| 100.0 + row as f32 * 2.0).collect();
        let (code, out, stats) = run(&vel, &azim, &nyq, rows, gates);
        assert_eq!(code, BW_OK);
        assert_eq!(stats.wraps, 0);
        assert!(max_adjacent_jump(&out, rows, gates) < NYQUIST);
    }

    /// Pins the assumption behind [`BwStats::wraps`]: ray spacing is estimated
    /// as `360 / rows`, so a sector whose rays are packed much tighter than
    /// that estimate reads as closed. Real sector feeds keep the radar's native
    /// ray spacing and are unaffected.
    #[test]
    fn wraps_heuristic_assumes_rays_span_the_full_circle() {
        let realistic_sector: Vec<f32> = (0..180).map(|r| r as f32 * 0.5).collect();
        assert!(
            !solver::sweep_wraps(&realistic_sector),
            "a 90 deg super-res sector must read as open"
        );

        let full_sweep: Vec<f32> = (0..36).map(|r| r as f32 * 10.0).collect();
        assert!(solver::sweep_wraps(&full_sweep));

        // Documented limitation, asserted so a future change surfaces here.
        let sparse_sector: Vec<f32> = (0..36).map(|r| 100.0 + r as f32 * 0.5).collect();
        assert!(solver::sweep_wraps(&sparse_sector));
    }

    #[test]
    fn no_data_gates_pass_through_as_non_finite() {
        let (rows, gates) = (36, 120);
        let (mut vel, azim, nyq) = folded_ramp(rows, gates);
        for slot in vel.iter_mut().take(gates) {
            *slot = f32::NAN;
        }
        let (code, out, stats) = run(&vel, &azim, &nyq, rows, gates);
        assert_eq!(code, BW_OK);
        assert!(out[..gates].iter().all(|v| !v.is_finite()));
        assert_eq!(stats.gates_finite, ((rows - 1) * gates) as u32);
    }

    /// An all-no-data sweep is a real live-feed case (a tilt with no returns).
    #[test]
    fn all_no_data_sweep_is_not_an_error() {
        let (rows, gates) = (36, 120);
        let vel = vec![f32::NAN; rows * gates];
        let azim: Vec<f32> = (0..rows).map(|r| r as f32 * 10.0).collect();
        let nyq = vec![NYQUIST; rows];
        let (code, out, stats) = run(&vel, &azim, &nyq, rows, gates);
        assert_eq!(code, BW_OK);
        assert!(out.iter().all(|v| !v.is_finite()));
        assert_eq!(stats.gates_finite, 0);
        assert_eq!(stats.gates_modified, 0);
    }

    /// Unknown Nyquist must degrade to an exact pass-through, never a panic.
    #[test]
    fn unusable_nyquist_passes_velocities_through_exactly() {
        let (rows, gates) = (36, 120);
        let (vel, azim, _) = folded_ramp(rows, gates);
        for bad in [f32::NAN, 0.0, -5.0, f32::INFINITY] {
            let nyq = vec![bad; rows];
            let (code, out, stats) = run(&vel, &azim, &nyq, rows, gates);
            assert_eq!(code, BW_OK, "nyquist {bad}");
            assert_eq!(stats.gates_modified, 0);
            assert_eq!(
                vel.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "nyquist {bad} should be an exact pass-through"
            );
        }
    }

    #[test]
    fn extreme_and_non_finite_velocities_do_not_panic() {
        let (rows, gates) = (16, 64);
        let mut vel = vec![0.0f32; rows * gates];
        for (index, slot) in vel.iter_mut().enumerate() {
            *slot = match index % 5 {
                0 => 1e30,
                1 => -1e30,
                2 => f32::INFINITY,
                3 => f32::NAN,
                _ => 3.0,
            };
        }
        let azim: Vec<f32> = (0..rows).map(|r| r as f32 * 22.5).collect();
        let nyq = vec![NYQUIST; rows];
        let (code, _, _) = run(&vel, &azim, &nyq, rows, gates);
        assert_eq!(code, BW_OK);
    }

    /// Fewer than 8 rays is below the seam test's floor, and single-ray or
    /// single-gate sweeps are degenerate shapes a bad feed can produce.
    #[test]
    fn degenerate_shapes_solve_without_panicking() {
        for (rows, gates) in [(1usize, 64usize), (64, 1), (3, 3), (1, 1)] {
            let vel = vec![5.0f32; rows * gates];
            let azim: Vec<f32> = (0..rows).map(|r| r as f32).collect();
            let nyq = vec![NYQUIST; rows];
            let (code, _, stats) = run(&vel, &azim, &nyq, rows, gates);
            assert_eq!(code, BW_OK, "{rows}x{gates}");
            assert_eq!(stats.wraps, 0);
        }
    }

    #[test]
    fn non_finite_azimuths_are_tolerated() {
        let (rows, gates) = (36, 120);
        let (vel, _, nyq) = folded_ramp(rows, gates);
        let azim = vec![f32::NAN; rows];
        let (code, _, stats) = run(&vel, &azim, &nyq, rows, gates);
        assert_eq!(code, BW_OK);
        assert_eq!(stats.wraps, 0);
    }

    /// Azimuths outside 0..360 must behave exactly like their normalized form.
    #[test]
    fn azimuths_are_normalized() {
        let (rows, gates) = (36, 120);
        let (vel, azim, nyq) = folded_ramp(rows, gates);
        let shifted: Vec<f32> = azim.iter().map(|a| a + 720.0).collect();
        let (_, plain, _) = run(&vel, &azim, &nyq, rows, gates);
        let (_, wrapped, _) = run(&vel, &shifted, &nyq, rows, gates);
        assert_eq!(
            plain.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            wrapped.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        );
    }

    #[test]
    fn rejects_bad_dimensions() {
        let vel = [0.0f32; 8];
        let azim = [0.0f32; 8];
        let nyq = [NYQUIST; 8];
        let mut out = [0.0f32; 8];
        for (rows, gates) in [(0usize, 8usize), (8, 0), (0, 0), (usize::MAX, 2)] {
            let code = unsafe {
                bw_dealias(
                    vel.as_ptr(),
                    azim.as_ptr(),
                    nyq.as_ptr(),
                    rows,
                    gates,
                    out.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            assert_eq!(code, BW_ERR_DIMS, "{rows}x{gates}");
        }
    }

    #[test]
    fn rejects_oversized_grids() {
        let vel = [0.0f32; 8];
        let azim = [0.0f32; 8];
        let nyq = [NYQUIST; 8];
        let mut out = [0.0f32; 8];
        let code = unsafe {
            bw_dealias(
                vel.as_ptr(),
                azim.as_ptr(),
                nyq.as_ptr(),
                BW_MAX_GATES,
                2,
                out.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        assert_eq!(code, BW_ERR_DIMS);
    }

    #[test]
    fn rejects_null_pointers() {
        let azim = [0.0f32; 4];
        let nyq = [NYQUIST; 4];
        let mut out = [0.0f32; 4];
        let code = unsafe {
            bw_dealias(
                std::ptr::null(),
                azim.as_ptr(),
                nyq.as_ptr(),
                1,
                4,
                out.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        assert_eq!(code, BW_ERR_NULL);
    }

    #[test]
    fn stats_pointer_is_optional() {
        let (rows, gates) = (16, 64);
        let (vel, azim, nyq) = folded_ramp(rows, gates);
        let mut out = vec![0.0f32; rows * gates];
        let code = unsafe {
            bw_dealias(
                vel.as_ptr(),
                azim.as_ptr(),
                nyq.as_ptr(),
                rows,
                gates,
                out.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        assert_eq!(code, BW_OK);
    }

    #[test]
    fn alloc_round_trips_and_is_aligned() {
        let ptr = bw_alloc(1024);
        assert!(!ptr.is_null());
        assert!((ptr as usize).is_multiple_of(BW_ALIGN));
        unsafe { bw_free(ptr, 1024) };

        assert!(bw_alloc(0).is_null());
        // Freeing null or a zero length must be a no-op, not a crash.
        unsafe { bw_free(std::ptr::null_mut(), 16) };
    }

    #[test]
    fn abi_version_is_exported() {
        assert_eq!(bw_abi_version(), BW_ABI_VERSION);
    }
}
