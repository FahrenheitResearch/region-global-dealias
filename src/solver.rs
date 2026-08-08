//! Region-based velocity dealiasing for a single radar sweep.
//!
//! # Attribution and licence
//!
//! A Rust port of Py-ART's `dealias_region_based` per-sweep core
//! (<https://github.com/ARM-DOE/pyart>, `pyart/correct/region_dealias.py`).
//! Copyright (c) 2013, UChicago Argonne, LLC. All rights reserved.
//! Licensed BSD-3-Clause, which applies to this file in addition to this
//! project's own MIT or Apache-2.0 terms. The verbatim upstream notice -
//! including the U.S. DOE government-rights preamble and its warranty
//! disclaimer - is kept at `PYART-LICENSE.txt`; see also
//! `THIRD-PARTY-NOTICES.md`.
//!
//! **This is modified software and must not be confused with the Py-ART
//! distributed by ANL.** It is a partial translation of one solver, and it is
//! altered:
//!
//! - [`MAX_EXTRA_INTERVALS`] bounds an interval count that Python's
//!   arbitrary-precision integers do not need to bound.
//! - The merge loop selects the strongest edge with a lazy-deletion max-heap
//!   and tracks shared neighbours with an epoch counter, rather than rescanning
//!   the edge list and clearing an array on every merge. Both were quadratic in
//!   the region count. Selection is unchanged - verified edge-for-edge against
//!   the original on 86 real sweeps.
//!
//! Neither UChicago Argonne, LLC, Argonne National Laboratory, the U.S.
//! Government, nor the Py-ART contributors endorse this port. Cite Helmus &
//! Collis 2016, *J. Open Res. Softw.* 4(1) e25,
//! <https://doi.org/10.5334/jors.119>.
//!
//! # Model
//!
//! Everything here works on flat, row-major arrays - `rows * gates` velocities
//! in ray order - so the crate has no dependencies and no notion of a radar
//! file format. A non-finite velocity means "no data".

use std::cmp::Reverse;
use std::collections::BinaryHeap;

const INTERVAL_SPLITS: usize = 3;
const SKIP_BETWEEN_RAYS: usize = 100;
const SKIP_ALONG_RAY: usize = 100;
/// Bound on the extra velocity intervals [`interval_limits`] will add per side
/// for data outside ±Nyquist. See the comment at its use site: this only ever
/// engages on non-physical input, and keeps `count` far from `i32` overflow.
const MAX_EXTRA_INTERVALS: i32 = 512;

/// Whether ray order closes a full 360 degree sweep, so the last ray is
/// azimuthally adjacent to the first. True for any normal full PPI.
///
/// Ray spacing is estimated as `360 / rows`, so this assumes the rays span the
/// circle. A real sector at native ray spacing is classified correctly (a
/// 90 degree sweep at 0.5 degree spacing is 180 rays and reads as open), but a
/// synthetic sweep with a handful of rays crammed into a narrow arc can read as
/// closed.
pub fn sweep_wraps(azimuths: &[f32]) -> bool {
    let rows = azimuths.len();
    if rows < 8 {
        return false;
    }
    let (Some(first), Some(last)) = (azimuths.first(), azimuths.last()) else {
        return false;
    };
    if !first.is_finite() || !last.is_finite() {
        return false;
    }
    let gap = (first - last)
        .rem_euclid(360.0)
        .min((last - first).rem_euclid(360.0));
    let typical = 360.0 / rows as f32;
    gap <= 3.0 * typical
}

/// Median of the usable per-ray Nyquist velocities, or `None` when no ray
/// carries one. Used to fill in rays whose own value is missing.
pub fn median_nyquist(nyq: &[f32]) -> Option<f32> {
    let mut values: Vec<f32> = nyq
        .iter()
        .copied()
        .filter(|value| value.is_finite() && *value > 0.0)
        .collect();
    if values.is_empty() {
        return None;
    }
    values.sort_by(f32::total_cmp);
    Some(values[values.len() / 2])
}

/// Per-ray Nyquist with the sweep median substituted wherever a ray's own value
/// is missing or non-physical. Rays left `NaN` (no usable value anywhere on the
/// sweep) pass through the solver unfolded.
pub fn resolve_nyquist(nyq: &[f32], rows: usize) -> Vec<f32> {
    let fallback = median_nyquist(nyq);
    (0..rows)
        .map(|row| {
            nyq.get(row)
                .copied()
                .filter(|value| value.is_finite() && *value > 0.0)
                .or(fallback)
                .unwrap_or(f32::NAN)
        })
        .collect()
}

/// Unfold one sweep, returning the velocity field with folds applied.
///
/// `observed` is `rows * gates` velocities in row-major ray order, `nyq` and
/// `azimuths` are one value per ray. Non-finite velocities pass through
/// untouched. Unlike the fold integers, the returned velocities are exact
/// `f32` - no fixed-point quantization is applied.
pub fn dealias_sweep(
    observed: &[f32],
    nyq: &[f32],
    rows: usize,
    gates: usize,
    azimuths: &[f32],
) -> Vec<f32> {
    let resolved = resolve_nyquist(nyq, rows);
    let folds = region_folds(observed, &resolved, rows, gates, sweep_wraps(azimuths));
    let mut out = vec![f32::NAN; observed.len()];
    for row in 0..rows {
        let n = resolved.get(row).copied().unwrap_or(f32::NAN);
        for gate in 0..gates {
            let index = row * gates + gate;
            let Some(&value) = observed.get(index) else {
                continue;
            };
            if !value.is_finite() {
                continue;
            }
            out[index] = if n.is_finite() && n > 0.0 {
                value + 2.0 * n * folds[index] as f32
            } else {
                value
            };
        }
    }
    out
}

/// TEMPORARY profiling hook — phase timings in milliseconds:
/// [interval_limits, find_regions, edge_sum_and_count, merge_loop].
#[doc(hidden)]
pub fn __profile_phases(
    observed: &[f32],
    nyq: &[f32],
    rows: usize,
    gates: usize,
    wraps: bool,
) -> ([f64; 4], usize, usize) {
    use std::time::Instant;
    let nvel = sweep_nyquist(nyq).unwrap();
    let nyquist_interval = 2.0 * nvel;

    let t = Instant::now();
    let limits = interval_limits(nvel, observed);
    let t_limits = t.elapsed().as_secs_f64() * 1000.0;

    let t = Instant::now();
    let (labels, region_sizes) = find_regions(observed, rows, gates, &limits);
    let t_regions = t.elapsed().as_secs_f64() * 1000.0;
    let nfeatures = region_sizes.len().saturating_sub(1);

    let t = Instant::now();
    let edges = edge_sum_and_count(&labels, observed, rows, gates, wraps, nyquist_interval);
    let t_edges = t.elapsed().as_secs_f64() * 1000.0;
    let nedges = edges.len();

    let t = Instant::now();
    let mut regions = RegionTracker::new(region_sizes);
    let mut edge_tracker = EdgeTracker::new(edges, nfeatures + 1);
    while let Some((node1, node2, diff, edge_number)) = edge_tracker.pop_edge() {
        let mut rdiff = round_ties_even_to_i32(diff);
        let node1_size = regions.get_node_size(node1);
        let node2_size = regions.get_node_size(node2);
        let (base_node, merge_node) = if node1_size > node2_size {
            (node1, node2)
        } else {
            rdiff = -rdiff;
            (node2, node1)
        };
        if rdiff != 0 {
            regions.unwrap_node(merge_node, rdiff);
            edge_tracker.unwrap_node(merge_node, rdiff);
        }
        regions.merge_nodes(base_node, merge_node);
        edge_tracker.merge_nodes(base_node, merge_node, edge_number);
    }
    let t_merge = t.elapsed().as_secs_f64() * 1000.0;

    ([t_limits, t_regions, t_edges, t_merge], nfeatures, nedges)
}

/// Integer Nyquist fold per gate (0 where unknown or no data).
///
/// `nyq` must already be resolved per ray (see [`resolve_nyquist`]).
pub fn region_folds(
    observed: &[f32],
    nyq: &[f32],
    rows: usize,
    gates: usize,
    wraps: bool,
) -> Vec<i32> {
    let total = rows.saturating_mul(gates);
    let mut folds = vec![0i32; total];
    if rows == 0 || gates == 0 || observed.len() != total {
        return folds;
    }

    let nvel = sweep_nyquist(nyq).unwrap_or(f32::NAN);
    if !nvel.is_finite() || nvel <= 0.0 {
        return folds;
    }
    let nyquist_interval = 2.0 * nvel;
    let limits = interval_limits(nvel, observed);
    let (labels, region_sizes) = find_regions(observed, rows, gates, &limits);
    let nfeatures = region_sizes.len().saturating_sub(1);
    if nfeatures < 2 {
        return folds;
    }

    let edges = edge_sum_and_count(&labels, observed, rows, gates, wraps, nyquist_interval);
    if edges.is_empty() {
        return folds;
    }

    let mut regions = RegionTracker::new(region_sizes);
    let mut edge_tracker = EdgeTracker::new(edges, nfeatures + 1);
    while let Some((node1, node2, diff, edge_number)) = edge_tracker.pop_edge() {
        let mut rdiff = round_ties_even_to_i32(diff);
        let node1_size = regions.get_node_size(node1);
        let node2_size = regions.get_node_size(node2);
        let (base_node, merge_node) = if node1_size > node2_size {
            (node1, node2)
        } else {
            rdiff = -rdiff;
            (node2, node1)
        };
        if rdiff != 0 {
            regions.unwrap_node(merge_node, rdiff);
            edge_tracker.unwrap_node(merge_node, rdiff);
        }
        regions.merge_nodes(base_node, merge_node);
        edge_tracker.merge_nodes(base_node, merge_node, edge_number);
    }

    let gates_dealiased: u64 = regions
        .node_size
        .iter()
        .skip(1)
        .map(|&value| value as u64)
        .sum();
    if gates_dealiased > 0 {
        let total_folds: i64 = regions
            .original_region_sizes
            .iter()
            .enumerate()
            .skip(1)
            .map(|(region, &size)| size as i64 * regions.unwrap_number[region] as i64)
            .sum();
        let sweep_offset = round_ties_even_to_i32(total_folds as f64 / gates_dealiased as f64);
        if sweep_offset != 0 {
            for unwrap in &mut regions.unwrap_number {
                *unwrap -= sweep_offset;
            }
        }
    }

    for idx in 0..total {
        let label = labels[idx] as usize;
        if label != 0 {
            folds[idx] = regions.unwrap_number[label];
        }
    }
    folds
}

fn sweep_nyquist(nyq: &[f32]) -> Option<f32> {
    nyq.iter()
        .copied()
        .find(|value| value.is_finite() && *value > 0.0)
}

fn interval_limits(nyquist: f32, observed: &[f32]) -> Vec<f32> {
    let interval = (2.0 * nyquist) / INTERVAL_SPLITS as f32;
    let mut add_start = 0i32;
    let mut add_end = 0i32;
    let mut min_value = f32::INFINITY;
    let mut max_value = f32::NEG_INFINITY;
    let mut any = false;
    for value in observed.iter().copied().filter(|value| value.is_finite()) {
        any = true;
        min_value = min_value.min(value);
        max_value = max_value.max(value);
    }
    if any && (max_value > nyquist || min_value < -nyquist) {
        // Py-ART computes both bounds inside this one combined condition (so a
        // sweep aliased on only one side still evaluates the other, possibly
        // negative, term) — matched deliberately for bit-parity.
        //
        // Unlike Python's arbitrary-precision `int`, these casts are i32, and
        // the sum below overflows for absurd inputs (a corrupt feed carrying
        // 1e30 m/s saturates both terms at i32::MAX). Clamp instead: MAX_EXTRA
        // admits ~170 folds per side at the default 3 splits, versus the ±5 the
        // region engines cap folds at, so no physically meaningful sweep is
        // affected and the limit vector stays a small allocation.
        add_start = clamp_extra_intervals(((max_value - nyquist) / interval).ceil());
        add_end = clamp_extra_intervals((-(min_value + nyquist) / interval).ceil());
    }
    let start = -nyquist - add_start as f32 * interval;
    let end = nyquist + add_end as f32 * interval;
    let count = INTERVAL_SPLITS as i32 + 1 + add_start + add_end;
    if count <= 1 {
        return vec![start, end];
    }
    (0..count)
        .map(|i| start + (end - start) * i as f32 / (count - 1) as f32)
        .collect()
}

/// A `ceil`ed extra-interval count, bounded so `count` cannot overflow.
///
/// Rust's float-to-int casts saturate rather than wrap, so ±inf land on
/// `i32::{MAX,MIN}` and NaN lands on 0 before the clamp bounds them.
fn clamp_extra_intervals(value: f32) -> i32 {
    (value as i32).clamp(-MAX_EXTRA_INTERVALS, MAX_EXTRA_INTERVALS)
}

fn find_regions(
    observed: &[f32],
    rows: usize,
    gates: usize,
    limits: &[f32],
) -> (Vec<i32>, Vec<u32>) {
    let mut labels = vec![0i32; rows * gates];
    let mut region_sizes = vec![0u32];
    let mut next_label = 1i32;
    let mut stack = Vec::new();

    for pair in limits.windows(2) {
        let lmin = pair[0];
        let lmax = pair[1];
        for row in 0..rows {
            for gate in 0..gates {
                let idx = row * gates + gate;
                if labels[idx] != 0 || !in_interval(observed[idx], lmin, lmax) {
                    continue;
                }
                let label = next_label;
                next_label += 1;
                region_sizes.push(0);
                labels[idx] = label;
                stack.push((row, gate));
                while let Some((r, g)) = stack.pop() {
                    region_sizes[label as usize] += 1;
                    if r > 0 {
                        try_label_neighbor(
                            observed,
                            &mut labels,
                            rows,
                            gates,
                            r - 1,
                            g,
                            lmin,
                            lmax,
                            label,
                            &mut stack,
                        );
                    }
                    if r + 1 < rows {
                        try_label_neighbor(
                            observed,
                            &mut labels,
                            rows,
                            gates,
                            r + 1,
                            g,
                            lmin,
                            lmax,
                            label,
                            &mut stack,
                        );
                    }
                    if g > 0 {
                        try_label_neighbor(
                            observed,
                            &mut labels,
                            rows,
                            gates,
                            r,
                            g - 1,
                            lmin,
                            lmax,
                            label,
                            &mut stack,
                        );
                    }
                    if g + 1 < gates {
                        try_label_neighbor(
                            observed,
                            &mut labels,
                            rows,
                            gates,
                            r,
                            g + 1,
                            lmin,
                            lmax,
                            label,
                            &mut stack,
                        );
                    }
                }
            }
        }
    }
    (labels, region_sizes)
}

fn in_interval(value: f32, lmin: f32, lmax: f32) -> bool {
    value.is_finite() && lmin <= value && value < lmax
}

#[allow(clippy::too_many_arguments)]
fn try_label_neighbor(
    observed: &[f32],
    labels: &mut [i32],
    rows: usize,
    gates: usize,
    row: usize,
    gate: usize,
    lmin: f32,
    lmax: f32,
    label: i32,
    stack: &mut Vec<(usize, usize)>,
) {
    let idx = row * gates + gate;
    if labels[idx] == 0 && in_interval(observed[idx], lmin, lmax) {
        debug_assert!(row < rows && gate < gates);
        labels[idx] = label;
        stack.push((row, gate));
    }
}

#[derive(Clone, Copy, Default)]
struct EdgeAccum {
    count: u32,
    vel_sum: f64,
    nvel_sum: f64,
}

/// Accumulator keyed on a packed `(label, neighbour)` pair.
///
/// This is the hottest structure in the solver — up to four lookups for every
/// gate on the sweep, so millions per tilt. An ordered map spends
/// ~log2(regions) tuple comparisons on each one; this is one multiply and a
/// short linear probe.
///
/// Iteration order differs from an ordered map's, which is fine: the only
/// consumer drains it and sorts by `(neighbour, label)`, and those keys are
/// unique, so the sort is a total order and the result is identical either way.
struct EdgeMap {
    /// `0` marks an empty slot. Real keys pack two labels that are both >= 1,
    /// so a real key can never be zero.
    keys: Vec<u64>,
    vals: Vec<EdgeAccum>,
    mask: usize,
    len: usize,
}

impl EdgeMap {
    fn with_capacity(slots: usize) -> Self {
        let n = slots.next_power_of_two().max(1024);
        Self {
            keys: vec![0; n],
            vals: vec![EdgeAccum::default(); n],
            mask: n - 1,
            len: 0,
        }
    }

    #[inline(always)]
    fn pack(label: i32, neighbor: i32) -> u64 {
        ((label as u32 as u64) << 32) | (neighbor as u32 as u64)
    }

    /// Fibonacci hashing: multiply by the golden-ratio constant and take the
    /// high bits, which mixes both packed halves into the slot index.
    #[inline(always)]
    fn slot(&self, key: u64) -> usize {
        (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as usize & self.mask
    }

    #[inline]
    fn entry(&mut self, key: u64) -> &mut EdgeAccum {
        // Keep the load factor under 70%; linear probing degrades sharply above.
        if (self.len + 1) * 10 >= self.keys.len() * 7 {
            self.grow();
        }
        let mut i = self.slot(key);
        loop {
            let existing = self.keys[i];
            if existing == key {
                return &mut self.vals[i];
            }
            if existing == 0 {
                self.keys[i] = key;
                self.len += 1;
                return &mut self.vals[i];
            }
            i = (i + 1) & self.mask;
        }
    }

    fn grow(&mut self) {
        let n = self.keys.len() * 2;
        let old_keys = std::mem::replace(&mut self.keys, vec![0; n]);
        let old_vals = std::mem::replace(&mut self.vals, vec![EdgeAccum::default(); n]);
        self.mask = n - 1;
        for (key, val) in old_keys.into_iter().zip(old_vals) {
            if key == 0 {
                continue;
            }
            let mut i = self.slot(key);
            while self.keys[i] != 0 {
                i = (i + 1) & self.mask;
            }
            self.keys[i] = key;
            self.vals[i] = val;
        }
    }

    /// Occupied entries as `((label, neighbour), accum)`, in unspecified order.
    fn into_entries(self) -> Vec<((i32, i32), EdgeAccum)> {
        let mut out = Vec::with_capacity(self.len);
        for (key, val) in self.keys.into_iter().zip(self.vals) {
            if key == 0 {
                continue;
            }
            out.push((((key >> 32) as u32 as i32, key as u32 as i32), val));
        }
        out
    }
}

#[derive(Clone)]
struct EdgeState {
    alpha: usize,
    beta: usize,
    sum_diff: f64,
    weight: i32,
}

fn edge_sum_and_count(
    labels: &[i32],
    observed: &[f32],
    rows: usize,
    gates: usize,
    wraps: bool,
    nyquist_interval: f32,
) -> Vec<EdgeState> {
    // Sized for a busy sweep; grows if a pathological field needs more.
    let mut acc = EdgeMap::with_capacity(1 << 16);
    for row in 0..rows {
        for gate in 0..gates {
            let idx = row * gates + gate;
            let label = labels[idx];
            if label == 0 {
                continue;
            }
            let vel = observed[idx];

            if let Some(nrow) = scan_row_gap(labels, rows, gates, row, gate, -1, wraps) {
                add_directed_edge(
                    &mut acc,
                    label,
                    labels[nrow * gates + gate],
                    vel,
                    observed[nrow * gates + gate],
                );
            }
            if let Some(nrow) = scan_row_gap(labels, rows, gates, row, gate, 1, wraps) {
                add_directed_edge(
                    &mut acc,
                    label,
                    labels[nrow * gates + gate],
                    vel,
                    observed[nrow * gates + gate],
                );
            }
            if let Some(ngate) = scan_gate_gap(labels, rows, gates, row, gate, -1) {
                add_directed_edge(
                    &mut acc,
                    label,
                    labels[row * gates + ngate],
                    vel,
                    observed[row * gates + ngate],
                );
            }
            if let Some(ngate) = scan_gate_gap(labels, rows, gates, row, gate, 1) {
                add_directed_edge(
                    &mut acc,
                    label,
                    labels[row * gates + ngate],
                    vel,
                    observed[row * gates + ngate],
                );
            }
        }
    }

    // Restores a deterministic order regardless of how the map laid entries
    // out. The keys are unique, so this is a total order.
    let mut entries = acc.into_entries();
    entries.sort_unstable_by_key(|((label, neighbor), _)| (*neighbor, *label));

    let mut edges = Vec::new();
    for ((label, neighbor), edge) in entries {
        if label < neighbor || edge.count == 0 {
            continue;
        }
        edges.push(EdgeState {
            alpha: label as usize,
            beta: neighbor as usize,
            sum_diff: (edge.vel_sum - edge.nvel_sum) / f64::from(nyquist_interval),
            weight: edge.count as i32,
        });
    }
    edges
}

#[inline]
fn add_directed_edge(acc: &mut EdgeMap, label: i32, neighbor: i32, vel: f32, nvel: f32) {
    if neighbor == label || neighbor == 0 {
        return;
    }
    let entry = acc.entry(EdgeMap::pack(label, neighbor));
    entry.count += 1;
    entry.vel_sum += f64::from(vel);
    entry.nvel_sum += f64::from(nvel);
}

fn scan_row_gap(
    labels: &[i32],
    rows: usize,
    gates: usize,
    row: usize,
    gate: usize,
    step: isize,
    wraps: bool,
) -> Option<usize> {
    let mut check = row as isize + step;
    if check < 0 {
        if wraps {
            check = rows as isize - 1;
        } else {
            return None;
        }
    } else if check == rows as isize {
        if wraps {
            check = 0;
        } else {
            return None;
        }
    }
    if labels[check as usize * gates + gate] != 0 {
        return Some(check as usize);
    }
    for _ in 0..SKIP_BETWEEN_RAYS {
        check += step;
        if check < 0 {
            if wraps {
                check = rows as isize - 1;
            } else {
                break;
            }
        } else if check == rows as isize {
            if wraps {
                check = 0;
            } else {
                break;
            }
        }
        if labels[check as usize * gates + gate] != 0 {
            return Some(check as usize);
        }
    }
    None
}

fn scan_gate_gap(
    labels: &[i32],
    _rows: usize,
    gates: usize,
    row: usize,
    gate: usize,
    step: isize,
) -> Option<usize> {
    let mut check = gate as isize + step;
    if check < 0 || check == gates as isize {
        return None;
    }
    if labels[row * gates + check as usize] != 0 {
        return Some(check as usize);
    }
    for _ in 0..SKIP_ALONG_RAY {
        check += step;
        if check < 0 || check == gates as isize {
            break;
        }
        if labels[row * gates + check as usize] != 0 {
            return Some(check as usize);
        }
    }
    None
}

struct RegionTracker {
    node_size: Vec<u32>,
    original_region_sizes: Vec<u32>,
    regions_in_node: Vec<Vec<usize>>,
    unwrap_number: Vec<i32>,
}

impl RegionTracker {
    fn new(region_sizes: Vec<u32>) -> Self {
        let nregions = region_sizes.len();
        Self {
            node_size: region_sizes.clone(),
            original_region_sizes: region_sizes,
            regions_in_node: (0..nregions).map(|region| vec![region]).collect(),
            unwrap_number: vec![0; nregions],
        }
    }

    fn merge_nodes(&mut self, node_a: usize, node_b: usize) {
        let regions_to_merge = std::mem::take(&mut self.regions_in_node[node_b]);
        self.regions_in_node[node_a].extend(regions_to_merge);
        self.node_size[node_a] += self.node_size[node_b];
        self.node_size[node_b] = 0;
    }

    fn unwrap_node(&mut self, node: usize, nwrap: i32) {
        if nwrap == 0 {
            return;
        }
        for &region in &self.regions_in_node[node] {
            self.unwrap_number[region] += nwrap;
        }
    }

    fn get_node_size(&self, node: usize) -> u32 {
        self.node_size[node]
    }
}

struct EdgeTracker {
    edges: Vec<EdgeState>,
    edges_in_node: Vec<Vec<usize>>,
    /// Heap of `(weight, Reverse(edge index))`, so the strongest edge pops
    /// first and ties resolve to the lowest index — exactly the edge the
    /// original full-list scan selected. Entries are never removed on update;
    /// a pop whose recorded weight no longer matches the edge is stale and is
    /// discarded ([`EdgeTracker::pop_edge`]).
    heap: BinaryHeap<(i32, Reverse<usize>)>,
    /// `common_epoch[node] == epoch` replaces a `bool` flag whose reset used to
    /// clear the whole array on every base-node change. Bumping `epoch` is the
    /// same invalidation in O(1).
    common_epoch: Vec<u64>,
    epoch: u64,
    common_index: Vec<usize>,
    last_base_node: Option<usize>,
}

impl EdgeTracker {
    fn new(edges: Vec<EdgeState>, nnodes: usize) -> Self {
        let mut edges_in_node = vec![Vec::new(); nnodes];
        let mut heap = BinaryHeap::with_capacity(edges.len());
        for (edge_index, edge) in edges.iter().enumerate() {
            edges_in_node[edge.alpha].push(edge_index);
            edges_in_node[edge.beta].push(edge_index);
            heap.push((edge.weight, Reverse(edge_index)));
        }
        Self {
            edges,
            edges_in_node,
            heap,
            common_epoch: vec![0; nnodes],
            epoch: 1,
            common_index: vec![0; nnodes],
            last_base_node: None,
        }
    }

    /// The strongest surviving edge, or `None` once every edge is retired.
    ///
    /// Selection is identical to the original linear scan (max weight, lowest
    /// index on a tie); only the search is different. Weights are monotone —
    /// they rise in [`EdgeTracker::combine_edges`] and otherwise drop to the
    /// retired sentinel — so a stale entry can never be mistaken for a live one
    /// and no edge is ever visited twice at the same weight.
    fn pop_edge(&mut self) -> Option<(usize, usize, f64, usize)> {
        while let Some((weight, Reverse(index))) = self.heap.pop() {
            let edge = &self.edges[index];
            if edge.weight != weight || weight < 0 {
                continue;
            }
            return Some((
                edge.alpha,
                edge.beta,
                edge.sum_diff / f64::from(weight),
                index,
            ));
        }
        None
    }

    fn merge_nodes(&mut self, base_node: usize, merge_node: usize, foo_edge: usize) {
        self.edges[foo_edge].weight = -999;
        remove_edge(&mut self.edges_in_node[merge_node], foo_edge);
        remove_edge(&mut self.edges_in_node[base_node], foo_edge);
        self.common_epoch[merge_node] = 0;

        let edges_in_merge = self.edges_in_node[merge_node].clone();
        if self.last_base_node != Some(base_node) {
            self.epoch += 1;
            let edges_in_base = self.edges_in_node[base_node].clone();
            for edge_num in edges_in_base {
                if self.edges[edge_num].beta == base_node {
                    self.reverse_edge_direction(edge_num);
                }
                debug_assert_eq!(self.edges[edge_num].alpha, base_node);
                let neighbor = self.edges[edge_num].beta;
                self.common_epoch[neighbor] = self.epoch;
                self.common_index[neighbor] = edge_num;
            }
        }

        for edge_num in edges_in_merge {
            if self.edges[edge_num].beta == merge_node {
                self.reverse_edge_direction(edge_num);
            }
            debug_assert_eq!(self.edges[edge_num].alpha, merge_node);
            self.edges[edge_num].alpha = base_node;
            let neighbor = self.edges[edge_num].beta;
            if self.common_epoch[neighbor] == self.epoch {
                let base_edge_num = self.common_index[neighbor];
                self.combine_edges(base_edge_num, edge_num, merge_node, neighbor);
            } else {
                self.common_epoch[neighbor] = self.epoch;
                self.common_index[neighbor] = edge_num;
            }
        }

        let moved_edges = std::mem::take(&mut self.edges_in_node[merge_node]);
        self.edges_in_node[base_node].extend(moved_edges);
        self.last_base_node = Some(base_node);
    }

    fn combine_edges(
        &mut self,
        base_edge: usize,
        merge_edge: usize,
        merge_node: usize,
        neighbor_node: usize,
    ) {
        self.edges[base_edge].weight += self.edges[merge_edge].weight;
        self.edges[merge_edge].weight = -999;
        self.edges[base_edge].sum_diff += self.edges[merge_edge].sum_diff;
        // The only place an edge's weight rises, so the only place the heap
        // needs a fresh entry. The superseded one is discarded when it pops.
        self.heap
            .push((self.edges[base_edge].weight, Reverse(base_edge)));
        remove_edge(&mut self.edges_in_node[merge_node], merge_edge);
        remove_edge(&mut self.edges_in_node[neighbor_node], merge_edge);
    }

    fn reverse_edge_direction(&mut self, edge: usize) {
        let edge = &mut self.edges[edge];
        std::mem::swap(&mut edge.alpha, &mut edge.beta);
        edge.sum_diff = -edge.sum_diff;
    }

    fn unwrap_node(&mut self, node: usize, nwrap: i32) {
        if nwrap == 0 {
            return;
        }
        for &edge_index in &self.edges_in_node[node] {
            let edge = &mut self.edges[edge_index];
            let delta = edge.weight * nwrap;
            if node == edge.alpha {
                edge.sum_diff += f64::from(delta);
            } else {
                debug_assert_eq!(node, edge.beta);
                edge.sum_diff -= f64::from(delta);
            }
        }
    }
}

fn remove_edge(edges: &mut Vec<usize>, edge: usize) {
    if let Some(pos) = edges.iter().position(|candidate| *candidate == edge) {
        edges.remove(pos);
    }
}

fn round_ties_even_to_i32(value: f64) -> i32 {
    value.round_ties_even() as i32
}
#[cfg(test)]
mod tests {
    use super::*;

    /// In-Nyquist data must produce exactly Py-ART's default split: four limits
    /// spanning ±Nyquist, with no extra intervals on either side.
    #[test]
    fn in_nyquist_data_uses_the_default_splits() {
        let limits = interval_limits(24.0, &[-20.0, 0.0, 18.0, f32::NAN]);
        assert_eq!(limits.len(), INTERVAL_SPLITS + 1);
        assert!((limits[0] + 24.0).abs() < 1e-4, "{limits:?}");
        assert!((limits[limits.len() - 1] - 24.0).abs() < 1e-4, "{limits:?}");
    }

    /// Data outside ±Nyquist adds intervals so the extra branches get their own
    /// regions.
    ///
    /// Note which bound each term widens: upstream Py-ART derives `add_start`
    /// (which extends the NEGATIVE end) from the MAXIMUM velocity, and
    /// `add_end` from the minimum — the two are crossed. This port mirrors that
    /// deliberately, so the limits are not guaranteed to span the observed
    /// range. Raw radar data is inside ±Nyquist by construction, so this path
    /// only engages on pre-processed input.
    #[test]
    fn out_of_nyquist_data_adds_intervals() {
        let limits = interval_limits(24.0, &[-60.0, 0.0, 55.0]);
        assert_eq!(limits.len(), INTERVAL_SPLITS + 1 + 2 + 3);
        // add_start = ceil((55 - 24) / 16) = 2  ->  start = -24 - 2*16 = -56
        // add_end   = ceil((60 - 24) / 16) = 3  ->  end   =  24 + 3*16 =  72
        assert!((limits[0] + 56.0).abs() < 1e-3, "{:?}", limits[0]);
        let last = limits[limits.len() - 1];
        assert!((last - 72.0).abs() < 1e-3, "{last:?}");
    }

    /// Regression: a corrupt feed carrying non-physical velocities used to
    /// saturate both interval counts at `i32::MAX`, overflowing their sum (a
    /// debug panic, and a multi-gigabyte allocation in release). Python's
    /// arbitrary-precision `int` cannot hit this, so it is ours to guard.
    #[test]
    fn non_physical_velocities_stay_bounded() {
        for extreme in [1e30f32, -1e30, f32::MAX, -f32::MAX] {
            let limits = interval_limits(24.0, &[extreme, 0.0]);
            assert!(
                limits.len() <= (INTERVAL_SPLITS as i32 + 1 + 2 * MAX_EXTRA_INTERVALS) as usize,
                "{extreme} produced {} limits",
                limits.len()
            );
        }
    }

    /// A vanishingly small Nyquist makes the interval width tiny, which is the
    /// other route to an unbounded limit count.
    #[test]
    fn tiny_nyquist_stays_bounded() {
        let limits = interval_limits(1e-6, &[-100.0, 100.0]);
        assert!(limits.len() <= (INTERVAL_SPLITS as i32 + 1 + 2 * MAX_EXTRA_INTERVALS) as usize);
    }

    #[test]
    fn all_no_data_leaves_the_default_splits() {
        let limits = interval_limits(24.0, &[f32::NAN, f32::NAN]);
        assert_eq!(limits.len(), INTERVAL_SPLITS + 1);
    }
}
