//! Compares the trees with the standard collections. Every benchmark performs
//! `BATCH` operations (or visits all `n` items) per iteration, and reports the
//! throughput per single operation.
//!
//! ```sh
//! cargo bench                       # everything, takes a minute or two
//! cargo bench -- ranked_map/get     # only what matches
//! ```
use std::{collections::BTreeMap, hint::black_box, time::Duration};

use canopy::{Dimension, Item, RankedMap, SumTree, Summary};
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};

const SIZES: [usize; 2] = [1_000, 100_000];
const BATCH: usize = 1_000;

#[derive(Clone, Default)]
struct Size {
    bytes: u64,
    lines: u64,
}

impl Summary for Size {
    fn add(&mut self, next: &Self) {
        self.bytes += next.bytes;
        self.lines += next.lines;
    }
}

#[derive(Clone, Default)]
struct Bytes(u64);

impl Dimension<Size> for Bytes {
    fn add_summary(&mut self, next: &Size) {
        self.0 += next.bytes;
    }
}

#[derive(Clone)]
struct Chunk(u64);

impl Item for Chunk {
    type Summary = Size;
    fn summary(&self) -> Size {
        Size {
            bytes: self.0,
            lines: self.0 & 1,
        }
    }
}

/// `BATCH` pseudo-random numbers below `bound` (SplitMix64).
fn random(bound: usize) -> Vec<usize> {
    (1..=BATCH as u64)
        .map(|i| {
            let mut x = i.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((x ^ (x >> 31)) % bound as u64) as usize
        })
        .collect()
}

/// Runs `op` once per element of `inputs`, per iteration.
fn batch<I, R>(c: &mut Criterion, name: &str, n: usize, inputs: &[I], mut op: impl FnMut(&I) -> R) {
    let (group, function) = name.split_once('/').unwrap();
    let mut group = c.benchmark_group(group);
    group.throughput(Throughput::Elements(inputs.len() as u64));
    group.bench_function(BenchmarkId::new(function, n), |b| {
        b.iter(|| {
            for input in inputs {
                black_box(op(black_box(input)));
            }
        })
    });
}

/// Runs `op`, which handles `n` elements, once per iteration.
fn whole<R>(c: &mut Criterion, name: &str, n: usize, mut op: impl FnMut() -> R) {
    let (group, function) = name.split_once('/').unwrap();
    let mut group = c.benchmark_group(group);
    group.throughput(Throughput::Elements(n as u64));
    group.bench_function(BenchmarkId::new(function, n), |b| b.iter(&mut op));
}

fn sum_tree(c: &mut Criterion) {
    for n in SIZES {
        let items: Vec<Chunk> = (0..n as u64).map(|i| Chunk(i % 100)).collect();
        let mut tree: SumTree<Chunk> = items.iter().cloned().collect();
        let mut vec = items.clone();
        let at = random(n);
        let bytes: Vec<u64> = random(tree.summary().bytes as usize)
            .into_iter()
            .map(|target| target as u64)
            .collect();

        batch(c, "sum_tree/get", n, &at, |&i| tree.get(i).map(|x| x.0));
        batch(c, "sum_tree/seek", n, &bytes, |&target| {
            tree.seek(|end: &Bytes| end.0 > target).index
        });
        batch(c, "sum_tree/summary_of", n, &at, |&i| {
            tree.summary_of::<Bytes>(i / 2..i)
        });
        whole(c, "sum_tree/iter", n, || {
            tree.iter().map(|x| x.0).sum::<u64>()
        });
        whole(c, "vec/iter", n, || vec.iter().map(|x| x.0).sum::<u64>());
        whole(c, "sum_tree/collect", n, || {
            items.iter().cloned().collect::<SumTree<_>>()
        });
        whole(c, "sum_tree/push", n, || {
            let mut tree = SumTree::new();
            for item in &items {
                tree.push(item.clone());
            }
            tree
        });
        batch(c, "sum_tree/remove_insert", n, &at, |&i| {
            let item = tree.remove(i).unwrap();
            tree.insert(n - 1 - i, item)
        });
        batch(c, "vec/remove_insert", n, &at, |&i| {
            let item = vec.remove(i);
            vec.insert(n - 1 - i, item);
        });
        batch(c, "sum_tree/split_append", n, &at, |&i| {
            let tail = tree.split_off(i).unwrap();
            tree.append(tail);
        });
        batch(c, "sum_tree/splice", n, &at, |&i| {
            // Moves a tenth of the tree to its front.
            let moved = tree.remove_range(i..i + n / 10);
            tree.splice(0..0, moved)
        });
        batch(c, "sum_tree/snapshot_edit", n, &at, |&i| {
            let snapshot = tree.clone();
            tree.replace(i, Chunk(1));
            snapshot
        });
    }
}

fn maps(c: &mut Criterion) {
    for n in SIZES {
        // Spread the keys, so that lookups can also miss.
        let entry = |i: usize| (i as u64 * 2, i as u64);
        let mut ranked: RankedMap<u64, u64> = (0..n).map(entry).collect();
        let mut btree: BTreeMap<u64, u64> = (0..n).map(entry).collect();
        let at = random(n);
        let keys: Vec<u64> = random(2 * n).into_iter().map(|key| key as u64).collect();
        let present: Vec<u64> = at.iter().map(|&i| i as u64 * 2).collect();

        batch(c, "ranked_map/get", n, &keys, |key| {
            ranked.get(key).copied()
        });
        batch(c, "btree_map/get", n, &keys, |key| btree.get(key).copied());
        batch(c, "ranked_map/rank", n, &keys, |key| ranked.rank(key));
        batch(c, "ranked_map/select", n, &at, |&i| {
            ranked.select(i).map(|(key, _)| *key)
        });
        batch(c, "ranked_map/overwrite", n, &present, |&key| {
            ranked.insert(key, key)
        });
        batch(c, "btree_map/overwrite", n, &present, |&key| {
            btree.insert(key, key)
        });
        // Takes a key out and puts it back, so that the size is unchanged.
        batch(c, "ranked_map/remove_insert", n, &present, |key| {
            let value = ranked.remove(key);
            ranked.insert(*key, value.unwrap_or(0))
        });
        batch(c, "btree_map/remove_insert", n, &present, |key| {
            let value = btree.remove(key);
            btree.insert(*key, value.unwrap_or(0))
        });
        batch(c, "ranked_map/entry", n, &present, |&key| {
            *ranked.entry(key).or_insert(0) += 1;
        });
        batch(c, "btree_map/entry", n, &present, |&key| {
            *btree.entry(key).or_insert(0) += 1;
        });
        // Every other key is in both maps.
        let other = || (0..n).map(|i| (i as u64 * 4, 0));
        let (ranked_other, btree_other): (RankedMap<_, _>, BTreeMap<_, _>) =
            (other().collect(), other().collect());
        whole(c, "ranked_map/clone_append", n, || {
            let mut map = ranked.clone();
            map.append(ranked_other.clone());
            map
        });
        whole(c, "btree_map/clone_append", n, || {
            let mut map = btree.clone();
            map.append(&mut btree_other.clone());
            map
        });
        whole(c, "ranked_map/iter", n, || ranked.values().sum::<u64>());
        whole(c, "btree_map/iter", n, || btree.values().sum::<u64>());

        // Keys that allocate and are slower to compare.
        let name = |i: usize| format!("user:{i:08}");
        let mut ranked: RankedMap<String, u64> = (0..n).map(|i| (name(i), 0)).collect();
        let mut btree: BTreeMap<String, u64> = (0..n).map(|i| (name(i), 0)).collect();
        let names: Vec<String> = at.iter().map(|&i| name(i)).collect();
        batch(c, "ranked_map/get_string", n, &names, |key| {
            ranked.get(key).copied()
        });
        batch(c, "btree_map/get_string", n, &names, |key| {
            btree.get(key).copied()
        });
        batch(c, "ranked_map/remove_insert_string", n, &names, |key| {
            ranked.remove(key);
            ranked.insert(key.clone(), 0)
        });
        batch(c, "btree_map/remove_insert_string", n, &names, |key| {
            btree.remove(key);
            btree.insert(key.clone(), 0)
        });
    }
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .sample_size(20)
        .warm_up_time(Duration::from_millis(200))
        .measurement_time(Duration::from_millis(600));
    targets = sum_tree, maps
}
criterion_main!(benches);
