//! Public API tests at the real node sizes, on inputs large enough for
//! several levels.
use std::collections::{BTreeMap, BTreeSet};

use canopy::{Item, RankedMap, RankedSet, SumTree, Summary};

#[derive(Clone, Default, Debug, PartialEq)]
struct Total(u64);

impl Summary for Total {
    fn add(&mut self, next: &Self) {
        self.0 += next.0;
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Num(u64);

impl Item for Num {
    type Summary = Total;
    fn summary(&self) -> Total {
        Total(self.0)
    }
}

/// A small deterministic generator (SplitMix64).
struct Random(u64);

impl Random {
    fn below(&mut self, bound: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((x ^ (x >> 31)) % bound as u64) as usize
    }
}

fn check(tree: &SumTree<Num>, model: &[Num]) {
    assert_eq!(tree.len(), model.len());
    assert!(tree.iter().eq(model));
    assert!(tree.iter().rev().eq(model.iter().rev()));
    assert_eq!(tree.summary(), Num::summarize(model));
}

#[test]
fn random_edits_match_vec() {
    let mut random = Random(1);
    let mut model: Vec<Num> = (0..20_000).map(Num).collect();
    let mut tree: SumTree<Num> = model.iter().cloned().collect();
    for step in 0..30_000 {
        // Drift down to nothing, so that every level is merged away again.
        if random.below(10) < 3 {
            let at = random.below(model.len() + 1);
            tree.insert(at, Num(step)).unwrap();
            model.insert(at, Num(step));
        } else if !model.is_empty() {
            let at = random.below(model.len());
            assert_eq!(tree.remove(at), Some(model.remove(at)));
        }
        if step % 3_000 == 0 {
            check(&tree, &model);
        }
    }
    while let Some(expected) = model.pop() {
        assert_eq!(tree.pop(), Some(expected));
    }
    assert!(tree.is_empty());
}

#[test]
fn random_splits_and_joins_match_vec() {
    let mut random = Random(2);
    let mut model: Vec<Num> = (0..50_000).map(Num).collect();
    let mut tree: SumTree<Num> = model.iter().cloned().collect();
    for _ in 0..200 {
        let at = random.below(model.len() + 1);
        let mut tail = tree.split_off(at).unwrap();
        assert_eq!((tree.len(), tail.len()), (at, model.len() - at));
        tail.append(tree);
        tree = tail;
        model.rotate_left(at);
    }
    check(&tree, &model);
}

#[test]
fn pushing_equals_collecting() {
    let mut pushed = SumTree::new();
    for n in 0..100_000 {
        pushed.push(Num(n));
    }
    let collected: SumTree<Num> = (0..100_000).map(Num).collect();
    assert_eq!(pushed, collected);
    assert_eq!(pushed.summary(), collected.summary());
}

#[test]
fn seek_and_summary_agree_with_prefix_sums() {
    let mut random = Random(3);
    let items: Vec<Num> = (0..10_000).map(|_| Num(random.below(100) as u64)).collect();
    let tree: SumTree<Num> = items.iter().cloned().collect();
    let mut prefix = vec![0];
    for item in &items {
        prefix.push(prefix.last().unwrap() + item.0);
    }
    for _ in 0..2_000 {
        let (a, b) = (random.below(10_001), random.below(10_001));
        let (a, b) = (a.min(b), a.max(b));
        assert_eq!(tree.summary_of::<Total>(a..b).0, prefix[b] - prefix[a]);

        let target = random.below(tree.summary().0 as usize) as u64;
        let hit = tree.seek(|end: &Total| end.0 > target);
        assert_eq!(hit.index, prefix[1..].partition_point(|&end| end <= target));
        assert_eq!(hit.start.0, prefix[hit.index]);
    }
}

#[test]
fn random_map_edits_match_btreemap() {
    let mut random = Random(4);
    let mut model = BTreeMap::new();
    let mut map = RankedMap::new();
    for step in 0..100_000 {
        let key = random.below(20_000);
        if step < 50_000 || random.below(4) == 0 {
            assert_eq!(map.insert(key, step), model.insert(key, step));
        } else {
            assert_eq!(map.remove(&key), model.remove(&key));
        }
    }
    assert!(map.iter().eq(&model));
    for (rank, key) in model.keys().enumerate() {
        assert_eq!(map.rank(key), rank);
        assert_eq!(map.select(rank).map(|(key, _)| key), Some(key));
    }
}

#[test]
fn trees_can_be_shared_between_threads() {
    let tree: SumTree<Num> = (0..10_000).map(Num).collect();
    std::thread::scope(|scope| {
        for thread in 0..4 {
            let mut tree = tree.clone();
            scope.spawn(move || {
                for index in 0..1_000 {
                    tree.replace(index * 7, Num(thread)).unwrap();
                }
                assert_eq!(tree.get(7), Some(&Num(thread)));
            });
        }
    });
    assert!(tree.iter().map(|num| num.0).eq(0..10_000));
}

#[test]
fn random_splices_match_vec() {
    let mut random = Random(5);
    let mut model: Vec<Num> = (0..20_000).map(Num).collect();
    let mut tree: SumTree<Num> = model.iter().cloned().collect();
    for step in 0..500 {
        let start = random.below(model.len() + 1);
        let end = (start + random.below(400)).min(model.len());
        let new: Vec<Num> = (0..random.below(400) as u64)
            .map(|n| Num(n + step))
            .collect();
        assert!(tree.slice(start..end).iter().eq(&model[start..end]));
        let old = tree.splice(start..end, new.iter().cloned().collect());
        assert!(old.into_iter().eq(model.splice(start..end, new)));
    }
    check(&tree, &model);
}

#[test]
fn random_set_edits_match_btreeset() {
    let mut random = Random(6);
    let mut model = BTreeSet::new();
    let mut set = RankedSet::new();
    for _ in 0..50_000 {
        let value = random.below(10_000);
        if random.below(3) > 0 {
            assert_eq!(set.insert(value), model.insert(value));
        } else {
            assert_eq!(set.remove(&value), model.remove(&value));
        }
    }
    assert!(set.iter().eq(&model));
    assert!(set.range(&2_000..&3_000).eq(model.range(2_000..3_000)));
    let high = set.split_off(&5_000);
    assert!(high.iter().eq(&model.split_off(&5_000)));
    let total = set.len() + high.len();
    // Once joined end to end, once with every element already present.
    set.append(high.clone());
    set.append(high.clone());
    assert_eq!(set.len(), total);
    assert!(set.iter().rev().take(high.len()).eq(high.iter().rev()));
}
