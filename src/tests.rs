//! White-box tests. Nodes are tiny under `cfg(test)`, so these reach every
//! split, merge and graft; `tests/` covers the real node sizes.
extern crate std;

// `prop_oneof!` needs the `vec!` macro for more than ten alternatives.
use alloc::{collections::BTreeMap, string::String, sync::Arc, vec, vec::Vec};
use core::cell::Cell;
use core::hash::{Hash, Hasher};
use core::ops::{Bound, RangeBounds};
use proptest::prelude::*;
use std::hash::DefaultHasher;

use crate::node::{Child, MAX_INNER, MAX_LEAF, MIN_INNER, MIN_LEAF, Node};
use crate::{Dimension, Entry, Item, RankedMap, SumTree, Summary};

/// Concatenation: not commutative, so it catches any ordering mistake.
#[derive(Clone, Default, Debug, PartialEq)]
struct Text(String);

impl Summary for Text {
    fn add(&mut self, next: &Self) {
        self.0.push_str(&next.0);
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Letter(u8);

impl Item for Letter {
    type Summary = Text;
    fn summary(&self) -> Text {
        Text(String::from(char::from(b'a' + self.0 % 26)))
    }
}

#[derive(Clone, Default, Debug, PartialEq)]
struct Len(usize);

impl Dimension<Text> for Len {
    fn add_summary(&mut self, next: &Text) {
        self.0 += next.0.len();
    }
}

pub(crate) fn check<T: Item>(tree: &SumTree<T>)
where
    T::Summary: PartialEq + core::fmt::Debug,
{
    fn visit<T: Item>(child: &Child<T>, height: usize, is_root: bool)
    where
        T::Summary: PartialEq + core::fmt::Debug,
    {
        match &*child.node {
            Node::Leaf(items) => {
                assert_eq!(height, 0, "leaf at the wrong depth");
                let min = if is_root { 1 } else { MIN_LEAF };
                assert!((min..=MAX_LEAF).contains(&items.len()));
                assert_eq!(child.len, items.len());
                assert_eq!(child.summary, T::summarize(items));
            }
            Node::Inner(children) => {
                assert!(height > 0, "inner node at leaf depth");
                let min = if is_root { 2 } else { MIN_INNER };
                assert!((min..=MAX_INNER).contains(&children.len()));
                assert_eq!(child.len, children.iter().map(|c| c.len).sum::<usize>());
                let summary = T::Summary::sum(children.iter().map(|c| &c.summary));
                assert_eq!(child.summary, summary);
                for child in children {
                    visit(child, height - 1, false);
                }
            }
        }
    }
    if let Some(root) = tree.root() {
        visit(&root.child, root.height, true);
    }
}

fn check_eq(tree: &SumTree<Letter>, model: &[Letter]) {
    check(tree);
    assert_eq!(tree.len(), model.len());
    assert!(tree.iter().eq(model));
    assert_eq!(tree.summary(), Letter::summarize(model));
}

fn letters(max: usize) -> impl Strategy<Value = Vec<Letter>> {
    prop::collection::vec((0..26u8).prop_map(Letter), 0..max)
}

#[derive(Clone, Debug)]
enum Op {
    Push(u8),
    Pop,
    Insert(prop::sample::Index, u8),
    Remove(prop::sample::Index),
    Replace(prop::sample::Index, u8),
    Append(Vec<Letter>),
    Prepend(Vec<Letter>),
    Truncate(prop::sample::Index),
    Rotate(prop::sample::Index),
    Splice(prop::sample::Index, prop::sample::Index, Vec<Letter>),
    Retain(u8),
    Snapshot,
}

fn ops() -> impl Strategy<Value = Vec<Op>> {
    let at = any::<prop::sample::Index>;
    let op = prop_oneof![
        3 => any::<u8>().prop_map(Op::Push),
        2 => Just(Op::Pop),
        8 => (at(), any::<u8>()).prop_map(|(i, x)| Op::Insert(i, x)),
        8 => at().prop_map(Op::Remove),
        2 => (at(), any::<u8>()).prop_map(|(i, x)| Op::Replace(i, x)),
        2 => letters(80).prop_map(Op::Append),
        2 => letters(80).prop_map(Op::Prepend),
        1 => at().prop_map(Op::Truncate),
        2 => at().prop_map(Op::Rotate),
        3 => (at(), at(), letters(40)).prop_map(|(a, b, x)| Op::Splice(a, b, x)),
        1 => (2..6u8).prop_map(Op::Retain),
        1 => Just(Op::Snapshot),
    ];
    prop::collection::vec(op, 0..120)
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 512, ..ProptestConfig::default() })]

    #[test]
    fn behaves_like_vec(start in letters(300), ops in ops()) {
        let mut model = start.clone();
        let mut tree: SumTree<Letter> = start.into_iter().collect();
        let mut snapshots = Vec::new();
        check_eq(&tree, &model);
        for op in ops {
            let len = model.len();
            match op {
                Op::Push(x) => { tree.push(Letter(x)); model.push(Letter(x)); }
                Op::Pop => prop_assert_eq!(tree.pop(), model.pop()),
                Op::Insert(i, x) => {
                    let i = i.index(len + 1);
                    prop_assert!(tree.insert(i, Letter(x)).is_ok());
                    model.insert(i, Letter(x));
                }
                Op::Remove(i) if len > 0 => {
                    let i = i.index(len);
                    prop_assert_eq!(tree.remove(i), Some(model.remove(i)));
                }
                Op::Replace(i, x) if len > 0 => {
                    let i = i.index(len);
                    let old = core::mem::replace(&mut model[i], Letter(x));
                    prop_assert_eq!(tree.replace(i, Letter(x)), Some(old));
                }
                Op::Remove(_) | Op::Replace(..) => {
                    prop_assert_eq!(tree.remove(0), None);
                    prop_assert_eq!(tree.replace(0, Letter(0)), None);
                }
                Op::Append(items) => {
                    model.extend(items.iter().cloned());
                    tree.extend(items);
                }
                Op::Prepend(items) => {
                    model.splice(0..0, items.iter().cloned());
                    let mut front: SumTree<Letter> = items.into_iter().collect();
                    front.append(core::mem::take(&mut tree));
                    tree = front;
                }
                Op::Truncate(i) => {
                    let i = i.index(len + 1);
                    let tail = tree.split_off(i).unwrap();
                    check_eq(&tail, &model.split_off(i));
                }
                Op::Rotate(i) => {
                    let i = i.index(len + 1);
                    let mut tail = tree.split_off(i).unwrap();
                    check(&tree);
                    check(&tail);
                    tail.append(tree);
                    tree = tail;
                    model.rotate_left(i);
                }
                Op::Splice(a, b, items) => {
                    let (a, b) = (a.index(len + 1), b.index(len + 1));
                    let range = a.min(b)..a.max(b);
                    check_eq(&tree.slice(range.clone()), &model[range.clone()]);
                    let old = tree.splice(range.clone(), items.iter().cloned().collect());
                    let old_model: Vec<_> = model.splice(range, items).collect();
                    check_eq(&old, &old_model);
                }
                Op::Retain(n) => {
                    tree.retain(|x| x.0 % n != 0);
                    model.retain(|x| x.0 % n != 0);
                }
                Op::Snapshot => snapshots.push((tree.clone(), model.clone())),
            }
            check_eq(&tree, &model);
        }
        // Copy-on-write must never leak changes into earlier clones.
        for (tree, model) in &snapshots {
            check_eq(tree, model);
        }
    }

    #[test]
    fn queries_match_vec(items in letters(300), a in 0..320usize, b in 0..320usize) {
        let tree: SumTree<Letter> = items.iter().cloned().collect();
        let end = b.min(items.len());
        let slice = &items[a.min(end)..end];

        prop_assert_eq!(tree.get(a), items.get(a));
        prop_assert!(tree.range(a..b).eq(slice));
        prop_assert!(tree.range(a..b).rev().eq(slice.iter().rev()));
        prop_assert_eq!(tree.summary_of::<Text>(a..b), Letter::summarize(slice));

        let (hit, (text, len)) = {
            let hit = tree.seek(|end: &(Text, Len)| end.1.0 > a);
            (hit.index, hit.start)
        };
        prop_assert_eq!(hit, a.min(items.len()));
        prop_assert_eq!(len.0, hit);
        prop_assert_eq!(text, Letter::summarize(&items[..hit]));
        prop_assert_eq!(tree.seek(|end: &Len| end.0 > a).item, items.get(a));
    }

    #[test]
    fn iterates_from_both_ends(items in letters(200), steps in prop::collection::vec((0..3u8, 0..12usize), 0..200)) {
        let tree: SumTree<Letter> = items.iter().cloned().collect();
        let (mut actual, mut expected) = (tree.iter(), items.iter());
        for (kind, n) in steps {
            match kind {
                0 => prop_assert_eq!(actual.next(), expected.next()),
                1 => prop_assert_eq!(actual.next_back(), expected.next_back()),
                _ => prop_assert_eq!(actual.nth(n), expected.nth(n)),
            }
            prop_assert_eq!(actual.len(), expected.len());
        }
        prop_assert!(actual.eq(expected));
    }
}

#[test]
fn a_predicate_that_is_not_monotonic_does_not_panic() {
    let tree: SumTree<Letter> = (0..100).map(Letter).collect();
    let mut calls = 0;
    let hit = tree.seek(|_: &Len| {
        calls += 1;
        calls == 1
    });
    assert_eq!(hit.start.0, hit.index);
    assert_eq!(hit.item, tree.get(hit.index));
}

#[test]
fn clones_share_untouched_nodes() {
    let original: SumTree<Letter> = (0..200).map(Letter).collect();
    let mut changed = original.clone();
    changed.replace(0, Letter(9));
    let last_child = |tree: &SumTree<Letter>| match &*tree.root().unwrap().child.node {
        Node::Inner(children) => Arc::clone(&children.last().unwrap().node),
        Node::Leaf(_) => panic!("tree is too small"),
    };
    assert!(Arc::ptr_eq(&last_child(&original), &last_child(&changed)));
}

#[test]
fn indices_at_the_limits() {
    let mut tree: SumTree<Letter> = (0..10).map(Letter).collect();
    assert_eq!(tree.get(usize::MAX), None);
    assert_eq!(tree.remove(usize::MAX), None);
    assert!(tree.insert(usize::MAX, Letter(0)).is_err());
    assert!(tree.split_off(11).is_err());
    assert_eq!(tree.len(), 10);
    assert_eq!(tree.range(..=usize::MAX).len(), 10);
    assert_eq!(tree.range(usize::MAX..).len(), 0);
    #[allow(clippy::reversed_empty_ranges)]
    let reversed = tree.range(7..2).len();
    assert_eq!(reversed, 0);
    assert_eq!(tree.iter().nth(usize::MAX), None);
}

#[derive(Clone, Debug)]
enum MapOp {
    Insert(String, u32),
    Remove(String),
    RemoveAt(usize),
    Bump(String),
    Split(String),
    Entry(String, u32),
    EntryRemove(String),
    RemoveRange(String, String),
    Append(Vec<(String, u32)>),
    Retain(u32),
    PopEnds,
    Snapshot,
}

fn bound<T>(kind: u8, key: T) -> Bound<T> {
    match kind {
        0 => Bound::Included(key),
        1 => Bound::Excluded(key),
        _ => Bound::Unbounded,
    }
}

/// A small key space, so that keys collide often. `String` keys also exercise
/// borrowed lookups.
fn key() -> impl Strategy<Value = String> {
    (0..200u8).prop_map(|n| std::format!("{n:03}"))
}

fn map_ops() -> impl Strategy<Value = Vec<MapOp>> {
    let op = prop_oneof![
        12 => (key(), any::<u32>()).prop_map(|(k, v)| MapOp::Insert(k, v)),
        8 => key().prop_map(MapOp::Remove),
        2 => (0..200usize).prop_map(MapOp::RemoveAt),
        2 => key().prop_map(MapOp::Bump),
        1 => key().prop_map(MapOp::Split),
        6 => (key(), any::<u32>()).prop_map(|(k, v)| MapOp::Entry(k, v)),
        2 => key().prop_map(MapOp::EntryRemove),
        1 => (key(), key()).prop_map(|(a, b)| MapOp::RemoveRange(a, b)),
        2 => prop::collection::vec((key(), any::<u32>()), 0..60).prop_map(MapOp::Append),
        1 => (2..6u32).prop_map(MapOp::Retain),
        1 => Just(MapOp::PopEnds),
        1 => Just(MapOp::Snapshot),
    ];
    prop::collection::vec(op, 0..300)
}

fn check_map(map: &RankedMap<String, u32>, model: &BTreeMap<String, u32>) {
    map.check();
    assert_eq!(map.len(), model.len());
    assert!(map.iter().eq(model));
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 256, ..ProptestConfig::default() })]

    #[test]
    fn behaves_like_btreemap(start in prop::collection::vec((key(), any::<u32>()), 0..200), ops in map_ops()) {
        let mut model: BTreeMap<_, _> = start.iter().cloned().collect();
        let mut map: RankedMap<_, _> = start.into_iter().collect();
        let mut snapshots = Vec::new();
        check_map(&map, &model);
        for op in ops {
            match op {
                MapOp::Insert(k, v) => {
                    prop_assert_eq!(map.insert(k.clone(), v), model.insert(k, v));
                }
                MapOp::Remove(k) => prop_assert_eq!(map.remove(k.as_str()), model.remove(&k)),
                MapOp::RemoveAt(n) => {
                    let entry = model.iter().nth(n).map(|(k, v)| (k.clone(), *v));
                    if let Some((k, _)) = &entry { model.remove(k); }
                    prop_assert_eq!(map.remove_at(n), entry);
                }
                MapOp::Bump(k) => {
                    let new = map.get_mut(k.as_str()).map(|v| { *v ^= 1; *v });
                    prop_assert_eq!(new, model.get_mut(&k).map(|v| { *v ^= 1; *v }));
                }
                MapOp::Split(k) => {
                    let mut high = map.split_off(k.as_str());
                    let high_model = model.split_off(&k);
                    check_map(&high, &high_model);
                    if high.len() > map.len() {
                        core::mem::swap(&mut map, &mut high);
                        model = high_model;
                    }
                }
                MapOp::Entry(k, v) => {
                    let entry = map.entry(k.clone());
                    prop_assert_eq!(entry.key(), &k);
                    prop_assert_eq!(entry.rank(), model.range(..k.clone()).count());
                    let new = *entry.and_modify(|v| *v ^= 1).or_insert(v);
                    let expected = *model.entry(k).and_modify(|v| *v ^= 1).or_insert(v);
                    prop_assert_eq!(new, expected);
                }
                MapOp::EntryRemove(k) => {
                    let removed = match map.entry(k.clone()) {
                        Entry::Occupied(entry) => Some(entry.remove()),
                        Entry::Vacant(_) => None,
                    };
                    prop_assert_eq!(removed, model.remove_entry(&k));
                }
                MapOp::RemoveRange(a, b) => {
                    let removed = map.remove_range(a.as_str()..b.as_str());
                    let mut removed_model = model.clone();
                    removed_model.retain(|k, _| (&a..&b).contains(&k));
                    model.retain(|k, _| !(&a..&b).contains(&k));
                    check_map(&removed, &removed_model);
                }
                MapOp::Append(entries) => {
                    model.extend(entries.iter().cloned());
                    map.append(entries.into_iter().collect());
                }
                MapOp::Retain(n) => {
                    let keep = |_: &String, v: &mut u32| { *v ^= 2; !v.is_multiple_of(n) };
                    map.retain(keep);
                    model.retain(keep);
                }
                MapOp::PopEnds => {
                    prop_assert_eq!(map.pop_first(), model.pop_first());
                    prop_assert_eq!(map.pop_last(), model.pop_last());
                }
                MapOp::Snapshot => snapshots.push((map.clone(), model.clone())),
            }
            check_map(&map, &model);
        }
        for (map, model) in &snapshots {
            check_map(map, model);
        }
    }

    #[test]
    fn map_queries_match_btreemap(
        entries in prop::collection::vec((0..500u32, any::<u8>()), 0..300),
        a in 0..520u32, b in 0..520u32, kinds in (0..3u8, 0..3u8),
    ) {
        let model: BTreeMap<_, _> = entries.iter().copied().collect();
        let map: RankedMap<_, _> = entries.into_iter().collect();
        prop_assert_eq!(map.get(&a), model.get(&a));
        prop_assert_eq!(map.contains_key(&a), model.contains_key(&a));
        prop_assert_eq!(map.rank(&a), model.range(..a).count());
        prop_assert_eq!(map.select(a as usize), model.iter().nth(a as usize));
        prop_assert_eq!(map.first(), model.first_key_value());
        prop_assert_eq!(map.last(), model.last_key_value());

        let range = map.range((bound(kinds.0, &a), bound(kinds.1, &b)));
        let expected: Vec<_> = model
            .iter()
            .filter(|(k, _)| (bound(kinds.0, a), bound(kinds.1, b)).contains(*k))
            .collect();
        prop_assert_eq!(range.len(), expected.len());
        prop_assert!(range.eq(expected));
    }
}

proptest! {
    #[test]
    fn owned_iterators_match_vec(items in letters(200), steps in prop::collection::vec(any::<bool>(), 0..220), share: bool) {
        let tree: SumTree<Letter> = items.iter().cloned().collect();
        let shared = share.then(|| tree.clone());
        let (mut actual, mut expected) = (tree.into_iter(), items.clone().into_iter());
        for front in steps {
            if front {
                prop_assert_eq!(actual.next(), expected.next());
            } else {
                prop_assert_eq!(actual.next_back(), expected.next_back());
            }
            prop_assert_eq!(actual.len(), expected.len());
        }
        prop_assert!(actual.eq(expected));
        if let Some(shared) = shared {
            check_eq(&shared, &items);
        }
    }

    #[test]
    fn appending_disjoint_or_overlapping_maps(a in 0..150u32, b in 0..150u32, shift in 0..300u32) {
        let left = || (100..100 + a).map(|k| (k, 0));
        let right = || (shift..shift + b).map(|k| (k, 1));
        let mut map: RankedMap<u32, u32> = left().collect();
        map.append(right().collect());
        map.check();
        prop_assert!(map.iter().eq(&left().chain(right()).collect::<BTreeMap<_, _>>()));
    }

    /// An inconsistent order may give any result, but must not panic.
    #[test]
    fn a_broken_ord_does_not_panic(keys in prop::collection::vec(0..50u8, 0..200)) {
        #[derive(Clone, Debug, PartialEq, Eq)]
        struct Broken(u8);
        impl Ord for Broken {
            fn cmp(&self, other: &Self) -> core::cmp::Ordering {
                (self.0.wrapping_mul(37) ^ other.0).cmp(&20)
            }
        }
        impl PartialOrd for Broken {
            fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
                Some(self.cmp(other))
            }
        }
        let mut map = RankedMap::new();
        for (i, key) in keys.into_iter().map(Broken).enumerate() {
            match i % 5 {
                0 | 1 => { map.insert(key, i); }
                2 => { *map.entry(key).or_insert(i) += 1; }
                3 => { map.remove(&key); }
                _ => { map.rank(&key); map.range(&key..&Broken(7)).count(); }
            }
            prop_assert_eq!(map.iter().count(), map.len());
        }
    }
}

/// Counts live values, and forbids cloning.
struct Unique<'a>(&'a Cell<usize>);

impl<'a> Unique<'a> {
    fn new(live: &'a Cell<usize>) -> Self {
        live.set(live.get() + 1);
        Unique(live)
    }
}

impl Clone for Unique<'_> {
    fn clone(&self) -> Self {
        panic!("cloned an item that is not shared")
    }
}

impl Drop for Unique<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() - 1);
    }
}

impl Item for Unique<'_> {
    type Summary = ();
    fn summary(&self) {}
}

#[test]
fn unshared_items_are_moved_and_dropped_once() {
    let live = Cell::new(0);
    let mut tree: SumTree<Unique> = (0..500).map(|_| Unique::new(&live)).collect();
    for i in 0..200 {
        tree.insert(i * 2, Unique::new(&live)).unwrap();
        drop(tree.remove(i));
    }
    drop(tree.remove_range(50..120));
    let tail = tree.split_off(100).unwrap();
    tree.append(tail);
    assert_eq!(live.get(), 430);
    let mut kept = 0;
    tree.retain(|_| {
        kept += 1;
        kept % 2 == 0
    });
    assert_eq!((tree.len(), live.get()), (215, 215));
    let mut iter = tree.into_iter();
    iter.next();
    iter.next_back();
    assert_eq!(live.get(), 213);
    drop(iter);
    assert_eq!(live.get(), 0);
}

#[test]
fn a_panicking_closure_leaves_clones_intact() {
    let original: SumTree<Letter> = (0..100).map(Letter).collect();
    let mut changed = original.clone();
    let result = std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| {
        changed.retain(|letter| {
            if letter.0 == 50 {
                panic!("expected")
            } else {
                true
            }
        });
    }));
    assert!(result.is_err());
    check_eq(&original, &(0..100).map(Letter).collect::<Vec<_>>());
}

#[test]
fn equal_trees_of_different_shape_hash_alike() {
    let hash = |tree: &SumTree<u8>| {
        let mut hasher = DefaultHasher::new();
        tree.hash(&mut hasher);
        hasher.finish()
    };
    let collected: SumTree<u8> = (0..100).collect();
    let mut inserted = SumTree::new();
    for n in (0..100).rev() {
        inserted.insert(0, n).unwrap();
    }
    assert_eq!(collected, inserted);
    assert_eq!(hash(&collected), hash(&inserted));
}

impl Item for u8 {
    type Summary = ();
    fn summary(&self) {}
}

#[test]
fn everything_is_send_and_sync() {
    fn check<T: Send + Sync>() {}
    check::<SumTree<Letter>>();
    check::<crate::Iter<'_, Letter>>();
    check::<crate::IntoIter<Letter>>();
    check::<RankedMap<String, u32>>();
    check::<crate::RankedSet<String>>();
}
