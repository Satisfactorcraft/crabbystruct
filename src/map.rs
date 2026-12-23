use alloc::vec::Vec;
use core::{
    borrow::Borrow,
    fmt,
    hash::{Hash, Hasher},
    iter::FusedIterator,
    ops::{Bound, Range, RangeBounds},
};

use crate::{
    Entry, IntoIter, Item, Iter, OccupiedEntry, SumTree, Summary, VacantEntry, node::Path,
    tree::clamp,
};

/// A sorted map that knows the position of every key.
///
/// On top of the usual map operations it converts between keys and their
/// position in sorted order, with [`rank`](Self::rank) and
/// [`select`](Self::select). Everything is `O(log n)` unless noted otherwise,
/// and cloning is `O(1)`.
///
/// As with [`BTreeMap`](alloc::collections::BTreeMap), changing the order of a
/// key while it is in the map is a logic error. Results are then unspecified.
///
/// ```
/// use canopy::RankedMap;
///
/// let mut map = RankedMap::new();
/// map.insert("pear", 3);
/// map.insert("apple", 5);
/// map.insert("fig", 1);
///
/// assert_eq!(map.get("fig"), Some(&1));
/// assert_eq!(map.rank("fig"), 1);
/// assert_eq!(map.select(0), Some((&"apple", &5)));
/// ```
pub struct RankedMap<K: Ord + Clone, V: Clone> {
    pub(crate) tree: SumTree<Pair<K, V>>,
}

#[derive(Clone)]
pub(crate) struct Pair<K, V> {
    pub(crate) key: K,
    pub(crate) value: V,
}

/// The largest key of a subtree, which is that of its last item.
#[derive(Clone)]
pub(crate) struct MaxKey<K>(Option<K>);

impl<K> Default for MaxKey<K> {
    fn default() -> Self {
        MaxKey(None)
    }
}

impl<K: Clone> Summary for MaxKey<K> {
    const LAST_ONLY: bool = true;

    fn add(&mut self, next: &Self) {
        if next.0.is_some() {
            self.0.clone_from(&next.0);
        }
    }

    fn sum<'a>(parts: impl DoubleEndedIterator<Item = &'a Self>) -> Self
    where
        Self: 'a,
    {
        let last = parts.rev().find(|part| part.0.is_some());
        last.cloned().unwrap_or_default()
    }
}

impl<K: Clone, V: Clone> Item for Pair<K, V> {
    type Summary = MaxKey<K>;

    fn summary(&self) -> MaxKey<K> {
        MaxKey(Some(self.key.clone()))
    }

    fn summarize(run: &[Self]) -> MaxKey<K> {
        MaxKey(run.last().map(|entry| entry.key.clone()))
    }
}

impl<K: Ord + Clone, V: Clone> RankedMap<K, V> {
    /// Creates an empty map. Does not allocate.
    ///
    /// ```
    /// use canopy::RankedMap;
    /// let map: RankedMap<u32, u32> = RankedMap::new();
    /// assert!(map.is_empty());
    /// ```
    pub const fn new() -> Self {
        RankedMap {
            tree: SumTree::new(),
        }
    }

    /// The number of entries, in `O(1)`.
    ///
    /// ```
    /// use canopy::RankedMap;
    /// let map: RankedMap<u32, ()> = (0..10).map(|key| (key, ())).collect();
    /// assert_eq!(map.len(), 10);
    /// ```
    pub fn len(&self) -> usize {
        self.tree.len()
    }

    /// Whether there are no entries.
    ///
    /// ```
    /// use canopy::RankedMap;
    /// let map: RankedMap<u32, ()> = [(1, ())].into_iter().collect();
    /// assert!(!map.is_empty());
    /// ```
    pub fn is_empty(&self) -> bool {
        self.tree.is_empty()
    }

    /// Removes all entries.
    ///
    /// ```
    /// use canopy::RankedMap;
    /// let mut map: RankedMap<u32, ()> = [(1, ())].into_iter().collect();
    /// map.clear();
    /// assert!(map.is_empty());
    /// ```
    pub fn clear(&mut self) {
        self.tree.clear();
    }

    /// Position of the first key that is not less than `key` (or, if `after`,
    /// that is greater).
    fn search<Q: Ord + ?Sized>(&self, key: &Q, after: bool) -> usize
    where
        K: Borrow<Q>,
    {
        let reached = |other: &K| {
            let other: &Q = other.borrow();
            if after { other > key } else { other >= key }
        };
        let found = self.tree.locate(
            |max| max.0.as_ref().is_some_and(reached),
            |entry| reached(&entry.key),
        );
        found.0
    }

    /// The entry of `key`, if present, and the path to it or to where it would
    /// be inserted. `None` if the map is empty.
    fn trace<Q: Ord + ?Sized>(&self, key: &Q) -> Option<(Path, Option<&Pair<K, V>>)>
    where
        K: Borrow<Q>,
    {
        let (path, entry) = self.tree.trace(
            |max| max.0.as_ref().is_some_and(|max| max.borrow() >= key),
            |entry| entry.key.borrow() >= key,
        )?;
        Some((path, entry.filter(|entry| entry.key.borrow() == key)))
    }

    /// The value of `key`.
    ///
    /// ```
    /// use canopy::RankedMap;
    /// let map: RankedMap<String, u32> = [("a".to_string(), 1)].into_iter().collect();
    /// assert_eq!(map.get("a"), Some(&1));
    /// assert_eq!(map.get("b"), None);
    /// ```
    pub fn get<Q: Ord + ?Sized>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
    {
        let entry = self.tree.find(
            |max| max.0.as_ref().is_some_and(|max| max.borrow() >= key),
            |entry| entry.key.borrow() >= key,
        )?;
        (entry.key.borrow() == key).then_some(&entry.value)
    }

    /// Mutable access to the value of `key`.
    ///
    /// ```
    /// use canopy::RankedMap;
    /// let mut map: RankedMap<&str, u32> = [("a", 1)].into_iter().collect();
    /// if let Some(value) = map.get_mut("a") { *value += 1; }
    /// assert_eq!(map.get("a"), Some(&2));
    /// ```
    pub fn get_mut<Q: Ord + ?Sized>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
    {
        let (path, _) = self.trace(key).filter(|(_, entry)| entry.is_some())?;
        self.tree.get_mut(path).map(|entry| &mut entry.value)
    }

    /// Whether `key` is present.
    ///
    /// ```
    /// use canopy::RankedMap;
    /// let map: RankedMap<&str, u32> = [("a", 1)].into_iter().collect();
    /// assert!(map.contains_key("a"));
    /// ```
    pub fn contains_key<Q: Ord + ?Sized>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
    {
        self.get(key).is_some()
    }

    /// Sets the value of `key`, returning the previous one. As with
    /// `BTreeMap`, a key that is already present is not itself replaced.
    ///
    /// ```
    /// use canopy::RankedMap;
    /// let mut map = RankedMap::new();
    /// assert_eq!(map.insert("a", 1), None);
    /// assert_eq!(map.insert("a", 2), Some(1));
    /// ```
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        match self.trace(&key) {
            Some((path, Some(_))) => {
                let entry = self.tree.get_mut(path)?;
                Some(core::mem::replace(&mut entry.value, value))
            }
            Some((path, None)) => {
                self.tree.insert_at(path, Pair { key, value });
                None
            }
            None => {
                self.tree.push(Pair { key, value });
                None
            }
        }
    }

    /// Removes `key`, returning its value.
    ///
    /// ```
    /// use canopy::RankedMap;
    /// let mut map: RankedMap<&str, u32> = [("a", 1)].into_iter().collect();
    /// assert_eq!(map.remove("a"), Some(1));
    /// assert_eq!(map.remove("a"), None);
    /// ```
    pub fn remove<Q: Ord + ?Sized>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
    {
        let (path, _) = self.trace(key).filter(|(_, entry)| entry.is_some())?;
        self.tree.remove_at(path).map(|entry| entry.value)
    }

    /// Removes the entry at position `rank`.
    ///
    /// ```
    /// use canopy::RankedMap;
    /// let mut map: RankedMap<u32, &str> = [(10, "x"), (20, "y")].into_iter().collect();
    /// assert_eq!(map.remove_at(1), Some((20, "y")));
    /// assert_eq!(map.remove_at(1), None);
    /// ```
    pub fn remove_at(&mut self, rank: usize) -> Option<(K, V)> {
        self.tree.remove(rank).map(|entry| (entry.key, entry.value))
    }

    /// Looks up `key` once, to then inspect, insert, change or remove it.
    ///
    /// ```
    /// use canopy::RankedMap;
    /// let mut counts = RankedMap::new();
    /// for word in ["a", "b", "a"] {
    ///     *counts.entry(word).or_default() += 1;
    /// }
    /// assert!(counts.iter().eq([(&"a", &2), (&"b", &1)]));
    /// ```
    pub fn entry(&mut self, key: K) -> Entry<'_, K, V> {
        let (index, found) = self.tree.locate(
            |max| max.0.as_ref().is_some_and(|max| *max >= key),
            |entry| entry.key >= key,
        );
        if found.is_some_and(|entry| entry.key == key) {
            Entry::Occupied(OccupiedEntry { map: self, index })
        } else {
            Entry::Vacant(VacantEntry {
                map: self,
                index,
                key,
            })
        }
    }

    /// Removes and returns the entry with the smallest key.
    ///
    /// ```
    /// use canopy::RankedMap;
    /// let mut map: RankedMap<u32, &str> = [(20, "y"), (10, "x")].into_iter().collect();
    /// assert_eq!(map.pop_first(), Some((10, "x")));
    /// ```
    pub fn pop_first(&mut self) -> Option<(K, V)> {
        self.remove_at(0)
    }

    /// Removes and returns the entry with the largest key.
    ///
    /// ```
    /// use canopy::RankedMap;
    /// let mut map: RankedMap<u32, &str> = [(20, "y"), (10, "x")].into_iter().collect();
    /// assert_eq!(map.pop_last(), Some((20, "y")));
    /// ```
    pub fn pop_last(&mut self) -> Option<(K, V)> {
        self.remove_at(self.len().checked_sub(1)?)
    }

    /// Removes the entries whose keys are in `range` and returns them, in
    /// `O(log n)`.
    ///
    /// ```
    /// use canopy::RankedMap;
    /// let mut map: RankedMap<u32, ()> = (0..10).map(|key| (key, ())).collect();
    /// let removed = map.remove_range(&2..&8);
    /// assert!(removed.keys().eq(&[2, 3, 4, 5, 6, 7]));
    /// assert!(map.keys().eq(&[0, 1, 8, 9]));
    /// ```
    pub fn remove_range<'q, Q: Ord + ?Sized + 'q>(&mut self, range: impl RangeBounds<&'q Q>) -> Self
    where
        K: Borrow<Q>,
    {
        let ranks = self.ranks(range);
        RankedMap {
            tree: self.tree.remove_range(ranks),
        }
    }

    /// Keeps only the entries for which `keep` returns true, in `O(n)`.
    ///
    /// ```
    /// use canopy::RankedMap;
    /// let mut map: RankedMap<u32, u32> = (0..10).map(|key| (key, key)).collect();
    /// map.retain(|key, value| { *value += 1; key % 5 == 0 });
    /// assert!(map.iter().eq([(&0, &1), (&5, &6)]));
    /// ```
    pub fn retain(&mut self, mut keep: impl FnMut(&K, &mut V) -> bool) {
        let pairs = core::mem::take(&mut self.tree).into_iter();
        self.tree = pairs
            .filter_map(|mut pair| keep(&pair.key, &mut pair.value).then_some(pair))
            .collect();
    }

    /// Moves all entries of `other` into this map. Where both have a key, the
    /// value of `other` wins.
    ///
    /// Takes `O(log n)` if the keys of one map all come before those of the
    /// other, and is never slower than about linear in the total size.
    ///
    /// ```
    /// use canopy::RankedMap;
    /// let mut map: RankedMap<u32, &str> = [(1, "a"), (2, "b")].into_iter().collect();
    /// map.append([(2, "B"), (3, "C")].into_iter().collect());
    /// assert!(map.values().eq(&["a", "B", "C"]));
    /// ```
    pub fn append(&mut self, mut other: Self) {
        let ends = |map: &Self| Some((map.first()?.0.clone(), map.last()?.0.clone()));
        let (Some((first, last)), Some((other_first, other_last))) = (ends(self), ends(&other))
        else {
            // At least one of them is empty.
            return self.tree.append(other.tree);
        };
        if last < other_first {
            self.tree.append(other.tree);
        } else if other_last < first {
            other.tree.append(core::mem::take(&mut self.tree));
            *self = other;
        } else if other.len() < self.len() / 16 {
            self.extend(other);
        } else {
            // Sorting two sorted runs merges them, preferring the later one.
            *self = core::mem::take(self).into_iter().chain(other).collect();
        }
    }

    /// The number of keys less than `key`, which does not need to be present.
    ///
    /// ```
    /// use canopy::RankedMap;
    /// let map: RankedMap<u32, ()> = [(10, ()), (20, ()), (30, ())].into_iter().collect();
    /// assert_eq!(map.rank(&20), 1);
    /// assert_eq!(map.rank(&25), 2);
    /// ```
    pub fn rank<Q: Ord + ?Sized>(&self, key: &Q) -> usize
    where
        K: Borrow<Q>,
    {
        self.search(key, false)
    }

    /// The entry at position `rank`, counting from the smallest key.
    ///
    /// ```
    /// use canopy::RankedMap;
    /// let map: RankedMap<u32, &str> = [(10, "x"), (20, "y"), (30, "z")].into_iter().collect();
    /// let median = map.select(map.len() / 2);
    /// assert_eq!(median, Some((&20, &"y")));
    /// ```
    pub fn select(&self, rank: usize) -> Option<(&K, &V)> {
        self.tree.get(rank).map(|entry| (&entry.key, &entry.value))
    }

    /// The entry with the smallest key.
    ///
    /// ```
    /// use canopy::RankedMap;
    /// let map: RankedMap<u32, &str> = [(20, "y"), (10, "x")].into_iter().collect();
    /// assert_eq!(map.first(), Some((&10, &"x")));
    /// ```
    pub fn first(&self) -> Option<(&K, &V)> {
        self.select(0)
    }

    /// The entry with the largest key.
    ///
    /// ```
    /// use canopy::RankedMap;
    /// let map: RankedMap<u32, &str> = [(20, "y"), (10, "x")].into_iter().collect();
    /// assert_eq!(map.last(), Some((&20, &"y")));
    /// ```
    pub fn last(&self) -> Option<(&K, &V)> {
        self.select(self.len().checked_sub(1)?)
    }

    /// Splits the map in two. `self` keeps the keys less than `key`; the rest
    /// is returned.
    ///
    /// ```
    /// use canopy::RankedMap;
    /// let mut low: RankedMap<u32, ()> = (0..10).map(|key| (key, ())).collect();
    /// let high = low.split_off(&4);
    /// assert_eq!((low.len(), high.len()), (4, 6));
    /// ```
    pub fn split_off<Q: Ord + ?Sized>(&mut self, key: &Q) -> Self
    where
        K: Borrow<Q>,
    {
        let rank = self.rank(key);
        RankedMap {
            tree: self.tree.split_off(rank).unwrap_or_default(),
        }
    }

    /// Iterates over all entries in key order.
    ///
    /// ```
    /// use canopy::RankedMap;
    /// let map: RankedMap<u32, &str> = [(20, "y"), (10, "x")].into_iter().collect();
    /// assert!(map.iter().eq([(&10, &"x"), (&20, &"y")]));
    /// ```
    pub fn iter(&self) -> MapIter<'_, K, V> {
        MapIter {
            entries: self.tree.iter(),
        }
    }

    /// Iterates over the keys in order.
    ///
    /// ```
    /// use canopy::RankedMap;
    /// let map: RankedMap<u32, &str> = [(20, "y"), (10, "x")].into_iter().collect();
    /// assert!(map.keys().eq(&[10, 20]));
    /// ```
    pub fn keys(&self) -> impl DoubleEndedIterator<Item = &K> + ExactSizeIterator + Clone {
        self.iter().map(|(key, _)| key)
    }

    /// Iterates over the values in key order.
    ///
    /// ```
    /// use canopy::RankedMap;
    /// let map: RankedMap<u32, &str> = [(20, "y"), (10, "x")].into_iter().collect();
    /// assert!(map.values().eq(&["x", "y"]));
    /// ```
    pub fn values(&self) -> impl DoubleEndedIterator<Item = &V> + ExactSizeIterator + Clone {
        self.iter().map(|(_, value)| value)
    }

    /// Iterates over the entries whose keys are in `range`. Unlike with
    /// `BTreeMap`, a range that ends before it starts is simply empty.
    ///
    /// The length of the iterator is known up front, so
    /// `map.range(a..b).len()` counts keys in `O(log n)`.
    ///
    /// ```
    /// use canopy::RankedMap;
    /// let map: RankedMap<u32, ()> = (0..100).map(|key| (key * 10, ())).collect();
    /// let range = map.range(&15..=&40);
    /// assert_eq!(range.len(), 3);
    /// assert!(range.map(|(key, _)| key).eq(&[20, 30, 40]));
    /// ```
    pub fn range<'q, Q: Ord + ?Sized + 'q>(
        &self,
        range: impl RangeBounds<&'q Q>,
    ) -> MapIter<'_, K, V>
    where
        K: Borrow<Q>,
    {
        self.range_by_rank(self.ranks(range))
    }

    /// The positions of the keys in `range`. May end before it starts.
    fn ranks<'q, Q: Ord + ?Sized + 'q>(&self, range: impl RangeBounds<&'q Q>) -> Range<usize>
    where
        K: Borrow<Q>,
    {
        let start = match range.start_bound() {
            Bound::Included(key) => self.search(*key, false),
            Bound::Excluded(key) => self.search(*key, true),
            Bound::Unbounded => 0,
        };
        let end = match range.end_bound() {
            Bound::Included(key) => self.search(*key, true),
            Bound::Excluded(key) => self.search(*key, false),
            Bound::Unbounded => self.len(),
        };
        start..end
    }

    /// Iterates over the entries at a range of positions, such as one page of a
    /// leaderboard. Positions that are out of bounds are ignored.
    ///
    /// ```
    /// use canopy::RankedMap;
    /// let map: RankedMap<u32, ()> = (0..100).map(|key| (key * 10, ())).collect();
    /// assert!(map.range_by_rank(98..200).map(|(key, _)| key).eq(&[980, 990]));
    /// ```
    pub fn range_by_rank(&self, range: impl RangeBounds<usize>) -> MapIter<'_, K, V> {
        MapIter {
            entries: self.tree.range(clamp(range, self.len())),
        }
    }

    #[cfg(test)]
    pub(crate) fn check(&self)
    where
        K: fmt::Debug,
    {
        crate::tests::check(&self.tree);
    }
}

#[cfg(test)]
impl<K: PartialEq> PartialEq for MaxKey<K> {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

#[cfg(test)]
impl<K: fmt::Debug> fmt::Debug for MaxKey<K> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl<K: Ord + Clone, V: Clone> Clone for RankedMap<K, V> {
    fn clone(&self) -> Self {
        RankedMap {
            tree: self.tree.clone(),
        }
    }
}

impl<K: Ord + Clone, V: Clone> Default for RankedMap<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Ord + Clone + fmt::Debug, V: Clone + fmt::Debug> fmt::Debug for RankedMap<K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(self).finish()
    }
}

impl<K: Ord + Clone, V: Clone + PartialEq> PartialEq for RankedMap<K, V> {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().eq(other)
    }
}

impl<K: Ord + Clone, V: Clone + Eq> Eq for RankedMap<K, V> {}

impl<K: Ord + Clone + Hash, V: Clone + Hash> Hash for RankedMap<K, V> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_usize(self.len());
        self.iter().for_each(|entry| entry.hash(state));
    }
}

impl<K: Ord + Clone, V: Clone> FromIterator<(K, V)> for RankedMap<K, V> {
    /// Sorts the entries and builds the map in bulk. If a key occurs more than
    /// once, the last value wins.
    fn from_iter<I: IntoIterator<Item = (K, V)>>(entries: I) -> Self {
        let mut entries: Vec<_> = entries.into_iter().collect();
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        entries.dedup_by(|next, kept| {
            let same = next.0 == kept.0;
            if same {
                core::mem::swap(&mut next.1, &mut kept.1);
            }
            same
        });
        let entries = entries.into_iter();
        RankedMap {
            tree: entries.map(|(key, value)| Pair { key, value }).collect(),
        }
    }
}

impl<K: Ord + Clone, V: Clone> Extend<(K, V)> for RankedMap<K, V> {
    fn extend<I: IntoIterator<Item = (K, V)>>(&mut self, entries: I) {
        for (key, value) in entries {
            self.insert(key, value);
        }
    }
}

impl<'a, K: Ord + Clone, V: Clone> IntoIterator for &'a RankedMap<K, V> {
    type Item = (&'a K, &'a V);
    type IntoIter = MapIter<'a, K, V>;

    fn into_iter(self) -> MapIter<'a, K, V> {
        self.iter()
    }
}

/// An iterator over entries of a [`RankedMap`], in key order.
///
/// ```
/// use canopy::RankedMap;
/// let map: RankedMap<u32, &str> = [(1, "x"), (2, "y"), (3, "z")].into_iter().collect();
/// let mut iter = map.iter();
/// assert_eq!(iter.next_back(), Some((&3, &"z")));
/// assert_eq!(iter.len(), 2);
/// ```
pub struct MapIter<'a, K: Clone, V: Clone> {
    entries: Iter<'a, Pair<K, V>>,
}

impl<'a, K: Clone, V: Clone> Iterator for MapIter<'a, K, V> {
    type Item = (&'a K, &'a V);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.entries.next().map(|entry| (&entry.key, &entry.value))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.entries.size_hint()
    }

    fn nth(&mut self, n: usize) -> Option<Self::Item> {
        self.entries.nth(n).map(|entry| (&entry.key, &entry.value))
    }
}

impl<K: Clone, V: Clone> DoubleEndedIterator for MapIter<'_, K, V> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        let entry = self.entries.next_back()?;
        Some((&entry.key, &entry.value))
    }
}

impl<K: Clone, V: Clone> ExactSizeIterator for MapIter<'_, K, V> {}
impl<K: Clone, V: Clone> FusedIterator for MapIter<'_, K, V> {}

impl<K: Clone, V: Clone> Clone for MapIter<'_, K, V> {
    fn clone(&self) -> Self {
        MapIter {
            entries: self.entries.clone(),
        }
    }
}

impl<K: Clone + fmt::Debug, V: Clone + fmt::Debug> fmt::Debug for MapIter<'_, K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.clone()).finish()
    }
}

impl<K: Ord + Clone, V: Clone> IntoIterator for RankedMap<K, V> {
    type Item = (K, V);
    type IntoIter = MapIntoIter<K, V>;

    fn into_iter(self) -> MapIntoIter<K, V> {
        MapIntoIter {
            entries: self.tree.into_iter(),
        }
    }
}

/// An iterator that takes the entries out of a [`RankedMap`], in key order.
///
/// ```
/// use canopy::RankedMap;
/// let map: RankedMap<u32, String> = [(2, "y".into()), (1, "x".into())].into_iter().collect();
/// let values: Vec<String> = map.into_iter().map(|(_, value)| value).collect();
/// assert_eq!(values, ["x", "y"]);
/// ```
pub struct MapIntoIter<K: Clone, V: Clone> {
    entries: IntoIter<Pair<K, V>>,
}

impl<K: Clone, V: Clone> Iterator for MapIntoIter<K, V> {
    type Item = (K, V);

    #[inline]
    fn next(&mut self) -> Option<(K, V)> {
        self.entries.next().map(|entry| (entry.key, entry.value))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.entries.size_hint()
    }
}

impl<K: Clone, V: Clone> DoubleEndedIterator for MapIntoIter<K, V> {
    #[inline]
    fn next_back(&mut self) -> Option<(K, V)> {
        let entry = self.entries.next_back()?;
        Some((entry.key, entry.value))
    }
}

impl<K: Clone, V: Clone> ExactSizeIterator for MapIntoIter<K, V> {}
impl<K: Clone, V: Clone> FusedIterator for MapIntoIter<K, V> {}

impl<K: Clone, V: Clone> fmt::Debug for MapIntoIter<K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let len = self.entries.len();
        f.debug_struct("MapIntoIter").field("len", &len).finish()
    }
}
