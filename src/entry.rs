use core::fmt;

use crate::{RankedMap, map::Pair, node::ToItem};

/// The place of a key in a [`RankedMap`], from [`RankedMap::entry`].
///
/// ```
/// use canopy::RankedMap;
/// let mut stock: RankedMap<&str, u32> = [("fig", 2)].into_iter().collect();
/// stock.entry("fig").and_modify(|count| *count += 1).or_insert(1);
/// stock.entry("kiwi").and_modify(|count| *count += 1).or_insert(1);
/// assert!(stock.values().eq(&[3, 1]));
/// ```
pub enum Entry<'a, K: Ord + Clone, V: Clone> {
    /// The key is in the map.
    Occupied(OccupiedEntry<'a, K, V>),
    /// The key is not in the map.
    Vacant(VacantEntry<'a, K, V>),
}

/// An entry whose key is in the map. Part of [`Entry`].
///
/// ```
/// use canopy::{Entry, RankedMap};
/// let mut map: RankedMap<u32, &str> = [(1, "x")].into_iter().collect();
/// if let Entry::Occupied(entry) = map.entry(1) {
///     assert_eq!(entry.remove(), (1, "x"));
/// }
/// assert!(map.is_empty());
/// ```
pub struct OccupiedEntry<'a, K: Ord + Clone, V: Clone> {
    pub(crate) map: &'a mut RankedMap<K, V>,
    /// Always the position of an existing entry.
    pub(crate) index: usize,
}

/// An entry whose key is not in the map. Part of [`Entry`].
///
/// ```
/// use canopy::{Entry, RankedMap};
/// let mut map: RankedMap<u32, &str> = RankedMap::new();
/// if let Entry::Vacant(entry) = map.entry(1) {
///     entry.insert("x");
/// }
/// assert_eq!(map.get(&1), Some(&"x"));
/// ```
pub struct VacantEntry<'a, K: Ord + Clone, V: Clone> {
    pub(crate) map: &'a mut RankedMap<K, V>,
    /// Where the key belongs, at most the length of the map.
    pub(crate) index: usize,
    pub(crate) key: K,
}

impl<'a, K: Ord + Clone, V: Clone> Entry<'a, K, V> {
    /// The key.
    ///
    /// ```
    /// use canopy::RankedMap;
    /// let mut map: RankedMap<u32, ()> = RankedMap::new();
    /// assert_eq!(map.entry(7).key(), &7);
    /// ```
    pub fn key(&self) -> &K {
        match self {
            Entry::Occupied(entry) => entry.key(),
            Entry::Vacant(entry) => entry.key(),
        }
    }

    /// The number of smaller keys in the map.
    ///
    /// ```
    /// use canopy::RankedMap;
    /// let mut map: RankedMap<u32, ()> = [(1, ()), (3, ())].into_iter().collect();
    /// assert_eq!(map.entry(2).rank(), 1);
    /// ```
    pub fn rank(&self) -> usize {
        match self {
            Entry::Occupied(entry) => entry.index,
            Entry::Vacant(entry) => entry.index,
        }
    }

    /// Changes the value if there is one.
    ///
    /// ```
    /// use canopy::RankedMap;
    /// let mut map: RankedMap<u32, u32> = [(1, 5)].into_iter().collect();
    /// map.entry(1).and_modify(|value| *value *= 2);
    /// assert_eq!(map.get(&1), Some(&10));
    /// ```
    pub fn and_modify(mut self, change: impl FnOnce(&mut V)) -> Self {
        if let Entry::Occupied(entry) = &mut self {
            change(entry.get_mut());
        }
        self
    }

    /// The value, after inserting `default` if there is none.
    ///
    /// ```
    /// use canopy::RankedMap;
    /// let mut map: RankedMap<u32, u32> = RankedMap::new();
    /// *map.entry(1).or_insert(5) += 1;
    /// assert_eq!(map.get(&1), Some(&6));
    /// ```
    pub fn or_insert(self, default: V) -> &'a mut V {
        self.or_insert_with(|| default)
    }

    /// The value, after inserting the result of `default` if there is none.
    ///
    /// ```
    /// use canopy::RankedMap;
    /// let mut map: RankedMap<u32, String> = RankedMap::new();
    /// map.entry(1).or_insert_with(|| "x".repeat(3));
    /// assert_eq!(map.get(&1).unwrap(), "xxx");
    /// ```
    pub fn or_insert_with(self, default: impl FnOnce() -> V) -> &'a mut V {
        match self {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(default()),
        }
    }

    /// The value, after inserting `V::default()` if there is none.
    ///
    /// ```
    /// use canopy::RankedMap;
    /// let mut groups: RankedMap<u32, Vec<u32>> = RankedMap::new();
    /// groups.entry(1).or_default().push(10);
    /// assert_eq!(groups.get(&1).unwrap(), &[10]);
    /// ```
    pub fn or_default(self) -> &'a mut V
    where
        V: Default,
    {
        self.or_insert_with(V::default)
    }
}

const EXISTS: &str = "an occupied entry refers to an existing item";

impl<'a, K: Ord + Clone, V: Clone> OccupiedEntry<'a, K, V> {
    fn pair(&self) -> &Pair<K, V> {
        self.map.tree.get(self.index).expect(EXISTS)
    }

    /// The key.
    ///
    /// ```
    /// use canopy::{Entry, RankedMap};
    /// let mut map: RankedMap<u32, &str> = [(1, "x")].into_iter().collect();
    /// if let Entry::Occupied(entry) = map.entry(1) {
    ///     assert_eq!(entry.key(), &1);
    /// # }
    /// ```
    pub fn key(&self) -> &K {
        &self.pair().key
    }

    /// The value.
    ///
    /// ```
    /// use canopy::{Entry, RankedMap};
    /// let mut map: RankedMap<u32, &str> = [(1, "x")].into_iter().collect();
    /// if let Entry::Occupied(entry) = map.entry(1) {
    ///     assert_eq!(entry.get(), &"x");
    /// # }
    /// ```
    pub fn get(&self) -> &V {
        &self.pair().value
    }

    /// Mutable access to the value.
    ///
    /// ```
    /// use canopy::{Entry, RankedMap};
    /// let mut map: RankedMap<u32, &str> = [(1, "x")].into_iter().collect();
    /// if let Entry::Occupied(mut entry) = map.entry(1) {
    ///     *entry.get_mut() = "y";
    ///     assert_eq!(entry.get(), &"y");
    /// # }
    /// ```
    pub fn get_mut(&mut self) -> &mut V {
        let pair = self.map.tree.get_mut(ToItem(self.index));
        &mut pair.expect(EXISTS).value
    }

    /// Mutable access to the value, for as long as the map is borrowed.
    ///
    /// ```
    /// use canopy::{Entry, RankedMap};
    /// let mut map: RankedMap<u32, &str> = [(1, "x")].into_iter().collect();
    /// if let Entry::Occupied(entry) = map.entry(1) {
    ///     let value: &mut &str = entry.into_mut();
    ///     *value = "y";
    /// # }
    /// # assert_eq!(map.get(&1), Some(&"y"));
    /// ```
    pub fn into_mut(self) -> &'a mut V {
        let pair = self.map.tree.get_mut(ToItem(self.index));
        &mut pair.expect(EXISTS).value
    }

    /// Replaces the value and returns the old one.
    ///
    /// ```
    /// use canopy::{Entry, RankedMap};
    /// let mut map: RankedMap<u32, &str> = [(1, "x")].into_iter().collect();
    /// if let Entry::Occupied(mut entry) = map.entry(1) {
    ///     assert_eq!(entry.insert("y"), "x");
    /// # }
    /// ```
    pub fn insert(&mut self, value: V) -> V {
        core::mem::replace(self.get_mut(), value)
    }

    /// Removes the entry from the map and returns it.
    ///
    /// ```
    /// use canopy::{Entry, RankedMap};
    /// let mut map: RankedMap<u32, &str> = [(1, "x")].into_iter().collect();
    /// if let Entry::Occupied(entry) = map.entry(1) {
    ///     assert_eq!(entry.remove(), (1, "x"));
    /// # }
    /// # assert!(map.is_empty());
    /// ```
    pub fn remove(self) -> (K, V) {
        self.map.remove_at(self.index).expect(EXISTS)
    }
}

impl<'a, K: Ord + Clone, V: Clone> VacantEntry<'a, K, V> {
    /// The key that would be inserted.
    ///
    /// ```
    /// use canopy::{Entry, RankedMap};
    /// let mut map: RankedMap<u32, &str> = RankedMap::new();
    /// let Entry::Vacant(entry) = map.entry(1) else { panic!() };
    /// assert_eq!(entry.key(), &1);
    /// ```
    pub fn key(&self) -> &K {
        &self.key
    }

    /// Inserts the key with a value, and returns access to the value.
    ///
    /// ```
    /// use canopy::{Entry, RankedMap};
    /// let mut map: RankedMap<u32, u32> = RankedMap::new();
    /// if let Entry::Vacant(entry) = map.entry(1) {
    ///     *entry.insert(5) += 1;
    /// }
    /// assert_eq!(map.get(&1), Some(&6));
    /// ```
    pub fn insert(self, value: V) -> &'a mut V {
        let key = self.key;
        let inserted = self.map.tree.insert(self.index, Pair { key, value });
        debug_assert!(inserted.is_ok());
        OccupiedEntry {
            map: self.map,
            index: self.index,
        }
        .into_mut()
    }
}

impl<K: Ord + Clone + fmt::Debug, V: Clone + fmt::Debug> fmt::Debug for Entry<'_, K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Entry::Occupied(entry) => entry.fmt(f),
            Entry::Vacant(entry) => entry.fmt(f),
        }
    }
}

impl<K: Ord + Clone + fmt::Debug, V: Clone + fmt::Debug> fmt::Debug for OccupiedEntry<'_, K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OccupiedEntry")
            .field("key", self.key())
            .field("value", self.get())
            .finish()
    }
}

impl<K: Ord + Clone + fmt::Debug, V: Clone> fmt::Debug for VacantEntry<'_, K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("VacantEntry").field(&self.key).finish()
    }
}
