use core::{borrow::Borrow, fmt, iter::FusedIterator, ops::RangeBounds};

use crate::{MapIntoIter, MapIter, RankedMap};

/// A sorted set that knows the position of every element.
///
/// This is a [`RankedMap`] without values. Everything is `O(log n)` unless noted
/// otherwise, and cloning is `O(1)`.
///
/// ```
/// use canopy::RankedSet;
/// let mut latencies: RankedSet<u32> = (1..=100).collect();
/// latencies.insert(250);
/// let p99 = latencies.select(latencies.len() * 99 / 100);
/// assert_eq!(p99, Some(&100));
/// ```
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct RankedSet<T: Ord + Clone> {
    map: RankedMap<T, ()>,
}

impl<T: Ord + Clone> RankedSet<T> {
    /// Creates an empty set. Does not allocate.
    ///
    /// ```
    /// use canopy::RankedSet;
    /// assert!(RankedSet::<u32>::new().is_empty());
    /// ```
    pub const fn new() -> Self {
        RankedSet {
            map: RankedMap::new(),
        }
    }

    /// The number of elements, in `O(1)`.
    ///
    /// ```
    /// use canopy::RankedSet;
    /// let set: RankedSet<u32> = [30, 10, 20].into_iter().collect();
    /// assert_eq!(set.len(), 3);
    /// ```
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Whether there are no elements.
    ///
    /// ```
    /// use canopy::RankedSet;
    /// let set: RankedSet<u32> = [30, 10, 20].into_iter().collect();
    /// assert!(!set.is_empty());
    /// ```
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Removes all elements.
    ///
    /// ```
    /// use canopy::RankedSet;
    /// let mut set: RankedSet<u32> = [30, 10, 20].into_iter().collect();
    /// set.clear();
    /// assert!(set.is_empty());
    /// ```
    pub fn clear(&mut self) {
        self.map.clear();
    }

    /// Whether `value` is present.
    ///
    /// ```
    /// use canopy::RankedSet;
    /// let set: RankedSet<u32> = [30, 10, 20].into_iter().collect();
    /// assert!(set.contains(&10));
    /// ```
    pub fn contains<Q: Ord + ?Sized>(&self, value: &Q) -> bool
    where
        T: Borrow<Q>,
    {
        self.map.contains_key(value)
    }

    /// Adds an element. Returns false, changing nothing, if it was present.
    ///
    /// ```
    /// use canopy::RankedSet;
    /// let mut set: RankedSet<u32> = [30, 10, 20].into_iter().collect();
    /// assert!(set.insert(15));
    /// assert!(!set.insert(15));
    /// ```
    pub fn insert(&mut self, value: T) -> bool {
        self.map.insert(value, ()).is_none()
    }

    /// Removes an element. Returns whether it was present.
    ///
    /// ```
    /// use canopy::RankedSet;
    /// let mut set: RankedSet<u32> = [30, 10, 20].into_iter().collect();
    /// assert!(set.remove(&10));
    /// assert!(!set.remove(&10));
    /// ```
    pub fn remove<Q: Ord + ?Sized>(&mut self, value: &Q) -> bool
    where
        T: Borrow<Q>,
    {
        self.map.remove(value).is_some()
    }

    /// Removes the element at position `rank`.
    ///
    /// ```
    /// use canopy::RankedSet;
    /// let mut set: RankedSet<u32> = [30, 10, 20].into_iter().collect();
    /// assert_eq!(set.remove_at(1), Some(20));
    /// ```
    pub fn remove_at(&mut self, rank: usize) -> Option<T> {
        self.map.remove_at(rank).map(|(value, ())| value)
    }

    /// The number of elements less than `value`, which need not be present.
    ///
    /// ```
    /// use canopy::RankedSet;
    /// let set: RankedSet<u32> = [30, 10, 20].into_iter().collect();
    /// assert_eq!(set.rank(&25), 2);
    /// ```
    pub fn rank<Q: Ord + ?Sized>(&self, value: &Q) -> usize
    where
        T: Borrow<Q>,
    {
        self.map.rank(value)
    }

    /// The element at position `rank`, counting from the smallest.
    ///
    /// ```
    /// use canopy::RankedSet;
    /// let set: RankedSet<u32> = [30, 10, 20].into_iter().collect();
    /// assert_eq!(set.select(1), Some(&20));
    /// ```
    pub fn select(&self, rank: usize) -> Option<&T> {
        self.map.select(rank).map(|(value, ())| value)
    }

    /// The smallest element.
    ///
    /// ```
    /// use canopy::RankedSet;
    /// let set: RankedSet<u32> = [30, 10, 20].into_iter().collect();
    /// assert_eq!(set.first(), Some(&10));
    /// ```
    pub fn first(&self) -> Option<&T> {
        self.map.first().map(|(value, ())| value)
    }

    /// The largest element.
    ///
    /// ```
    /// use canopy::RankedSet;
    /// let set: RankedSet<u32> = [30, 10, 20].into_iter().collect();
    /// assert_eq!(set.last(), Some(&30));
    /// ```
    pub fn last(&self) -> Option<&T> {
        self.map.last().map(|(value, ())| value)
    }

    /// Removes and returns the smallest element.
    ///
    /// ```
    /// use canopy::RankedSet;
    /// let mut set: RankedSet<u32> = [30, 10, 20].into_iter().collect();
    /// assert_eq!(set.pop_first(), Some(10));
    /// ```
    pub fn pop_first(&mut self) -> Option<T> {
        self.remove_at(0)
    }

    /// Removes and returns the largest element.
    ///
    /// ```
    /// use canopy::RankedSet;
    /// let mut set: RankedSet<u32> = [30, 10, 20].into_iter().collect();
    /// assert_eq!(set.pop_last(), Some(30));
    /// ```
    pub fn pop_last(&mut self) -> Option<T> {
        self.map.pop_last().map(|(value, ())| value)
    }

    /// Moves the elements from `value` onwards into a new set.
    ///
    /// ```
    /// use canopy::RankedSet;
    /// let mut set: RankedSet<u32> = [30, 10, 20].into_iter().collect();
    /// let high = set.split_off(&20);
    /// assert!(high.iter().eq(&[20, 30]));
    /// assert!(set.iter().eq(&[10]));
    /// ```
    pub fn split_off<Q: Ord + ?Sized>(&mut self, value: &Q) -> Self
    where
        T: Borrow<Q>,
    {
        RankedSet {
            map: self.map.split_off(value),
        }
    }

    /// Moves all elements of `other` into this set. See [`RankedMap::append`] for
    /// the cost.
    ///
    /// ```
    /// use canopy::RankedSet;
    /// let mut set: RankedSet<u32> = [30, 10, 20].into_iter().collect();
    /// set.append([20, 40].into_iter().collect());
    /// assert!(set.iter().eq(&[10, 20, 30, 40]));
    /// ```
    pub fn append(&mut self, other: Self) {
        self.map.append(other.map);
    }

    /// Keeps only the elements for which `keep` returns true, in `O(n)`.
    ///
    /// ```
    /// use canopy::RankedSet;
    /// let mut set: RankedSet<u32> = [30, 10, 20].into_iter().collect();
    /// set.retain(|value| *value > 10);
    /// assert!(set.iter().eq(&[20, 30]));
    /// ```
    pub fn retain(&mut self, mut keep: impl FnMut(&T) -> bool) {
        self.map.retain(|value, ()| keep(value));
    }

    /// Removes the elements in `range` and returns them, in `O(log n)`.
    ///
    /// ```
    /// use canopy::RankedSet;
    /// let mut set: RankedSet<u32> = [30, 10, 20].into_iter().collect();
    /// let removed = set.remove_range(..&25);
    /// assert!(removed.iter().eq(&[10, 20]));
    /// ```
    pub fn remove_range<'q, Q: Ord + ?Sized + 'q>(&mut self, range: impl RangeBounds<&'q Q>) -> Self
    where
        T: Borrow<Q>,
    {
        RankedSet {
            map: self.map.remove_range(range),
        }
    }

    /// Iterates over the elements in order.
    ///
    /// ```
    /// use canopy::RankedSet;
    /// let set: RankedSet<u32> = [30, 10, 20].into_iter().collect();
    /// assert!(set.iter().eq(&[10, 20, 30]));
    /// ```
    pub fn iter(&self) -> SetIter<'_, T> {
        SetIter {
            entries: self.map.iter(),
        }
    }

    /// Iterates over the elements in `range`, which is empty if it ends before it
    /// starts. `set.range(a..b).len()` counts elements in `O(log n)`.
    ///
    /// ```
    /// use canopy::RankedSet;
    /// let set: RankedSet<u32> = [30, 10, 20].into_iter().collect();
    /// assert!(set.range(&15..).eq(&[20, 30]));
    /// ```
    pub fn range<'q, Q: Ord + ?Sized + 'q>(&self, range: impl RangeBounds<&'q Q>) -> SetIter<'_, T>
    where
        T: Borrow<Q>,
    {
        SetIter {
            entries: self.map.range(range),
        }
    }

    /// Iterates over the elements at a range of positions. Positions that are out
    /// of bounds are ignored.
    ///
    /// ```
    /// use canopy::RankedSet;
    /// let set: RankedSet<u32> = [30, 10, 20].into_iter().collect();
    /// assert!(set.range_by_rank(1..9).eq(&[20, 30]));
    /// ```
    pub fn range_by_rank(&self, range: impl RangeBounds<usize>) -> SetIter<'_, T> {
        SetIter {
            entries: self.map.range_by_rank(range),
        }
    }
}

impl<T: Ord + Clone> Default for RankedSet<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Ord + Clone + fmt::Debug> fmt::Debug for RankedSet<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_set().entries(self).finish()
    }
}

impl<T: Ord + Clone> FromIterator<T> for RankedSet<T> {
    /// Sorts the elements and builds the set in bulk.
    fn from_iter<I: IntoIterator<Item = T>>(values: I) -> Self {
        RankedSet {
            map: values.into_iter().map(|value| (value, ())).collect(),
        }
    }
}

impl<T: Ord + Clone> Extend<T> for RankedSet<T> {
    fn extend<I: IntoIterator<Item = T>>(&mut self, values: I) {
        self.map.extend(values.into_iter().map(|value| (value, ())));
    }
}

impl<'a, T: Ord + Clone> IntoIterator for &'a RankedSet<T> {
    type Item = &'a T;
    type IntoIter = SetIter<'a, T>;

    fn into_iter(self) -> SetIter<'a, T> {
        self.iter()
    }
}

impl<T: Ord + Clone> IntoIterator for RankedSet<T> {
    type Item = T;
    type IntoIter = SetIntoIter<T>;

    fn into_iter(self) -> SetIntoIter<T> {
        SetIntoIter {
            entries: self.map.into_iter(),
        }
    }
}

/// An iterator over the elements of a [`RankedSet`], in order.
///
/// ```
/// use canopy::RankedSet;
/// let set: RankedSet<u32> = [2, 1].into_iter().collect();
/// assert_eq!(set.iter().next_back(), Some(&2));
/// ```
pub struct SetIter<'a, T: Clone> {
    entries: MapIter<'a, T, ()>,
}

impl<'a, T: Clone> Iterator for SetIter<'a, T> {
    type Item = &'a T;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.entries.next().map(|(value, _)| value)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.entries.size_hint()
    }

    fn nth(&mut self, n: usize) -> Option<Self::Item> {
        self.entries.nth(n).map(|(value, _)| value)
    }
}

impl<'a, T: Clone> DoubleEndedIterator for SetIter<'a, T> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        self.entries.next_back().map(|(value, _)| value)
    }
}

impl<'a, T: Clone> ExactSizeIterator for SetIter<'a, T> {}
impl<'a, T: Clone> FusedIterator for SetIter<'a, T> {}

impl<T: Clone> Clone for SetIter<'_, T> {
    fn clone(&self) -> Self {
        SetIter {
            entries: self.entries.clone(),
        }
    }
}

impl<T: Clone + fmt::Debug> fmt::Debug for SetIter<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.clone()).finish()
    }
}

/// An iterator that takes the elements out of a [`RankedSet`], in order.
///
/// ```
/// use canopy::RankedSet;
/// let set: RankedSet<u32> = [2, 1].into_iter().collect();
/// assert_eq!(set.into_iter().collect::<Vec<_>>(), [1, 2]);
/// ```
pub struct SetIntoIter<T: Clone> {
    entries: MapIntoIter<T, ()>,
}

impl<T: Clone> Iterator for SetIntoIter<T> {
    type Item = T;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.entries.next().map(|(value, _)| value)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.entries.size_hint()
    }

    fn nth(&mut self, n: usize) -> Option<Self::Item> {
        self.entries.nth(n).map(|(value, _)| value)
    }
}

impl<T: Clone> DoubleEndedIterator for SetIntoIter<T> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        self.entries.next_back().map(|(value, _)| value)
    }
}

impl<T: Clone> ExactSizeIterator for SetIntoIter<T> {}
impl<T: Clone> FusedIterator for SetIntoIter<T> {}

impl<T: Clone> fmt::Debug for SetIntoIter<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let len = self.entries.len();
        f.debug_struct("SetIntoIter").field("len", &len).finish()
    }
}
