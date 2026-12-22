use core::{
    fmt,
    hash::{Hash, Hasher},
    ops::{Bound, Range, RangeBounds},
};

use crate::{
    Dimension, IntoIter, Item, Iter,
    node::{Child, Node, Path, Root, Route, ToGap, ToItem, child_at},
};

/// An ordered sequence of items that caches a summary of every subtree.
///
/// Accessing, inserting, removing, seeking and splitting are `O(log n)`.
/// Cloning is `O(1)`; the clones share nodes until one of them changes.
///
/// ```
/// # use canopy::{Item, SumTree, Summary};
/// # #[derive(Clone, Default, Debug, PartialEq)] struct Total(u32);
/// # impl Summary for Total { fn add(&mut self, next: &Self) { self.0 += next.0; } }
/// # #[derive(Clone, Debug, PartialEq)] struct Num(u32);
/// # impl Item for Num { type Summary = Total; fn summary(&self) -> Total { Total(self.0) } }
/// let mut tree: SumTree<Num> = [Num(1), Num(2), Num(3)].into_iter().collect();
/// let snapshot = tree.clone();
/// tree.push(Num(4));
/// assert_eq!(tree.summary(), Total(10));
/// assert_eq!(snapshot.summary(), Total(6));
/// ```
pub struct SumTree<T: Item> {
    root: Option<Root<T>>,
}

/// The error returned when an index is past the end of a tree.
///
/// ```
/// # use canopy::{Item, SumTree, Summary};
/// # #[derive(Clone, Default, Debug, PartialEq)] struct Total(u32);
/// # impl Summary for Total { fn add(&mut self, next: &Self) { self.0 += next.0; } }
/// # #[derive(Clone, Debug, PartialEq)] struct Num(u32);
/// # impl Item for Num { type Summary = Total; fn summary(&self) -> Total { Total(self.0) } }
/// let mut tree = SumTree::new();
/// let error = tree.insert(1, Num(7)).unwrap_err();
/// assert_eq!((error.index, error.len), (1, 0));
/// assert_eq!(error.to_string(), "index 1 is out of bounds for a tree of length 0");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OutOfBounds {
    /// The rejected index.
    pub index: usize,
    /// The length of the tree at the time.
    pub len: usize,
}

impl fmt::Display for OutOfBounds {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "index {} is out of bounds for a tree of length {}",
            self.index, self.len
        )
    }
}

impl core::error::Error for OutOfBounds {}

/// Where [`SumTree::seek`] stopped.
///
/// ```
/// # use canopy::{Item, SumTree, Summary};
/// # #[derive(Clone, Default, Debug, PartialEq)] struct Total(u32);
/// # impl Summary for Total { fn add(&mut self, next: &Self) { self.0 += next.0; } }
/// # #[derive(Clone, Debug, PartialEq)] struct Num(u32);
/// # impl Item for Num { type Summary = Total; fn summary(&self) -> Total { Total(self.0) } }
/// let tree: SumTree<Num> = [Num(5), Num(5)].into_iter().collect();
/// let hit = tree.seek(|end: &Total| end.0 > 7);
/// assert_eq!((hit.index, hit.start, hit.item), (1, Total(5), Some(&Num(5))));
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Seek<'a, T, D> {
    /// The index of the item, or the length of the tree if there is none.
    pub index: usize,
    /// The total of everything before the item.
    pub start: D,
    /// The item, or `None` if the predicate never held.
    pub item: Option<&'a T>,
}

/// Resolves a range against `len`, clamping it to what exists.
pub(crate) fn clamp(range: impl RangeBounds<usize>, len: usize) -> Range<usize> {
    let end = match range.end_bound() {
        Bound::Included(&end) => end.saturating_add(1).min(len),
        Bound::Excluded(&end) => end.min(len),
        Bound::Unbounded => len,
    };
    let start = match range.start_bound() {
        Bound::Included(&start) => start,
        Bound::Excluded(&start) => start.saturating_add(1),
        Bound::Unbounded => 0,
    };
    start.min(end)..end
}

/// Extends `start` over entries for as long as `reached` does not hold, and
/// returns the position of the entry that reaches it, or the length if none does.
///
/// `reached` is monotonic, so whole blocks can be skipped with a single call.
#[inline]
fn scan<E, D: Clone>(
    entries: &[E],
    start: &mut D,
    add: impl Fn(&mut D, &E),
    mut reached: impl FnMut(&D) -> bool,
) -> usize {
    const BLOCK: usize = 8;
    for (block, entries) in entries.chunks(BLOCK).enumerate() {
        let mut end = start.clone();
        for entry in entries {
            add(&mut end, entry);
        }
        if !reached(&end) {
            *start = end;
            continue;
        }
        // It is in this block, and if it is not an earlier entry, it is the last.
        let last = entries.len() - 1;
        for (i, entry) in entries[..last].iter().enumerate() {
            let mut end = start.clone();
            add(&mut end, entry);
            if reached(&end) {
                return block * BLOCK + i;
            }
            *start = end;
        }
        return block * BLOCK + last;
    }
    entries.len()
}

impl<T: Item> SumTree<T> {
    /// Creates an empty tree. Does not allocate.
    ///
    /// ```
    /// # use canopy::{Item, SumTree, Summary};
    /// # #[derive(Clone, Default, Debug, PartialEq)] struct Total(u32);
    /// # impl Summary for Total { fn add(&mut self, next: &Self) { self.0 += next.0; } }
    /// # #[derive(Clone, Debug, PartialEq)] struct Num(u32);
    /// # impl Item for Num { type Summary = Total; fn summary(&self) -> Total { Total(self.0) } }
    /// assert!(SumTree::<Num>::new().is_empty());
    /// ```
    pub const fn new() -> Self {
        SumTree { root: None }
    }

    /// The number of items.
    ///
    /// ```
    /// # use canopy::{Item, SumTree, Summary};
    /// # #[derive(Clone, Default, Debug, PartialEq)] struct Total(u32);
    /// # impl Summary for Total { fn add(&mut self, next: &Self) { self.0 += next.0; } }
    /// # #[derive(Clone, Debug, PartialEq)] struct Num(u32);
    /// # impl Item for Num { type Summary = Total; fn summary(&self) -> Total { Total(self.0) } }
    /// let tree: SumTree<Num> = (0..100).map(Num).collect();
    /// assert_eq!(tree.len(), 100);
    /// ```
    pub fn len(&self) -> usize {
        self.root.as_ref().map_or(0, |root| root.child.len)
    }

    /// Whether there are no items.
    ///
    /// ```
    /// # use canopy::{Item, SumTree, Summary};
    /// # #[derive(Clone, Default, Debug, PartialEq)] struct Total(u32);
    /// # impl Summary for Total { fn add(&mut self, next: &Self) { self.0 += next.0; } }
    /// # #[derive(Clone, Debug, PartialEq)] struct Num(u32);
    /// # impl Item for Num { type Summary = Total; fn summary(&self) -> Total { Total(self.0) } }
    /// let mut tree = SumTree::new();
    /// assert!(tree.is_empty());
    /// tree.push(Num(1));
    /// assert!(!tree.is_empty());
    /// ```
    pub fn is_empty(&self) -> bool {
        self.root.is_none()
    }

    /// Removes all items.
    ///
    /// ```
    /// # use canopy::{Item, SumTree, Summary};
    /// # #[derive(Clone, Default, Debug, PartialEq)] struct Total(u32);
    /// # impl Summary for Total { fn add(&mut self, next: &Self) { self.0 += next.0; } }
    /// # #[derive(Clone, Debug, PartialEq)] struct Num(u32);
    /// # impl Item for Num { type Summary = Total; fn summary(&self) -> Total { Total(self.0) } }
    /// let mut tree: SumTree<Num> = (0..100).map(Num).collect();
    /// tree.clear();
    /// assert!(tree.is_empty());
    /// ```
    pub fn clear(&mut self) {
        self.root = None;
    }

    /// The summary of all items, in `O(1)`.
    ///
    /// ```
    /// # use canopy::{Item, SumTree, Summary};
    /// # #[derive(Clone, Default, Debug, PartialEq)] struct Total(u32);
    /// # impl Summary for Total { fn add(&mut self, next: &Self) { self.0 += next.0; } }
    /// # #[derive(Clone, Debug, PartialEq)] struct Num(u32);
    /// # impl Item for Num { type Summary = Total; fn summary(&self) -> Total { Total(self.0) } }
    /// let tree: SumTree<Num> = [Num(1), Num(2)].into_iter().collect();
    /// assert_eq!(tree.summary(), Total(3));
    /// ```
    pub fn summary(&self) -> T::Summary {
        self.root
            .as_ref()
            .map(|root| root.child.summary.clone())
            .unwrap_or_default()
    }

    /// The total of the items in `range`, in `O(log n)`.
    ///
    /// The parts of the range that are out of bounds are ignored.
    ///
    /// ```
    /// # use canopy::{Item, SumTree, Summary};
    /// # #[derive(Clone, Default, Debug, PartialEq)] struct Total(u32);
    /// # impl Summary for Total { fn add(&mut self, next: &Self) { self.0 += next.0; } }
    /// # #[derive(Clone, Debug, PartialEq)] struct Num(u32);
    /// # impl Item for Num { type Summary = Total; fn summary(&self) -> Total { Total(self.0) } }
    /// let tree: SumTree<Num> = (0..100).map(Num).collect();
    /// assert_eq!(tree.summary_of::<Total>(1..4), Total(1 + 2 + 3));
    /// assert_eq!(tree.summary_of::<Total>(98..500), Total(98 + 99));
    /// ```
    pub fn summary_of<D: Dimension<T::Summary>>(&self, range: impl RangeBounds<usize>) -> D {
        fn visit<T: Item, D: Dimension<T::Summary>>(
            child: &Child<T>,
            range: Range<usize>,
            total: &mut D,
        ) {
            if range.is_empty() {
                return;
            }
            if range == (0..child.len) {
                return total.add_summary(&child.summary);
            }
            match &*child.node {
                Node::Leaf(items) => total.add_summary(&T::summarize(&items[range])),
                Node::Inner(children) => {
                    let mut offset = 0;
                    for child in children {
                        if offset >= range.end {
                            break;
                        }
                        let start = range.start.saturating_sub(offset).min(child.len);
                        let end = (range.end - offset).min(child.len);
                        visit(child, start..end, total);
                        offset += child.len;
                    }
                }
            }
        }
        let mut total = D::default();
        if let Some(root) = &self.root {
            visit(&root.child, clamp(range, root.child.len), &mut total);
        }
        total
    }

    /// The item at `index`.
    ///
    /// ```
    /// # use canopy::{Item, SumTree, Summary};
    /// # #[derive(Clone, Default, Debug, PartialEq)] struct Total(u32);
    /// # impl Summary for Total { fn add(&mut self, next: &Self) { self.0 += next.0; } }
    /// # #[derive(Clone, Debug, PartialEq)] struct Num(u32);
    /// # impl Item for Num { type Summary = Total; fn summary(&self) -> Total { Total(self.0) } }
    /// let tree: SumTree<Num> = (0..100).map(Num).collect();
    /// assert_eq!(tree.get(42), Some(&Num(42)));
    /// assert_eq!(tree.get(100), None);
    /// ```
    pub fn get(&self, mut index: usize) -> Option<&T> {
        let root = &self.root.as_ref()?.child;
        if index >= root.len {
            return None;
        }
        let mut node = &*root.node;
        loop {
            match node {
                Node::Leaf(items) => return items.get(index),
                Node::Inner(children) => {
                    let (i, rest) = child_at(children, index, false);
                    node = &children[i].node;
                    index = rest;
                }
            }
        }
    }

    /// The first item.
    ///
    /// ```
    /// # use canopy::{Item, SumTree, Summary};
    /// # #[derive(Clone, Default, Debug, PartialEq)] struct Total(u32);
    /// # impl Summary for Total { fn add(&mut self, next: &Self) { self.0 += next.0; } }
    /// # #[derive(Clone, Debug, PartialEq)] struct Num(u32);
    /// # impl Item for Num { type Summary = Total; fn summary(&self) -> Total { Total(self.0) } }
    /// let tree: SumTree<Num> = (0..100).map(Num).collect();
    /// assert_eq!(tree.first(), Some(&Num(0)));
    /// ```
    pub fn first(&self) -> Option<&T> {
        self.get(0)
    }

    /// The last item.
    ///
    /// ```
    /// # use canopy::{Item, SumTree, Summary};
    /// # #[derive(Clone, Default, Debug, PartialEq)] struct Total(u32);
    /// # impl Summary for Total { fn add(&mut self, next: &Self) { self.0 += next.0; } }
    /// # #[derive(Clone, Debug, PartialEq)] struct Num(u32);
    /// # impl Item for Num { type Summary = Total; fn summary(&self) -> Total { Total(self.0) } }
    /// let tree: SumTree<Num> = (0..100).map(Num).collect();
    /// assert_eq!(tree.last(), Some(&Num(99)));
    /// ```
    pub fn last(&self) -> Option<&T> {
        self.get(self.len().checked_sub(1)?)
    }

    /// Finds the first item for which `reached` holds, where `reached` is given
    /// the total of all items up to *and including* that item.
    ///
    /// `reached` must be monotonic: once true for some total, it must be true
    /// for every later one. Otherwise some item is found, but not necessarily
    /// the first.
    ///
    /// ```
    /// # use canopy::{Item, SumTree, Summary};
    /// # #[derive(Clone, Default, Debug, PartialEq)] struct Total(u32);
    /// # impl Summary for Total { fn add(&mut self, next: &Self) { self.0 += next.0; } }
    /// # #[derive(Clone, Debug, PartialEq)] struct Num(u32);
    /// # impl Item for Num { type Summary = Total; fn summary(&self) -> Total { Total(self.0) } }
    /// // Three intervals: 0..10, 10..15 and 15..35.
    /// let tree: SumTree<Num> = [Num(10), Num(5), Num(20)].into_iter().collect();
    ///
    /// // `>` finds the interval containing a position.
    /// let hit = tree.seek(|end: &Total| end.0 > 10);
    /// assert_eq!((hit.index, hit.start), (1, Total(10)));
    ///
    /// let miss = tree.seek(|end: &Total| end.0 > 99);
    /// assert_eq!((miss.index, miss.start, miss.item), (3, Total(35), None));
    /// ```
    pub fn seek<D: Dimension<T::Summary>>(
        &self,
        mut reached: impl FnMut(&D) -> bool,
    ) -> Seek<'_, T, D> {
        let mut start = D::default();
        let Some(root) = &self.root else {
            let (index, item) = (0, None);
            return Seek { index, start, item };
        };
        let mut index = 0;
        let mut node = &*root.child.node;
        loop {
            match node {
                Node::Leaf(items) => {
                    let add = |total: &mut D, item: &T| total.add_summary(&item.summary());
                    let i = scan(items, &mut start, add, &mut reached);
                    let (index, item) = (index + i, items.get(i));
                    return Seek { index, start, item };
                }
                Node::Inner(children) => {
                    let add = |total: &mut D, child: &Child<T>| total.add_summary(&child.summary);
                    let i = scan(children, &mut start, add, &mut reached);
                    index += children[..i].iter().map(|child| child.len).sum::<usize>();
                    let Some(child) = children.get(i) else {
                        let item = None;
                        return Seek { index, start, item };
                    };
                    node = &child.node;
                }
            }
        }
    }

    /// Appends an item.
    ///
    /// ```
    /// # use canopy::{Item, SumTree, Summary};
    /// # #[derive(Clone, Default, Debug, PartialEq)] struct Total(u32);
    /// # impl Summary for Total { fn add(&mut self, next: &Self) { self.0 += next.0; } }
    /// # #[derive(Clone, Debug, PartialEq)] struct Num(u32);
    /// # impl Item for Num { type Summary = Total; fn summary(&self) -> Total { Total(self.0) } }
    /// let mut tree = SumTree::new();
    /// tree.push(Num(1));
    /// tree.push(Num(2));
    /// assert_eq!(tree.last(), Some(&Num(2)));
    /// ```
    pub fn push(&mut self, item: T) {
        match &mut self.root {
            Some(root) => {
                let sibling = root.child.push(item);
                root.grow(sibling, true);
            }
            None => self.root = Root::from_items(alloc::vec![item]),
        }
    }

    /// Removes and returns the last item.
    ///
    /// ```
    /// # use canopy::{Item, SumTree, Summary};
    /// # #[derive(Clone, Default, Debug, PartialEq)] struct Total(u32);
    /// # impl Summary for Total { fn add(&mut self, next: &Self) { self.0 += next.0; } }
    /// # #[derive(Clone, Debug, PartialEq)] struct Num(u32);
    /// # impl Item for Num { type Summary = Total; fn summary(&self) -> Total { Total(self.0) } }
    /// let mut tree: SumTree<Num> = [Num(1), Num(2)].into_iter().collect();
    /// assert_eq!(tree.pop(), Some(Num(2)));
    /// ```
    pub fn pop(&mut self) -> Option<T> {
        self.remove(self.len().checked_sub(1)?)
    }

    /// Inserts an item before the one at `index`, or at the end if `index`
    /// equals the length.
    ///
    /// # Errors
    ///
    /// If `index` is greater than the length. The item is dropped.
    ///
    /// ```
    /// # use canopy::{Item, SumTree, Summary};
    /// # #[derive(Clone, Default, Debug, PartialEq)] struct Total(u32);
    /// # impl Summary for Total { fn add(&mut self, next: &Self) { self.0 += next.0; } }
    /// # #[derive(Clone, Debug, PartialEq)] struct Num(u32);
    /// # impl Item for Num { type Summary = Total; fn summary(&self) -> Total { Total(self.0) } }
    /// let mut tree: SumTree<Num> = [Num(1), Num(3)].into_iter().collect();
    /// tree.insert(1, Num(2))?;
    /// assert!(tree.iter().eq(&[Num(1), Num(2), Num(3)]));
    /// assert!(tree.insert(9, Num(9)).is_err());
    /// # Ok::<(), canopy::OutOfBounds>(())
    /// ```
    pub fn insert(&mut self, index: usize, item: T) -> Result<(), OutOfBounds> {
        self.check(index)?;
        self.insert_at(ToGap(index), item);
        Ok(())
    }

    /// Removes and returns the item at `index`.
    ///
    /// ```
    /// # use canopy::{Item, SumTree, Summary};
    /// # #[derive(Clone, Default, Debug, PartialEq)] struct Total(u32);
    /// # impl Summary for Total { fn add(&mut self, next: &Self) { self.0 += next.0; } }
    /// # #[derive(Clone, Debug, PartialEq)] struct Num(u32);
    /// # impl Item for Num { type Summary = Total; fn summary(&self) -> Total { Total(self.0) } }
    /// let mut tree: SumTree<Num> = (0..3).map(Num).collect();
    /// assert_eq!(tree.remove(1), Some(Num(1)));
    /// assert_eq!(tree.remove(2), None);
    /// ```
    pub fn remove(&mut self, index: usize) -> Option<T> {
        if index >= self.len() {
            return None;
        }
        self.remove_at(ToItem(index))
    }

    /// Replaces the item at `index`, returning the old one. If there is none,
    /// nothing happens and `item` is dropped.
    ///
    /// ```
    /// # use canopy::{Item, SumTree, Summary};
    /// # #[derive(Clone, Default, Debug, PartialEq)] struct Total(u32);
    /// # impl Summary for Total { fn add(&mut self, next: &Self) { self.0 += next.0; } }
    /// # #[derive(Clone, Debug, PartialEq)] struct Num(u32);
    /// # impl Item for Num { type Summary = Total; fn summary(&self) -> Total { Total(self.0) } }
    /// let mut tree: SumTree<Num> = (0..3).map(Num).collect();
    /// assert_eq!(tree.replace(1, Num(10)), Some(Num(1)));
    /// assert_eq!(tree.summary(), Total(12));
    /// ```
    pub fn replace(&mut self, index: usize, item: T) -> Option<T> {
        self.update(index, |old| core::mem::replace(old, item))
    }

    /// Edits the item at `index` in place, then updates the summaries. Returns
    /// `None` without calling `f` if there is no such item.
    ///
    /// ```
    /// # use canopy::{Item, SumTree, Summary};
    /// # #[derive(Clone, Default, Debug, PartialEq)] struct Total(u32);
    /// # impl Summary for Total { fn add(&mut self, next: &Self) { self.0 += next.0; } }
    /// # #[derive(Clone, Debug, PartialEq)] struct Num(u32);
    /// # impl Item for Num { type Summary = Total; fn summary(&self) -> Total { Total(self.0) } }
    /// let mut tree: SumTree<Num> = (0..3).map(Num).collect();
    /// tree.update(1, |num| num.0 += 5);
    /// assert_eq!(tree.summary(), Total(8));
    /// ```
    pub fn update<R>(&mut self, index: usize, f: impl FnOnce(&mut T) -> R) -> Option<R> {
        let root = self.root.as_mut()?;
        (index < root.child.len).then(|| root.child.update(&mut ToItem(index), f))
    }

    /// Moves all of `other` to the end of this tree, in `O(log n)`.
    ///
    /// ```
    /// # use canopy::{Item, SumTree, Summary};
    /// # #[derive(Clone, Default, Debug, PartialEq)] struct Total(u32);
    /// # impl Summary for Total { fn add(&mut self, next: &Self) { self.0 += next.0; } }
    /// # #[derive(Clone, Debug, PartialEq)] struct Num(u32);
    /// # impl Item for Num { type Summary = Total; fn summary(&self) -> Total { Total(self.0) } }
    /// let mut tree: SumTree<Num> = (0..50).map(Num).collect();
    /// tree.append((50..100).map(Num).collect());
    /// assert!(tree.iter().map(|num| num.0).eq(0..100));
    /// ```
    pub fn append(&mut self, other: Self) {
        self.root = Root::join(self.root.take(), other.root);
    }

    /// Splits the tree in two, in `O(log n)`. `self` keeps the items before
    /// `index`; the rest is returned.
    ///
    /// Combined with `O(1)` clones, this also extracts any slice of a tree
    /// without copying its items.
    ///
    /// # Errors
    ///
    /// If `index` is greater than the length. The tree is left unchanged.
    ///
    /// ```
    /// # use canopy::{Item, SumTree, Summary};
    /// # #[derive(Clone, Default, Debug, PartialEq)] struct Total(u32);
    /// # impl Summary for Total { fn add(&mut self, next: &Self) { self.0 += next.0; } }
    /// # #[derive(Clone, Debug, PartialEq)] struct Num(u32);
    /// # impl Item for Num { type Summary = Total; fn summary(&self) -> Total { Total(self.0) } }
    /// let mut tree: SumTree<Num> = (0..100).map(Num).collect();
    /// let tail = tree.split_off(30)?;
    /// assert_eq!((tree.len(), tail.len()), (30, 70));
    /// assert_eq!(tail.first(), Some(&Num(30)));
    /// # Ok::<(), canopy::OutOfBounds>(())
    /// ```
    pub fn split_off(&mut self, index: usize) -> Result<Self, OutOfBounds> {
        self.check(index)?;
        let (left, right) = match self.root.take() {
            Some(root) => root.split(index),
            None => (None, None),
        };
        self.root = left;
        Ok(SumTree { root: right })
    }

    /// Copies out a range, in `O(log n)`: the new tree shares its nodes with this
    /// one. Parts of the range that are out of bounds are ignored.
    ///
    /// ```
    /// # use canopy::{Item, SumTree, Summary};
    /// # #[derive(Clone, Default, Debug, PartialEq)] struct Total(u32);
    /// # impl Summary for Total { fn add(&mut self, next: &Self) { self.0 += next.0; } }
    /// # #[derive(Clone, Debug, PartialEq)] struct Num(u32);
    /// # impl Item for Num { type Summary = Total; fn summary(&self) -> Total { Total(self.0) } }
    /// let tree: SumTree<Num> = (0..100).map(Num).collect();
    /// let slice = tree.slice(40..60);
    /// assert_eq!((slice.len(), slice.first()), (20, Some(&Num(40))));
    /// assert_eq!(tree.len(), 100);
    /// ```
    pub fn slice(&self, range: impl RangeBounds<usize>) -> Self {
        let range = clamp(range, self.len());
        let [_, middle, _] = self.clone().split_around(range);
        SumTree { root: middle }
    }

    /// Replaces a range with the items of another tree, and returns what was
    /// there. Takes `O(log n)`, no matter how many items are moved. Parts of the
    /// range that are out of bounds are ignored.
    ///
    /// An empty range inserts without removing anything.
    ///
    /// ```
    /// # use canopy::{Item, SumTree, Summary};
    /// # #[derive(Clone, Default, Debug, PartialEq)] struct Total(u32);
    /// # impl Summary for Total { fn add(&mut self, next: &Self) { self.0 += next.0; } }
    /// # #[derive(Clone, Debug, PartialEq)] struct Num(u32);
    /// # impl Item for Num { type Summary = Total; fn summary(&self) -> Total { Total(self.0) } }
    /// let mut tree: SumTree<Num> = (0..6).map(Num).collect();
    /// let old = tree.splice(1..5, [Num(70), Num(80)].into_iter().collect());
    /// assert!(old.iter().eq(&[Num(1), Num(2), Num(3), Num(4)]));
    /// assert!(tree.iter().eq(&[Num(0), Num(70), Num(80), Num(5)]));
    /// ```
    pub fn splice(&mut self, range: impl RangeBounds<usize>, with: Self) -> Self {
        let range = clamp(range, self.len());
        let [left, middle, right] = core::mem::take(self).split_around(range);
        self.root = Root::join(Root::join(left, with.root), right);
        SumTree { root: middle }
    }

    /// Removes a range and returns it, in `O(log n)`. Parts of the range that
    /// are out of bounds are ignored.
    ///
    /// ```
    /// # use canopy::{Item, SumTree, Summary};
    /// # #[derive(Clone, Default, Debug, PartialEq)] struct Total(u32);
    /// # impl Summary for Total { fn add(&mut self, next: &Self) { self.0 += next.0; } }
    /// # #[derive(Clone, Debug, PartialEq)] struct Num(u32);
    /// # impl Item for Num { type Summary = Total; fn summary(&self) -> Total { Total(self.0) } }
    /// let mut tree: SumTree<Num> = (0..100).map(Num).collect();
    /// let removed = tree.remove_range(10..90);
    /// assert_eq!((tree.len(), removed.len()), (20, 80));
    /// ```
    pub fn remove_range(&mut self, range: impl RangeBounds<usize>) -> Self {
        self.splice(range, Self::new())
    }

    /// Keeps only the items for which `keep` returns true, in `O(n)`.
    ///
    /// ```
    /// # use canopy::{Item, SumTree, Summary};
    /// # #[derive(Clone, Default, Debug, PartialEq)] struct Total(u32);
    /// # impl Summary for Total { fn add(&mut self, next: &Self) { self.0 += next.0; } }
    /// # #[derive(Clone, Debug, PartialEq)] struct Num(u32);
    /// # impl Item for Num { type Summary = Total; fn summary(&self) -> Total { Total(self.0) } }
    /// let mut tree: SumTree<Num> = (0..10).map(Num).collect();
    /// tree.retain(|num| num.0 % 4 == 0);
    /// assert!(tree.iter().eq(&[Num(0), Num(4), Num(8)]));
    /// ```
    pub fn retain(&mut self, mut keep: impl FnMut(&T) -> bool) {
        let items = core::mem::take(self).into_iter();
        *self = items.filter(|item| keep(item)).collect();
    }

    /// The parts before, in and after `range`, which must be within bounds.
    fn split_around(self, range: Range<usize>) -> [Option<Root<T>>; 3] {
        let Some(root) = self.root else {
            return [None, None, None];
        };
        let (rest, right) = root.split(range.end);
        let (left, middle) = match rest {
            Some(rest) => rest.split(range.start),
            None => (None, None),
        };
        [left, middle, right]
    }

    /// Iterates over all items.
    ///
    /// ```
    /// # use canopy::{Item, SumTree, Summary};
    /// # #[derive(Clone, Default, Debug, PartialEq)] struct Total(u32);
    /// # impl Summary for Total { fn add(&mut self, next: &Self) { self.0 += next.0; } }
    /// # #[derive(Clone, Debug, PartialEq)] struct Num(u32);
    /// # impl Item for Num { type Summary = Total; fn summary(&self) -> Total { Total(self.0) } }
    /// let tree: SumTree<Num> = (0..3).map(Num).collect();
    /// assert_eq!(tree.iter().rev().map(|num| num.0).collect::<Vec<_>>(), [2, 1, 0]);
    /// ```
    pub fn iter(&self) -> Iter<'_, T> {
        self.range(..)
    }

    /// Iterates over the items in a range of indices. The start is found in
    /// `O(log n)`, and parts of the range that are out of bounds are ignored.
    ///
    /// ```
    /// # use canopy::{Item, SumTree, Summary};
    /// # #[derive(Clone, Default, Debug, PartialEq)] struct Total(u32);
    /// # impl Summary for Total { fn add(&mut self, next: &Self) { self.0 += next.0; } }
    /// # #[derive(Clone, Debug, PartialEq)] struct Num(u32);
    /// # impl Item for Num { type Summary = Total; fn summary(&self) -> Total { Total(self.0) } }
    /// let tree: SumTree<Num> = (0..100).map(Num).collect();
    /// assert!(tree.range(97..).eq(&[Num(97), Num(98), Num(99)]));
    /// ```
    pub fn range(&self, range: impl RangeBounds<usize>) -> Iter<'_, T> {
        Iter::new(
            self.root.as_ref().map(|root| &root.child),
            clamp(range, self.len()),
        )
    }

    /// Finds the first item for which `item_reached` holds, given that items are
    /// partitioned by it and that `reached` tells whether a subtree contains
    /// such an item. Returns its position in its leaf, or the end of the last
    /// leaf if there is none. `enter` is told about each child entered.
    #[inline]
    fn descend(
        &self,
        reached: impl Fn(&T::Summary) -> bool,
        item_reached: impl Fn(&T) -> bool,
        mut enter: impl FnMut(&[Child<T>], usize),
    ) -> Option<(usize, Option<&T>)> {
        let mut node = &*self.root.as_ref()?.child.node;
        loop {
            match node {
                Node::Leaf(items) => {
                    let i = items.partition_point(|item| !item_reached(item));
                    return Some((i, items.get(i)));
                }
                Node::Inner(children) => {
                    // If nothing before the last child matches, it must be there.
                    let before_last = &children[..children.len() - 1];
                    let i = before_last.partition_point(|child| !reached(&child.summary));
                    enter(children, i);
                    node = &children[i].node;
                }
            }
        }
    }

    /// The item found by [`descend`](Self::descend).
    pub(crate) fn find(
        &self,
        reached: impl Fn(&T::Summary) -> bool,
        item_reached: impl Fn(&T) -> bool,
    ) -> Option<&T> {
        self.descend(reached, item_reached, |_, _| {})?.1
    }

    /// The item found by [`descend`](Self::descend) and its index, which is the
    /// length if there is none.
    pub(crate) fn locate(
        &self,
        reached: impl Fn(&T::Summary) -> bool,
        item_reached: impl Fn(&T) -> bool,
    ) -> (usize, Option<&T>) {
        let mut index = 0;
        let found = self.descend(reached, item_reached, |children, i| {
            index += children[..i].iter().map(|child| child.len).sum::<usize>();
        });
        let (i, item) = found.unwrap_or((0, None));
        (index + i, item)
    }

    /// The item found by [`descend`](Self::descend), and the way to it.
    pub(crate) fn trace(
        &self,
        reached: impl Fn(&T::Summary) -> bool,
        item_reached: impl Fn(&T) -> bool,
    ) -> Option<(Path, Option<&T>)> {
        let mut path = Path::default();
        let (i, item) = self.descend(reached, item_reached, |_, i| path.enter(i))?;
        path.finish(i);
        Some((path, item))
    }

    /// Inserts before the item that `route` leads to.
    pub(crate) fn insert_at(&mut self, route: impl Route<T>, item: T) {
        match &mut self.root {
            Some(root) => {
                let sibling = root.child.insert(route, item);
                root.grow(sibling, true);
            }
            None => self.push(item),
        }
    }

    /// Removes the item that `route` leads to, which must exist.
    pub(crate) fn remove_at(&mut self, mut route: impl Route<T>) -> Option<T> {
        let mut root = self.root.take()?;
        let item = root.child.remove(&mut route);
        self.root = root.shrink();
        Some(item)
    }

    /// Mutable access to an item. The caller must not change its summary.
    pub(crate) fn get_mut(&mut self, route: impl Route<T>) -> Option<&mut T> {
        self.root.as_mut()?.child.get_mut(route)
    }

    fn check(&self, index: usize) -> Result<(), OutOfBounds> {
        let len = self.len();
        if index > len {
            return Err(OutOfBounds { index, len });
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn root(&self) -> Option<&Root<T>> {
        self.root.as_ref()
    }
}

impl<T: Item> Clone for SumTree<T> {
    fn clone(&self) -> Self {
        SumTree {
            root: self.root.clone(),
        }
    }
}

impl<T: Item> Default for SumTree<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Item + fmt::Debug> fmt::Debug for SumTree<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self).finish()
    }
}

impl<T: Item + PartialEq> PartialEq for SumTree<T> {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().eq(other)
    }
}

impl<T: Item + Eq> Eq for SumTree<T> {}

impl<T: Item + Hash> Hash for SumTree<T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_usize(self.len());
        self.iter().for_each(|item| item.hash(state));
    }
}

impl<T: Item> FromIterator<T> for SumTree<T> {
    /// Builds a tree in `O(n)`.
    fn from_iter<I: IntoIterator<Item = T>>(items: I) -> Self {
        SumTree {
            root: Root::build(items.into_iter()),
        }
    }
}

impl<T: Item> Extend<T> for SumTree<T> {
    fn extend<I: IntoIterator<Item = T>>(&mut self, items: I) {
        self.append(items.into_iter().collect());
    }
}

impl<'a, T: Item> IntoIterator for &'a SumTree<T> {
    type Item = &'a T;
    type IntoIter = Iter<'a, T>;

    fn into_iter(self) -> Iter<'a, T> {
        self.iter()
    }
}

impl<T: Item> IntoIterator for SumTree<T> {
    type Item = T;
    type IntoIter = IntoIter<T>;

    fn into_iter(self) -> IntoIter<T> {
        IntoIter::new(self.root.map(|root| root.child))
    }
}
