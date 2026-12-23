use alloc::{
    collections::VecDeque,
    sync::Arc,
    vec::{self, Vec},
};
use core::{fmt, iter::FusedIterator, ops::Range, slice};

use crate::{
    Item,
    node::{Child, Node, child_at},
};

/// An iterator over a contiguous part of a [`SumTree`](crate::SumTree).
///
/// ```
/// # use canopy::{Item, SumTree};
/// # #[derive(Clone, Debug, PartialEq)] struct Num(u32);
/// # impl Item for Num { type Summary = (); fn summary(&self) {} }
/// let tree: SumTree<Num> = (0..5).map(Num).collect();
/// let mut iter = tree.iter();
/// assert_eq!(iter.next(), Some(&Num(0)));
/// assert_eq!(iter.next_back(), Some(&Num(4)));
/// assert_eq!(iter.len(), 3);
/// ```
pub struct Iter<'a, T: Item> {
    root: Option<&'a Child<T>>,
    /// Indices of the items still to be yielded.
    range: Range<usize>,
    // Built on first use, since most iterators only run in one direction.
    front: Option<Edge<'a, T>>,
    back: Option<Edge<'a, T>>,
}

/// One end of an iterator: what is left of the current leaf, and of each inner
/// node on the path to it.
struct Edge<'a, T: Item> {
    leaf: slice::Iter<'a, T>,
    path: Vec<slice::Iter<'a, Child<T>>>,
}

impl<T: Item> Clone for Edge<'_, T> {
    fn clone(&self) -> Self {
        Edge {
            leaf: self.leaf.clone(),
            path: self.path.clone(),
        }
    }
}

impl<'a, T: Item> Edge<'a, T> {
    /// The edge right before `index` when moving forward, or right after the
    /// item before `index` when moving backward.
    fn new(root: &'a Child<T>, mut index: usize, forward: bool) -> Self {
        let mut path = Vec::new();
        let mut node = &*root.node;
        loop {
            match node {
                Node::Leaf(items) => {
                    let part = if forward {
                        &items[index..]
                    } else {
                        &items[..index]
                    };
                    let leaf = part.iter();
                    return Edge { leaf, path };
                }
                Node::Inner(children) => {
                    let (i, rest) = child_at(children, index, !forward);
                    let part = if forward {
                        &children[i + 1..]
                    } else {
                        &children[..i]
                    };
                    path.push(part.iter());
                    node = &children[i].node;
                    index = rest;
                }
            }
        }
    }

    /// Moves to the adjacent leaf.
    #[cold]
    fn advance(&mut self, forward: bool) -> Option<()> {
        let mut child = loop {
            let level = self.path.last_mut()?;
            let next = if forward {
                level.next()
            } else {
                level.next_back()
            };
            match next {
                Some(child) => break child,
                None => self.path.pop(),
            };
        };
        loop {
            match &*child.node {
                Node::Leaf(items) => {
                    self.leaf = items.iter();
                    return Some(());
                }
                Node::Inner(children) => {
                    let mut level = children.iter();
                    child = if forward {
                        level.next()?
                    } else {
                        level.next_back()?
                    };
                    self.path.push(level);
                }
            }
        }
    }
}

impl<'a, T: Item> Iter<'a, T> {
    /// `range` must be within bounds.
    pub(crate) fn new(root: Option<&'a Child<T>>, range: Range<usize>) -> Self {
        Iter {
            root,
            range,
            front: None,
            back: None,
        }
    }
}

impl<'a, T: Item> Iterator for Iter<'a, T> {
    type Item = &'a T;

    #[inline]
    fn next(&mut self) -> Option<&'a T> {
        if self.range.is_empty() {
            return None;
        }
        let edge = match &mut self.front {
            Some(edge) => edge,
            None => self
                .front
                .insert(Edge::new(self.root?, self.range.start, true)),
        };
        self.range.start += 1;
        if edge.leaf.len() == 0 {
            edge.advance(true)?;
        }
        edge.leaf.next()
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.range.len(), Some(self.range.len()))
    }

    fn nth(&mut self, n: usize) -> Option<&'a T> {
        // Skipping within the leaf is cheap; otherwise seek from the root.
        match &mut self.front {
            Some(edge) if n < edge.leaf.len() && n < self.range.len() => {
                self.range.start += n + 1;
                edge.leaf.nth(n)
            }
            _ => {
                self.range.start = self.range.start.saturating_add(n).min(self.range.end);
                self.front = None;
                self.next()
            }
        }
    }
}

impl<T: Item> DoubleEndedIterator for Iter<'_, T> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.range.is_empty() {
            return None;
        }
        let edge = match &mut self.back {
            Some(edge) => edge,
            None => self
                .back
                .insert(Edge::new(self.root?, self.range.end, false)),
        };
        self.range.end -= 1;
        if edge.leaf.len() == 0 {
            edge.advance(false)?;
        }
        edge.leaf.next_back()
    }
}

impl<T: Item> ExactSizeIterator for Iter<'_, T> {}
impl<T: Item> FusedIterator for Iter<'_, T> {}

impl<T: Item> Clone for Iter<'_, T> {
    fn clone(&self) -> Self {
        Iter {
            root: self.root,
            range: self.range.clone(),
            front: self.front.clone(),
            back: self.back.clone(),
        }
    }
}

impl<T: Item + fmt::Debug> fmt::Debug for Iter<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.clone()).finish()
    }
}

/// An iterator that takes the items out of a [`SumTree`](crate::SumTree).
///
/// Items are only cloned if they are shared with another tree.
///
/// ```
/// # use canopy::{Item, SumTree};
/// # #[derive(Clone, Debug, PartialEq)] struct Num(u32);
/// # impl Item for Num { type Summary = (); fn summary(&self) {} }
/// let tree: SumTree<Num> = (0..5).map(Num).collect();
/// let mut iter = tree.into_iter();
/// assert_eq!(iter.next(), Some(Num(0)));
/// assert_eq!(iter.next_back(), Some(Num(4)));
/// assert_eq!(iter.len(), 3);
/// ```
pub struct IntoIter<T: Item> {
    front: vec::IntoIter<T>,
    /// The subtrees between `front` and `back` that are still whole.
    middle: VecDeque<Child<T>>,
    back: vec::IntoIter<T>,
    len: usize,
}

impl<T: Item> IntoIter<T> {
    pub(crate) fn new(root: Option<Child<T>>) -> Self {
        IntoIter {
            front: Vec::new().into_iter(),
            len: root.as_ref().map_or(0, |root| root.len),
            middle: root.into_iter().collect(),
            back: Vec::new().into_iter(),
        }
    }
}

impl<T: Item> Iterator for IntoIter<T> {
    type Item = T;

    #[inline]
    fn next(&mut self) -> Option<T> {
        self.len = self.len.saturating_sub(1);
        loop {
            if let Some(item) = self.front.next() {
                return Some(item);
            }
            let Some(child) = self.middle.pop_front() else {
                return self.back.next();
            };
            match Arc::unwrap_or_clone(child.node) {
                Node::Leaf(items) => self.front = items.into_iter(),
                Node::Inner(children) => {
                    for child in children.into_iter().rev() {
                        self.middle.push_front(child);
                    }
                }
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.len, Some(self.len))
    }
}

impl<T: Item> DoubleEndedIterator for IntoIter<T> {
    #[inline]
    fn next_back(&mut self) -> Option<T> {
        self.len = self.len.saturating_sub(1);
        loop {
            if let Some(item) = self.back.next_back() {
                return Some(item);
            }
            let Some(child) = self.middle.pop_back() else {
                return self.front.next_back();
            };
            match Arc::unwrap_or_clone(child.node) {
                Node::Leaf(items) => self.back = items.into_iter(),
                Node::Inner(children) => self.middle.extend(children),
            }
        }
    }
}

impl<T: Item> ExactSizeIterator for IntoIter<T> {}
impl<T: Item> FusedIterator for IntoIter<T> {}

impl<T: Item + fmt::Debug> fmt::Debug for IntoIter<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IntoIter").field("len", &self.len).finish()
    }
}
