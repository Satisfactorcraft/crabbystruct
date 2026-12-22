//! Nodes and the structural operations on them.
//!
//! Invariants, for a node at height `h` (leaves are height 0):
//! - all children of an inner node have height `h - 1`;
//! - a non-root node holds between `MIN` and `MAX` entries;
//! - a root leaf holds at least 1 item, a root inner node at least 2 children;
//! - `Child::len` and `Child::summary` describe exactly the items below it.

use alloc::{sync::Arc, vec::Vec};

use crate::{Item, Summary};

// Chosen by benchmark, out of 16, 32 and 64. Larger nodes make lookups and
// appends faster, but seeking and editing shared trees slower.
//
// Unit tests use tiny nodes so that small inputs already build deep trees.
pub(crate) const MAX_LEAF: usize = if cfg!(test) { 6 } else { 32 };
pub(crate) const MAX_INNER: usize = if cfg!(test) { 6 } else { 32 };
pub(crate) const MIN_LEAF: usize = min_for(MAX_LEAF);
pub(crate) const MIN_INNER: usize = min_for(MAX_INNER);

/// A quarter, not a half: this leaves slack so that alternating inserts and
/// removes do not split and merge the same node over and over.
const fn min_for(max: usize) -> usize {
    if max / 4 < 2 { 2 } else { max / 4 }
}

pub(crate) enum Node<T: Item> {
    Leaf(Vec<T>),
    Inner(Vec<Child<T>>),
}

/// A subtree together with its cached size and summary. These live next to the
/// pointer, in the parent, so that a search only loads the child it enters.
pub(crate) struct Child<T: Item> {
    pub(crate) node: Arc<Node<T>>,
    pub(crate) len: usize,
    pub(crate) summary: T::Summary,
}

impl<T: Item> Clone for Child<T> {
    fn clone(&self) -> Self {
        Child {
            node: Arc::clone(&self.node),
            len: self.len,
            summary: self.summary.clone(),
        }
    }
}

impl<T: Item> Clone for Node<T> {
    /// Nodes are only cloned in order to be modified, so leave room to grow.
    fn clone(&self) -> Self {
        fn copy<E: Clone>(entries: &[E], max: usize) -> Vec<E> {
            let mut copy = Vec::with_capacity(max + 1);
            copy.extend_from_slice(entries);
            copy
        }
        match self {
            Node::Leaf(items) => Node::Leaf(copy(items, MAX_LEAF)),
            Node::Inner(children) => Node::Inner(copy(children, MAX_INNER)),
        }
    }
}

/// Moves everything from `at` onwards into a new vector with room for `max + 1`.
fn split_vec<E>(entries: &mut Vec<E>, at: usize, max: usize) -> Vec<E> {
    let mut tail = Vec::with_capacity(max + 1);
    tail.extend(entries.drain(at..));
    tail
}

fn split_if_over<E>(entries: &mut Vec<E>, max: usize) -> Option<Vec<E>> {
    (entries.len() > max).then(|| split_vec(entries, entries.len() / 2, max))
}

/// Position of the child containing `index`, and `index` relative to it. An
/// index on the boundary between two children resolves to the end of the left
/// one if `end_inclusive`, else to the start of the right one.
pub(crate) fn child_at<T: Item>(
    children: &[Child<T>],
    mut index: usize,
    end_inclusive: bool,
) -> (usize, usize) {
    let last = children.len() - 1;
    for (i, child) in children[..last].iter().enumerate() {
        if index < child.len || (end_inclusive && index == child.len) {
            return (i, index);
        }
        index -= child.len;
    }
    (last, index)
}

/// Directions from a node to one of its items.
pub(crate) trait Route<T: Item> {
    /// The child to continue in.
    fn child(&mut self, children: &[Child<T>]) -> usize;
    /// The position in the leaf.
    fn item(&self) -> usize;
}

/// Leads to the item at an index.
pub(crate) struct ToItem(pub(crate) usize);

impl<T: Item> Route<T> for ToItem {
    fn child(&mut self, children: &[Child<T>]) -> usize {
        let (i, index) = child_at(children, self.0, false);
        self.0 = index;
        i
    }

    fn item(&self) -> usize {
        self.0
    }
}

/// Leads to the gap before an index, which may be the end of the tree.
pub(crate) struct ToGap(pub(crate) usize);

impl<T: Item> Route<T> for ToGap {
    fn child(&mut self, children: &[Child<T>]) -> usize {
        let (i, index) = child_at(children, self.0, true);
        self.0 = index;
        i
    }

    fn item(&self) -> usize {
        self.0
    }
}

/// The route taken by an earlier search, to follow it again without searching.
///
/// The slot at each level is packed into one byte of an integer. That is a lot
/// faster than an array, which would be written bytewise and then copied.
///
/// There is room for 16 levels. With at least 8 children per node, a tree that
/// deep would need 2^48 items.
#[derive(Default)]
pub(crate) struct Path {
    slots: u128,
    shift: u32,
    item: usize,
}

const _: () = assert!(cfg!(test) || (MIN_INNER >= 8 && MAX_INNER <= 256));

impl Path {
    pub(crate) fn enter(&mut self, child: usize) {
        self.slots |= (child as u128) << self.shift;
        self.shift += 8;
    }

    /// Completes the path, and rewinds it to the root for following it.
    pub(crate) fn finish(&mut self, item: usize) {
        self.item = item;
        self.shift = 0;
    }
}

impl<T: Item> Route<T> for Path {
    fn child(&mut self, _: &[Child<T>]) -> usize {
        let slot = (self.slots >> self.shift) as u8;
        self.shift += 8;
        usize::from(slot)
    }

    fn item(&self) -> usize {
        self.item
    }
}

impl<T: Item> Child<T> {
    pub(crate) fn leaf(items: Vec<T>) -> Self {
        Child {
            len: items.len(),
            summary: T::summarize(&items),
            node: Arc::new(Node::Leaf(items)),
        }
    }

    pub(crate) fn inner(children: Vec<Child<T>>) -> Self {
        Child {
            len: children.iter().map(|child| child.len).sum(),
            summary: T::Summary::sum(children.iter().map(|child| &child.summary)),
            node: Arc::new(Node::Inner(children)),
        }
    }

    fn refresh(&mut self) {
        self.len = match &*self.node {
            Node::Leaf(items) => items.len(),
            Node::Inner(children) => children.iter().map(|child| child.len).sum(),
        };
        self.refresh_summary(true);
    }

    /// Recomputes the summary after an edit. `at_end` tells whether that could
    /// have affected the last item.
    fn refresh_summary(&mut self, at_end: bool) {
        if T::Summary::LAST_ONLY && !at_end {
            return;
        }
        self.summary = match &*self.node {
            Node::Leaf(items) => T::summarize(items),
            Node::Inner(children) => T::Summary::sum(children.iter().map(|child| &child.summary)),
        };
    }

    fn is_underfull(&self) -> bool {
        match &*self.node {
            Node::Leaf(items) => items.len() < MIN_LEAF,
            Node::Inner(children) => children.len() < MIN_INNER,
        }
    }

    /// Appends an item. Returns the new right sibling if the node had to split.
    pub(crate) fn push(&mut self, item: T) -> Option<Child<T>> {
        // Appending leaves everything to the left alone, so the summary can be
        // extended instead of recomputed, unless this node splits.
        let summary = item.summary();
        let sibling = match Arc::make_mut(&mut self.node) {
            Node::Leaf(items) => {
                items.push(item);
                // Split off as little as allowed: when appending in a loop, the
                // left node never grows again.
                (items.len() > MAX_LEAF)
                    .then(|| Child::leaf(split_vec(items, MAX_LEAF + 1 - MIN_LEAF, MAX_LEAF)))
            }
            Node::Inner(children) => {
                let last = children.len() - 1;
                if let Some(extra) = children[last].push(item) {
                    children.push(extra);
                }
                (children.len() > MAX_INNER).then(|| {
                    Child::inner(split_vec(children, MAX_INNER + 1 - MIN_INNER, MAX_INNER))
                })
            }
        };
        if sibling.is_some() {
            self.refresh();
        } else {
            self.len += 1;
            self.summary.add(&summary);
        }
        sibling
    }

    /// Inserts at the end of `route`. Returns the new right sibling on a split.
    pub(crate) fn insert(&mut self, mut route: impl Route<T>, item: T) -> Option<Child<T>> {
        self.insert_along(&mut route, item)
    }

    fn insert_along(&mut self, route: &mut impl Route<T>, item: T) -> Option<Child<T>> {
        let at_end;
        let sibling = match Arc::make_mut(&mut self.node) {
            Node::Leaf(items) => {
                let i = route.item();
                at_end = i == items.len();
                items.insert(i, item);
                split_if_over(items, MAX_LEAF).map(Child::leaf)
            }
            Node::Inner(children) => {
                let i = route.child(children);
                at_end = i == children.len() - 1;
                if let Some(extra) = children[i].insert_along(route, item) {
                    children.insert(i + 1, extra);
                }
                split_if_over(children, MAX_INNER).map(Child::inner)
            }
        };
        if sibling.is_some() {
            self.refresh();
        } else {
            self.len += 1;
            self.refresh_summary(at_end);
        }
        sibling
    }

    /// Removes the item at the end of `route`. May leave this node underfull.
    pub(crate) fn remove(&mut self, route: &mut impl Route<T>) -> T {
        let at_end;
        let item = match Arc::make_mut(&mut self.node) {
            Node::Leaf(items) => {
                let i = route.item();
                at_end = i == items.len() - 1;
                items.remove(i)
            }
            Node::Inner(children) => {
                let i = route.child(children);
                at_end = i == children.len() - 1;
                let item = children[i].remove(route);
                if children[i].is_underfull() {
                    let left = i.saturating_sub(1);
                    let right = children.remove(left + 1);
                    if let Some(rest) = children[left].merge(right) {
                        children.insert(left + 1, rest);
                    }
                }
                item
            }
        };
        self.len -= 1;
        self.refresh_summary(at_end);
        item
    }

    /// Calls `f` on the item at the end of `route` and updates summaries.
    pub(crate) fn update<R>(
        &mut self,
        route: &mut impl Route<T>,
        f: impl FnOnce(&mut T) -> R,
    ) -> R {
        let result = match Arc::make_mut(&mut self.node) {
            Node::Leaf(items) => f(&mut items[route.item()]),
            Node::Inner(children) => {
                let i = route.child(children);
                children[i].update(route, f)
            }
        };
        self.refresh_summary(true);
        result
    }

    /// Mutable access to an item. The caller must not change its summary.
    pub(crate) fn get_mut(&mut self, mut route: impl Route<T>) -> Option<&mut T> {
        let mut node = &mut self.node;
        loop {
            match Arc::make_mut(node) {
                Node::Leaf(items) => return items.get_mut(route.item()),
                Node::Inner(children) => {
                    let i = route.child(children);
                    node = &mut children[i].node;
                }
            }
        }
    }

    /// Joins `right`, a node of the same height, onto `self`. Whatever does not
    /// fit is returned; in that case neither node is underfull.
    fn merge(&mut self, right: Child<T>) -> Option<Child<T>> {
        if !self.is_underfull() && !right.is_underfull() {
            return Some(right);
        }
        let rest = match (
            Arc::make_mut(&mut self.node),
            Arc::unwrap_or_clone(right.node),
        ) {
            (Node::Leaf(left), Node::Leaf(mut right)) => {
                left.append(&mut right);
                split_if_over(left, MAX_LEAF).map(Child::leaf)
            }
            (Node::Inner(left), Node::Inner(mut right)) => {
                left.append(&mut right);
                split_if_over(left, MAX_INNER).map(Child::inner)
            }
            _ => unreachable!("merged nodes have the same height"),
        };
        self.refresh();
        rest
    }

    /// Joins `other` onto the right (or left) edge, `depth` levels down.
    /// Returns a new sibling on that same side if this node had to split.
    fn graft(&mut self, depth: usize, other: Child<T>, on_right: bool) -> Option<Child<T>> {
        if depth == 0 {
            if on_right {
                return self.merge(other);
            }
            let right = core::mem::replace(self, other);
            return self
                .merge(right)
                .map(|right| core::mem::replace(self, right));
        }
        let Node::Inner(children) = Arc::make_mut(&mut self.node) else {
            unreachable!("depth is less than the height of the node")
        };
        let edge = if on_right { children.len() - 1 } else { 0 };
        if let Some(extra) = children[edge].graft(depth - 1, other, on_right) {
            children.insert(if on_right { edge + 1 } else { 0 }, extra);
        }
        let rest = split_if_over(children, MAX_INNER).map(Child::inner);
        self.refresh();
        if on_right {
            rest
        } else {
            rest.map(|right| core::mem::replace(self, right))
        }
    }
}

/// A non-empty tree: a root node and its height.
pub(crate) struct Root<T: Item> {
    pub(crate) child: Child<T>,
    pub(crate) height: usize,
}

impl<T: Item> Clone for Root<T> {
    fn clone(&self) -> Self {
        Root {
            child: self.child.clone(),
            height: self.height,
        }
    }
}

impl<T: Item> Root<T> {
    pub(crate) fn from_items(items: Vec<T>) -> Option<Self> {
        (!items.is_empty()).then(|| Root {
            child: Child::leaf(items),
            height: 0,
        })
    }

    /// Makes a tree from siblings of the given height.
    fn from_siblings(mut siblings: Vec<Child<T>>, height: usize) -> Option<Self> {
        if siblings.len() > 1 {
            return Some(Root {
                child: Child::inner(siblings),
                height: height + 1,
            });
        }
        siblings.pop().map(|child| Root { child, height })
    }

    /// Builds a tree bottom-up, in linear time.
    pub(crate) fn build(mut items: impl Iterator<Item = T>) -> Option<Self> {
        /// Packs entries into full nodes; only the last may be underfull.
        fn pack<T: Item, E>(
            entries: &mut impl Iterator<Item = E>,
            max: usize,
            make: impl Fn(Vec<E>) -> Child<T>,
        ) -> Vec<Child<T>> {
            let mut nodes: Vec<Child<T>> = Vec::new();
            loop {
                let mut node = Vec::with_capacity(max + 1);
                node.extend(entries.take(max));
                if node.is_empty() {
                    return nodes;
                }
                let node = make(node);
                let rest = match nodes.last_mut() {
                    Some(previous) => previous.merge(node),
                    None => Some(node),
                };
                nodes.extend(rest);
            }
        }

        let mut nodes = pack(&mut items, MAX_LEAF, Child::leaf);
        let mut height = 0;
        while nodes.len() > 1 {
            nodes = pack(&mut nodes.into_iter(), MAX_INNER, Child::inner);
            height += 1;
        }
        nodes.pop().map(|child| Root { child, height })
    }

    /// Adds the sibling produced by a root split, growing the tree by a level.
    pub(crate) fn grow(&mut self, sibling: Option<Child<T>>, on_right: bool) {
        let Some(sibling) = sibling else { return };
        let mut children = Vec::with_capacity(MAX_INNER + 1);
        children.push(self.child.clone());
        children.insert(usize::from(on_right), sibling);
        self.child = Child::inner(children);
        self.height += 1;
    }

    /// Restores the root invariants after a removal.
    pub(crate) fn shrink(mut self) -> Option<Self> {
        if self.child.len == 0 {
            return None;
        }
        while let Node::Inner(children) = &*self.child.node {
            let [only] = &children[..] else { break };
            self.child = only.clone();
            self.height -= 1;
        }
        Some(self)
    }

    /// Concatenates two trees in time proportional to their height difference.
    pub(crate) fn join(left: Option<Self>, right: Option<Self>) -> Option<Self> {
        let (mut left, mut right) = match (left, right) {
            (Some(left), Some(right)) => (left, right),
            (left, right) => return left.or(right),
        };
        if left.height >= right.height {
            let depth = left.height - right.height;
            let extra = left.child.graft(depth, right.child, true);
            left.grow(extra, true);
            Some(left)
        } else {
            let depth = right.height - left.height;
            let extra = right.child.graft(depth, left.child, false);
            right.grow(extra, false);
            Some(right)
        }
    }

    /// Splits into the items before `index` and those from it onwards.
    pub(crate) fn split(self, index: usize) -> (Option<Self>, Option<Self>) {
        if index == 0 {
            return (None, Some(self));
        }
        if index >= self.child.len {
            return (Some(self), None);
        }
        match Arc::unwrap_or_clone(self.child.node) {
            Node::Leaf(mut items) => {
                let tail = split_vec(&mut items, index, MAX_LEAF);
                (Root::from_items(items), Root::from_items(tail))
            }
            Node::Inner(mut children) => {
                let height = self.height - 1;
                let (i, index) = child_at(&children, index, false);
                let after = split_vec(&mut children, i + 1, MAX_INNER);
                let middle = children.pop().map(|child| Root { child, height });
                let (left, right) = match middle {
                    Some(middle) => middle.split(index),
                    None => (None, None),
                };
                (
                    Root::join(Root::from_siblings(children, height), left),
                    Root::join(right, Root::from_siblings(after, height)),
                )
            }
        }
    }
}
