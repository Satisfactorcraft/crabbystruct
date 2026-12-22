//! A summarized B+ tree.
//!
//! [`SumTree`] stores an ordered sequence of items. Every subtree caches a
//! user-defined [`Summary`] of the items below it, so you can seek by *any*
//! running total (bytes, lines, durations, ...) in `O(log n)`, not just by
//! index.
//!
//! Nodes are reference counted and copied on write: cloning a tree is `O(1)`,
//! and a clone shares all unmodified nodes with the original.
//!
//! ```
//! use canopy::{Item, SumTree, Summary};
//!
//! /// A chunk of text, measured in bytes and newlines.
//! #[derive(Clone)]
//! struct Chunk(&'static str);
//!
//! #[derive(Clone, Default, Debug, PartialEq)]
//! struct Size { bytes: usize, lines: usize }
//!
//! impl Summary for Size {
//!     fn add(&mut self, next: &Self) {
//!         self.bytes += next.bytes;
//!         self.lines += next.lines;
//!     }
//! }
//!
//! impl Item for Chunk {
//!     type Summary = Size;
//!     fn summary(&self) -> Size {
//!         Size { bytes: self.0.len(), lines: self.0.matches('\n').count() }
//!     }
//! }
//!
//! let text: SumTree<Chunk> = [Chunk("one\n"), Chunk("two\nthree\n"), Chunk("four")]
//!     .into_iter()
//!     .collect();
//! assert_eq!(text.summary(), Size { bytes: 18, lines: 3 });
//!
//! // Which chunk contains byte 9, and what comes before it?
//! let hit = text.seek(|end: &Size| end.bytes > 9);
//! assert_eq!(hit.index, 1);
//! assert_eq!(hit.start.bytes, 4);
//! ```
//!
//! [`RankedMap`] is a sorted map built on top of it, which can also convert
//! between keys and their positions:
//!
//! ```
//! use canopy::RankedMap;
//!
//! let scores: RankedMap<u32, &str> = [(310, "ada"), (250, "bob"), (480, "cyd")]
//!     .into_iter()
//!     .collect();
//! assert_eq!(scores.rank(&310), 1);
//! assert_eq!(scores.select(2), Some((&480, &"cyd")));
//! ```
//!
//! [`RankedSet`] is the same without values.
//!
//! # Panics in user code
//!
//! If a user-supplied trait implementation or closure panics while a tree is
//! being mutated and the panic is caught, that tree may have lost items or hold
//! stale summaries, and later calls on it may panic. It is never memory-unsafe.
//! Clones taken before the call are unaffected.
#![no_std]
#![forbid(unsafe_code)]
#![deny(missing_docs)]

extern crate alloc;

/// Keeps the example in the README compiling.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

mod entry;
mod iter;
mod map;
mod node;
mod set;
mod summary;
mod tree;

#[cfg(test)]
mod tests;

pub use entry::{Entry, OccupiedEntry, VacantEntry};
pub use iter::{IntoIter, Iter};
pub use map::{MapIntoIter, MapIter, RankedMap};
pub use set::{RankedSet, SetIntoIter, SetIter};
pub use summary::{Dimension, Item, Summary};
pub use tree::{OutOfBounds, Seek, SumTree};
