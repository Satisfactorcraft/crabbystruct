/// A value describing a run of consecutive items, which can be combined with
/// the summary of the run that follows it.
///
/// Implementations must form a monoid: `add` must be associative, and
/// `Default::default()` must be its identity. It does *not* need to be
/// commutative; summaries are always combined left to right.
///
/// ```
/// use canopy::Summary;
///
/// #[derive(Clone, Default)]
/// struct Total(u64);
///
/// impl Summary for Total {
///     fn add(&mut self, next: &Self) { self.0 += next.0; }
/// }
///
/// let mut total = Total(1);
/// total.add(&Total(2));
/// assert_eq!(total.0, 3);
/// ```
pub trait Summary: Clone + Default {
    /// Whether the summary of a run is just that of its last item, which lets
    /// edits elsewhere in the run leave it alone. Internal to `RankedMap`.
    #[doc(hidden)]
    const LAST_ONLY: bool = false;

    /// Extends `self` with the summary of the items directly after it.
    ///
    /// ```
    /// use canopy::Summary;
    /// let mut unit = ();
    /// unit.add(&());
    /// ```
    fn add(&mut self, next: &Self);

    /// Combines summaries from left to right.
    ///
    /// Override this only as an optimization. It must return the same result as
    /// adding the summaries one by one.
    ///
    /// ```
    /// use canopy::Summary;
    ///
    /// /// The last value in a run: no need to look at the others.
    /// #[derive(Clone, Default, Debug, PartialEq)]
    /// struct Last(Option<u32>);
    ///
    /// impl Summary for Last {
    ///     fn add(&mut self, next: &Self) {
    ///         if next.0.is_some() { self.0 = next.0; }
    ///     }
    ///     fn sum<'a>(parts: impl DoubleEndedIterator<Item = &'a Self>) -> Self {
    ///         parts.rev().find(|part| part.0.is_some()).cloned().unwrap_or_default()
    ///     }
    /// }
    ///
    /// assert_eq!(Last::sum([Last(Some(1)), Last(Some(2)), Last(None)].iter()), Last(Some(2)));
    /// ```
    fn sum<'a>(parts: impl DoubleEndedIterator<Item = &'a Self>) -> Self
    where
        Self: 'a,
    {
        let mut total = Self::default();
        for part in parts {
            total.add(part);
        }
        total
    }
}

/// The trivial summary, for trees that only need positional access.
impl Summary for () {
    fn add(&mut self, _: &Self) {}
}

/// Something that can be stored in a [`SumTree`](crate::SumTree).
///
/// `Clone` is required because nodes shared between trees are copied when one
/// of the trees changes.
///
/// ```
/// use canopy::{Item, SumTree, Summary};
///
/// #[derive(Clone, Default)]
/// struct Secs(u32);
/// impl Summary for Secs {
///     fn add(&mut self, next: &Self) { self.0 += next.0; }
/// }
///
/// #[derive(Clone)]
/// struct Track { secs: u32 }
/// impl Item for Track {
///     type Summary = Secs;
///     fn summary(&self) -> Secs { Secs(self.secs) }
/// }
///
/// let album: SumTree<Track> = [Track { secs: 180 }, Track { secs: 200 }].into_iter().collect();
/// assert_eq!(album.summary().0, 380);
/// ```
pub trait Item: Clone {
    /// The summary cached for every subtree.
    type Summary: Summary;

    /// Summarizes this single item.
    ///
    /// ```
    /// use canopy::Item;
    /// #[derive(Clone)]
    /// struct Plain;
    /// impl Item for Plain {
    ///     type Summary = ();
    ///     fn summary(&self) {}
    /// }
    /// Plain.summary();
    /// ```
    fn summary(&self) -> Self::Summary;

    /// Summarizes a run of consecutive items.
    ///
    /// Override this only as an optimization. It must return the same result as
    /// adding up [`summary`](Item::summary) of each item, in order.
    ///
    /// ```
    /// use canopy::{Item, Summary};
    ///
    /// #[derive(Clone, Default, Debug, PartialEq)]
    /// struct Count(usize);
    /// impl Summary for Count {
    ///     fn add(&mut self, next: &Self) { self.0 += next.0; }
    /// }
    ///
    /// #[derive(Clone)]
    /// struct Tick;
    /// impl Item for Tick {
    ///     type Summary = Count;
    ///     fn summary(&self) -> Count { Count(1) }
    ///     fn summarize(run: &[Self]) -> Count { Count(run.len()) }
    /// }
    ///
    /// assert_eq!(Tick::summarize(&[Tick, Tick]), Count(2));
    /// ```
    fn summarize(run: &[Self]) -> Self::Summary {
        let mut total = Self::Summary::default();
        for item in run {
            total.add(&item.summary());
        }
        total
    }
}

/// A running total that can be accumulated from summaries `S`.
///
/// Usually this is one field of a summary, which makes seeking cheaper than
/// accumulating all of it. Every [`Summary`] is a dimension of itself, and a
/// pair of dimensions is a dimension.
///
/// ```
/// use canopy::{Dimension, Item, SumTree, Summary};
///
/// #[derive(Clone, Default)]
/// struct Size { bytes: usize, lines: usize }
/// impl Summary for Size {
///     fn add(&mut self, next: &Self) {
///         self.bytes += next.bytes;
///         self.lines += next.lines;
///     }
/// }
///
/// #[derive(Clone, Default)]
/// struct Lines(usize);
/// impl Dimension<Size> for Lines {
///     fn add_summary(&mut self, next: &Size) { self.0 += next.lines; }
/// }
///
/// #[derive(Clone)]
/// struct Chunk(&'static str);
/// impl Item for Chunk {
///     type Summary = Size;
///     fn summary(&self) -> Size {
///         Size { bytes: self.0.len(), lines: self.0.matches('\n').count() }
///     }
/// }
///
/// let text: SumTree<Chunk> = [Chunk("a\n"), Chunk("b"), Chunk("c\n")].into_iter().collect();
/// assert_eq!(text.seek(|lines: &Lines| lines.0 >= 2).index, 2);
/// ```
pub trait Dimension<S>: Clone + Default {
    /// Extends the running total with the next summary.
    ///
    /// ```
    /// use canopy::Dimension;
    /// let mut unit = ();
    /// unit.add_summary(&());
    /// ```
    fn add_summary(&mut self, next: &S);
}

impl<S: Summary> Dimension<S> for S {
    fn add_summary(&mut self, next: &S) {
        self.add(next);
    }
}

impl<S, A: Dimension<S>, B: Dimension<S>> Dimension<S> for (A, B) {
    fn add_summary(&mut self, next: &S) {
        self.0.add_summary(next);
        self.1.add_summary(next);
    }
}
