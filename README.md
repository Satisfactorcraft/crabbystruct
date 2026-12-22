# canopy

A summarized B+ tree for Rust: an ordered sequence in which every subtree caches
a user-defined summary of its items.

- **`SumTree<T>`** seeks by any running total (bytes, lines, durations, ...), and
  inserts, removes, splits and concatenates anywhere, all in `O(log n)`. So are
  `slice`, `splice` and `remove_range`, however many items they cover.
- **`RankedMap<K, V>`** is a sorted map that also converts between keys and
  their positions: `rank(&key)` and `select(n)`. It has an entry API, range
  removal, and bulk `append`. **`RankedSet<T>`** is the same without values.
- **Cheap snapshots:** `clone()` is `O(1)`. Nodes are shared and copied on write.
- `#![forbid(unsafe_code)]`, `no_std` + `alloc`, no runtime dependencies.

```rust
use canopy::{Item, RankedMap, SumTree, Summary};

#[derive(Clone, Default)]
struct Secs(u32);
impl Summary for Secs {
    fn add(&mut self, next: &Self) { self.0 += next.0; }
}

#[derive(Clone)]
struct Track { title: &'static str, secs: u32 }
impl Item for Track {
    type Summary = Secs;
    fn summary(&self) -> Secs { Secs(self.secs) }
}

let album: SumTree<Track> = [
    Track { title: "Intro", secs: 60 },
    Track { title: "Single", secs: 200 },
    Track { title: "Outro", secs: 90 },
].into_iter().collect();

// What is playing 100 seconds in, and how far into the track is that?
let hit = album.seek(|end: &Secs| end.0 > 100);
assert_eq!(hit.item.map(|track| track.title), Some("Single"));
assert_eq!(100 - hit.start.0, 40);

let scores: RankedMap<u32, &str> = [(310, "ada"), (250, "bob"), (480, "cyd")].into_iter().collect();
assert_eq!(scores.rank(&310), 1);
assert_eq!(scores.select(2), Some((&480, &"cyd")));
```

## Performance

Nanoseconds per operation on 100,000 entries. Best of several rounds on a noisy
shared cloud machine, so read these as rough ratios, and run `cargo bench` for
your own.

| | canopy | std |
|---|--:|--:|
| `SumTree`: remove + insert at random positions | 400 | 13,900 (`Vec`) |
| `SumTree`: seek by summary | 58 | – |
| `SumTree`: split + append | 1,340 | – |
| `RankedMap`: get, `u64` keys | 62 | 61 (`BTreeMap`) |
| `RankedMap`: remove + insert, `u64` keys | 264 | 193 (`BTreeMap`) |
| `RankedMap`: remove + insert, `String` keys | 912 | 501 (`BTreeMap`) |
| `RankedMap`: `entry(key).or_insert(..)`, `u64` keys | 184 | 74 (`BTreeMap`) |
| `RankedMap`: rank / select | 78 / 48 | `O(n)` (`BTreeMap`) |

If you need neither ranks nor snapshots, `BTreeMap` is the better map. At 1,000
small items, a plain `Vec` is still about three times faster to edit. Build large trees with `collect` or `extend`, which are more
than ten times faster than repeated `push`.

## Testing

```sh
cargo test    # includes property tests against Vec and BTreeMap
cargo bench
```

## License

MIT or Apache-2.0, at your option.
