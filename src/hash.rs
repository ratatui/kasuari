//! Hash collections that iterate in the same order on every run.
//!
//! The solver takes the first of several equally good pivots it finds while iterating a map. With
//! hashbrown's default random hasher, that made a hang or a wrong answer come and go between runs
//! of the same program. The keys are ids the solver and [`Variable`](crate::Variable) hand out, not
//! outside input, so there is no need for a random hasher's protection against chosen keys.
//!
//! The order can still differ between platforms and between versions of hashbrown and foldhash.

use foldhash::fast::FixedState;

pub type HashMap<K, V> = hashbrown::HashMap<K, V, FixedState>;
pub type HashSet<T> = hashbrown::HashSet<T, FixedState>;
