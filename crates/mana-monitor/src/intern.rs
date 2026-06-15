//! Tiny string interner for `node_id`s.
//!
//! `mana_bus::discovery` hands us `String`s freshly allocated on every
//! poll, but the underlying `node_id`s are stable — the same handful of
//! camera names show up forever.  Interning them as `Arc<str>` means:
//!
//! 1. one heap alloc per *distinct* id, ever (not per poll)
//! 2. `Ord`/`PartialEq` is a pointer-or-bytes comparison, but cloning
//!    is a refcount bump
//! 3. every `NodeView`, `EventEntry`, `Selection.pinned_id` shares the
//!    same underlying `[u8]`
//!
//! Footprint: at 32 distinct nodes with 12-byte names you sit under
//! 1 KB total.

use std::collections::HashMap;
use std::sync::Arc;

/// Reference-counted, immutable node id.
pub type NodeId = Arc<str>;

/// Interner shared by [`crate::bus::BusWatcher`] and any test code
/// that wants stable handles.
#[derive(Debug, Default, Clone)]
pub struct Interner {
    map: HashMap<String, NodeId>,
}

impl Interner {
    /// Get-or-insert: returns the interned handle for `s`.
    pub fn intern(&mut self, s: &str) -> NodeId {
        if let Some(existing) = self.map.get(s) {
            return existing.clone();
        }
        let arc: NodeId = Arc::<str>::from(s);
        self.map.insert(s.to_string(), arc.clone());
        arc
    }

    /// Number of distinct ids interned so far.
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// `true` if no ids have been interned yet.
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intern_returns_same_arc_for_same_input() {
        let mut i = Interner::default();
        let a = i.intern("cam_north");
        let b = i.intern("cam_north");
        assert!(Arc::ptr_eq(&a, &b));
        assert_eq!(i.len(), 1);
    }

    #[test]
    fn distinct_inputs_distinct_arcs() {
        let mut i = Interner::default();
        let a = i.intern("a");
        let b = i.intern("b");
        assert!(!Arc::ptr_eq(&a, &b));
        assert_eq!(i.len(), 2);
    }
}
