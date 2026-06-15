//! Immutable snapshots of the application state, ready for renderers.
//!
//! ## What this is
//!
//! A [`Snapshot`] is a read-only `Arc<AppState>`.  The bus loop owns
//! the mutable [`AppState`]; after every tick it calls
//! [`Snapshot::capture`] to publish a frozen view.  The renderer (and
//! any future consumer — HTTP exporter, alarm bridge) reads only
//! snapshots, never the mutable state.
//!
//! ## Why this is *not* a thread
//!
//! The textbook Hickey split would put mutation in one thread and
//! rendering in another, communicating via a `sync_channel(1)`
//! latest-wins mailbox.  iceoryx2 0.5 makes that impossible without
//! `unsafe`: its `Subscriber<T>` is `!Send` because the inline POSIX
//! handles aren't safe to migrate across threads.
//!
//! So we keep the bus loop and the renderer on the same thread, but
//! we keep the **type discipline** of the value/identity split.
//! Renderers consume `Snapshot` (immutable, `Arc`-cheap to clone).
//! The day iceoryx2 grows `Send` ports — or we add an out-of-process
//! consumer over a unix socket — this same `Snapshot` type plugs in
//! without changes upstream.
//!
//! The value isn't the channel.  The value is the discipline.

use std::sync::Arc;

use crate::app::AppState;

/// Immutable view of the application state.
pub type Snapshot = Arc<AppState>;

/// Helpers for taking a snapshot from a mutable [`AppState`].
pub trait SnapshotExt {
    /// Capture the current state into an `Arc` so consumers can hold it
    /// without locking out the bus loop.
    fn capture(&self) -> Snapshot;
}

impl SnapshotExt for AppState {
    fn capture(&self) -> Snapshot {
        Arc::new(self.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_is_independent_of_subsequent_mutation() {
        let mut state = AppState::default();
        state.ring.cap = 7;
        let snap = state.capture();
        assert_eq!(snap.ring.cap, 7);

        state.ring.cap = 99;
        // The snapshot keeps the old value — we captured an Arc'd clone.
        assert_eq!(snap.ring.cap, 7);
        assert_eq!(state.ring.cap, 99);
    }

    #[test]
    fn cloning_snapshot_is_arc_cheap() {
        let state = AppState::default();
        let snap = state.capture();
        let a = snap.clone();
        let b = snap.clone();
        // All three Arcs point to the same allocation.
        assert!(Arc::ptr_eq(&snap, &a));
        assert!(Arc::ptr_eq(&snap, &b));
    }
}
