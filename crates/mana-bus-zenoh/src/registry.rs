//! Registry of services the bridge owns on the SHM side.
//!
//! Wraps the shared `BTreeSet<ServiceKey>` of "I'm the publisher of
//! this topic, don't re-egress samples that come back out of it" in a
//! named type with explicit verbs.
//!
//! Before: `Arc<Mutex<BTreeSet<(KindCode, String)>>>` spread across
//! both egress and ingress tasks, with the locking discipline implicit
//! at each call site.
//!
//! After: callers say `registry.mark(key).await` and `registry.contains(&key).await`.
//! The async `Mutex` is an implementation detail.
//!
//! See Vernon, *Implementing DDD* §10 "Aggregates" — the registry is a
//! small aggregate that protects a single invariant (a key is either
//! in the set or not) and offers operations that respect that invariant.

use std::collections::BTreeSet;
use std::sync::Arc;
use tokio::sync::Mutex;

use crate::identity::ServiceKey;

/// Set of services the bridge has opened a local SHM publisher for
/// because a Zenoh sample arrived for them.  Egress discovery consults
/// the registry to skip these — failing to do so creates a feedback
/// loop where the bridge re-publishes its own ingress.
#[derive(Debug, Clone, Default)]
pub struct IngressedRegistry {
    inner: Arc<Mutex<BTreeSet<ServiceKey>>>,
}

impl IngressedRegistry {
    /// Empty registry.
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(BTreeSet::new())),
        }
    }

    /// Mark `key` as ingressed.  Must be called BEFORE creating the
    /// SHM publisher so the next egress discovery cycle never sees the
    /// service as "fresh".
    pub async fn mark(&self, key: ServiceKey) {
        self.inner.lock().await.insert(key);
    }

    /// True if `key` is currently marked ingressed.  Used by the
    /// egress poller to skip services it owns.
    pub async fn contains(&self, key: &ServiceKey) -> bool {
        self.inner.lock().await.contains(key)
    }

    /// Take a cheap clone of the current set for the duration of one
    /// discovery cycle.  Avoids re-locking once per service in a
    /// tight loop.
    pub async fn snapshot(&self) -> BTreeSet<ServiceKey> {
        self.inner.lock().await.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intern::Interner;
    use crate::wire::KindCode;

    #[tokio::test]
    async fn mark_then_contains_is_true() {
        let r = IngressedRegistry::new();
        let mut i = Interner::default();
        let k = ServiceKey::new(KindCode::Events, i.intern("cam_north"));
        assert!(!r.contains(&k).await);
        r.mark(k.clone()).await;
        assert!(r.contains(&k).await);
    }

    #[tokio::test]
    async fn snapshot_is_consistent() {
        let r = IngressedRegistry::new();
        let mut i = Interner::default();
        let a = ServiceKey::new(KindCode::Events, i.intern("cam_north"));
        let b = ServiceKey::new(KindCode::Detections, i.intern("cam_south"));
        r.mark(a.clone()).await;
        r.mark(b.clone()).await;
        let snap = r.snapshot().await;
        assert!(snap.contains(&a));
        assert!(snap.contains(&b));
        assert_eq!(snap.len(), 2);
    }

    #[tokio::test]
    async fn clone_shares_state() {
        let r1 = IngressedRegistry::new();
        let r2 = r1.clone();
        let mut i = Interner::default();
        let k = ServiceKey::new(KindCode::Pulse, i.intern("supervisor"));
        r1.mark(k.clone()).await;
        // Mutating via r1 is visible via r2 — same underlying allocation.
        assert!(r2.contains(&k).await);
    }
}
