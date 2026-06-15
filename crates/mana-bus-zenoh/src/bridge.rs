//! Bridge runtime — discovery loop, kind handlers, Zenoh session.
//!
//! The bridge is a single `tokio` runtime that owns:
//!
//! - A Zenoh `Session` shared across all egress/ingress tasks.
//! - An [`IngressedRegistry`] of services it has opened SHM publishers
//!   on — egress discovery skips these so the bridge never re-publishes
//!   its own ingress and feedback-loops the network.
//!
//! Per kind, two tasks spawn:
//!
//! - **Egress poller**: polls [`mana_bus::discovery::list_mana_services`]
//!   every `poll_ms`.  For each newly-seen [`ServiceKey`] not in the
//!   registry, spawns a dedicated OS thread (because
//!   `iceoryx2::Subscriber<T>` is `!Send`) that reads SHM samples,
//!   wraps each payload with the wire header, and forwards the bytes
//!   over a tokio handle to a small task that calls `session.put`.
//! - **Ingress subscriber**: declares a Zenoh wildcard subscription
//!   `mana/<kind>/*`.  For each sample, marks the [`ServiceKey`] as
//!   ingressed, lazily spawns a thread holding the SHM publisher for
//!   that key, and forwards the payload bytes through a bounded
//!   per-node mailbox (drop-on-full).
//!
//! Heavy kinds (`frames`, `crops`) are reachable via cargo feature but
//! the v1 default config keeps them off — bandwidth makes them
//! impractical without downscaling, which is roadmap, not v1.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use mana_bus::payload::{CriticalEventMsg, DetectionMsg, PoseMsg, PulseSnapshotMsg, SegmentMsg};
use mana_bus::{Node, Topic};
use tracing::{debug, info, warn};
use zenoh::Session;

use crate::acl::bus_kind_for;
use crate::config::Config;
use crate::identity::ServiceKey;
use crate::intern::{Interner, NodeId};
use crate::registry::IngressedRegistry;
use crate::wire::{Header, KindCode};

/// Bridge handle.  Construct with [`Bridge::start`], then call
/// [`Bridge::run`] to enter the supervising loop.
pub struct Bridge {
    session: Arc<Session>,
    config: Config,
    /// Services the bridge owns on the SHM side — see module docs.
    ingressed: IngressedRegistry,
}

impl Bridge {
    /// Open a Zenoh session from `config` and return a [`Bridge`].
    pub async fn start(config: Config) -> anyhow::Result<Self> {
        let mut zcfg = zenoh::Config::default();
        for ep in &config.listen {
            zcfg.insert_json5("listen/endpoints", &format!("[\"{ep}\"]"))
                .map_err(|e| anyhow::anyhow!("invalid listen endpoint {ep:?}: {e}"))?;
        }
        for ep in &config.connect {
            zcfg.insert_json5("connect/endpoints", &format!("[\"{ep}\"]"))
                .map_err(|e| anyhow::anyhow!("invalid connect endpoint {ep:?}: {e}"))?;
        }

        let session = zenoh::open(zcfg)
            .await
            .map_err(|e| anyhow::anyhow!("zenoh open: {e}"))?;
        let session = Arc::new(session);
        info!(
            listen = ?config.listen,
            connect = ?config.connect,
            "zenoh session up",
        );

        Ok(Self {
            session,
            config,
            ingressed: IngressedRegistry::new(),
        })
    }

    /// Spawn all the per-kind tasks and run until the runtime is shut
    /// down.  Returns when every task has exited (typically on Ctrl-C
    /// after the caller cancels the runtime).
    pub async fn run(self) -> anyhow::Result<()> {
        let kinds = self.config.resolved_kinds();
        if kinds.is_empty() {
            anyhow::bail!("no kinds enabled — nothing to bridge");
        }
        info!(?kinds, "bridging kinds");

        let mut handles = Vec::new();
        let egress_idle = Duration::from_micros(self.config.egress_idle_us);

        for kind in kinds {
            if self.config.egress {
                let h = spawn_egress(
                    kind,
                    self.session.clone(),
                    self.ingressed.clone(),
                    Duration::from_millis(self.config.poll_ms),
                    egress_idle,
                );
                handles.push(h);
            }
            if self.config.ingress {
                let h = spawn_ingress(kind, self.session.clone(), self.ingressed.clone());
                handles.push(h);
            }
        }

        for h in handles {
            let _ = h.await;
        }
        Ok(())
    }
}

// =========================================================================
// Egress side
// =========================================================================

/// Spawn a tokio task that polls SHM discovery for `kind` and spawns one
/// forwarder thread per new [`ServiceKey`].
fn spawn_egress(
    kind: KindCode,
    session: Arc<Session>,
    ingressed: IngressedRegistry,
    poll_every: Duration,
    idle: Duration,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut interner = Interner::default();
        let mut known: BTreeMap<NodeId, std::sync::mpsc::Sender<()>> = BTreeMap::new();
        let mut ticker = tokio::time::interval(poll_every);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        loop {
            ticker.tick().await;

            let kind_filter = kind.as_str();
            let services = match tokio::task::spawn_blocking(move || {
                mana_bus::discovery::list_mana_services(&[kind_filter])
            })
            .await
            {
                Ok(Ok(v)) => v,
                Ok(Err(e)) => {
                    warn!(error = %e, kind = kind.as_str(), "discovery failed");
                    continue;
                }
                Err(e) => {
                    warn!(error = %e, "discovery blocking task join failed");
                    continue;
                }
            };

            let ingressed_now = ingressed.snapshot().await;

            for svc in services {
                let node_id = interner.intern(&svc.node_id);
                if known.contains_key(&node_id) {
                    continue;
                }
                let key = ServiceKey::new(kind, node_id.clone());
                if ingressed_now.contains(&key) {
                    // We own this on the SHM side — don't re-egress.
                    continue;
                }
                let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();
                spawn_egress_thread(key.clone(), session.clone(), stop_rx, idle);
                known.insert(node_id, stop_tx);
                info!(kind = kind.as_str(), node = %svc.node_id, "egress started");
            }
        }
    })
}

/// Run a dedicated OS thread that holds an iceoryx2 `Subscriber<T>`
/// for the [`ServiceKey`] and forwards every sample over Zenoh.
fn spawn_egress_thread(
    key: ServiceKey,
    session: Arc<Session>,
    stop_rx: std::sync::mpsc::Receiver<()>,
    idle: Duration,
) {
    // Capture the tokio runtime handle HERE — we're still inside the
    // tokio task that called us.  `std::thread::spawn` does not
    // propagate the tokio thread-local, so `Handle::try_current()`
    // inside the new OS thread would return `Err` and every sample
    // would be silently dropped.  Pass the handle in explicitly.
    let handle = tokio::runtime::Handle::current();
    let thread_name = format!(
        "mana-bus-zenoh/egress/{}/{}",
        key.kind.as_str(),
        &*key.node_id
    );
    std::thread::Builder::new()
        .name(thread_name)
        .spawn(move || {
            if let Err(e) = run_egress_thread(&key, &session, &handle, stop_rx, idle) {
                warn!(
                    error = %e,
                    kind = key.kind.as_str(),
                    node = %key.node_id,
                    "egress thread exited",
                );
            }
        })
        .expect("spawn egress thread");
}

fn run_egress_thread(
    key: &ServiceKey,
    session: &Session,
    handle: &tokio::runtime::Handle,
    stop_rx: std::sync::mpsc::Receiver<()>,
    idle: Duration,
) -> anyhow::Result<()> {
    let node = Node::current()?;
    debug!(
        kind = key.kind.as_str(),
        node = %key.node_id,
        "egress thread up",
    );

    match key.kind {
        KindCode::Events => {
            egress_loop::<CriticalEventMsg>(&node, key, session, handle, stop_rx, idle)
        }
        KindCode::Detections => {
            egress_loop::<DetectionMsg>(&node, key, session, handle, stop_rx, idle)
        }
        KindCode::Poses => egress_loop::<PoseMsg>(&node, key, session, handle, stop_rx, idle),
        KindCode::Segments => egress_loop::<SegmentMsg>(&node, key, session, handle, stop_rx, idle),
        KindCode::Pulse => {
            egress_loop::<PulseSnapshotMsg>(&node, key, session, handle, stop_rx, idle)
        }
        KindCode::Frames | KindCode::Crops => {
            warn!(
                kind = key.kind.as_str(),
                "heavy kinds not routed in v1 — drop"
            );
            Ok(())
        }
    }
}

fn egress_loop<T>(
    node: &Node,
    key: &ServiceKey,
    session: &Session,
    handle: &tokio::runtime::Handle,
    stop_rx: std::sync::mpsc::Receiver<()>,
    idle: Duration,
) -> anyhow::Result<()>
where
    T: Default + std::fmt::Debug + Copy + 'static + bytemuck::Pod,
{
    let topic: Topic<T> = Topic::new(bus_kind_for(key.kind), &*key.node_id);
    let subscriber = node.subscriber(&topic)?;
    let keyexpr = key.topic_name();

    loop {
        if stop_rx.try_recv().is_ok() {
            break Ok(());
        }
        while let Some(sample) = subscriber.try_receive()? {
            // `bytemuck::bytes_of` reinterprets `&T` as `&[u8]` —
            // safe because `T: Pod` certifies stable bit-layout with no
            // padding gaps, derived at compile time on the mana-bus
            // payload types.
            let bytes = bytemuck::bytes_of(&*sample);
            let framed = Header::encode(key.kind, bytes);
            let session = session.clone();
            let keyexpr = keyexpr.clone();
            handle.spawn(async move {
                if let Err(e) = session.put(&keyexpr, framed).await {
                    warn!(error = %e, keyexpr = %keyexpr, "zenoh put failed");
                }
            });
        }
        std::thread::sleep(idle);
    }
}

// =========================================================================
// Ingress side
// =========================================================================

/// Spawn a tokio task that declares a wildcard Zenoh subscription
/// `mana/<kind>/*` and routes each sample to the matching local SHM
/// publisher (lazily spawned per [`ServiceKey`]).
fn spawn_ingress(
    kind: KindCode,
    session: Arc<Session>,
    ingressed: IngressedRegistry,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let keyexpr = format!("mana/{}/*", kind.as_str());
        let subscriber = match session.declare_subscriber(keyexpr.clone()).await {
            Ok(s) => s,
            Err(e) => {
                warn!(error = %e, keyexpr = %keyexpr, "ingress subscribe failed");
                return;
            }
        };
        info!(keyexpr = %keyexpr, "ingress started");

        let mut interner = Interner::default();
        // Per-node bounded outbound mailbox — one per `node_id` this
        // bridge has seen samples for.  Bounded so back-pressure on the
        // SHM publisher thread drops samples rather than growing the
        // queue.  Mirrors the policy of
        // `mana_engine::bus_publisher::DetectionPublisher`.
        let mut mailboxes: BTreeMap<NodeId, std::sync::mpsc::SyncSender<Vec<u8>>> = BTreeMap::new();

        loop {
            let sample = match subscriber.recv_async().await {
                Ok(s) => s,
                Err(e) => {
                    warn!(error = %e, "ingress recv error; exiting");
                    return;
                }
            };

            let zkey = sample.key_expr().as_str().to_string();
            let node_id_str = match zkey.split('/').nth(2) {
                Some(s) if !s.is_empty() => s,
                _ => {
                    warn!(key = %zkey, "ingress: malformed key");
                    continue;
                }
            };
            let node_id = interner.intern(node_id_str);

            let payload_bytes = sample.payload().to_bytes().to_vec();
            let (decoded_kind, body) = match Header::decode(&payload_bytes) {
                Ok(v) => (v.0, v.1.to_vec()),
                Err(e) => {
                    warn!(error = %e, "ingress: wire decode failed");
                    continue;
                }
            };
            if decoded_kind != kind {
                warn!(
                    expected = kind.as_str(),
                    got = decoded_kind.as_str(),
                    "ingress: kind code mismatch with key segment"
                );
                continue;
            }

            let key = ServiceKey::new(kind, node_id.clone());
            // Mark as ingressed BEFORE creating the publisher so the
            // egress poller never sees this service as "fresh".
            ingressed.mark(key.clone()).await;

            let tx = mailboxes.entry(node_id.clone()).or_insert_with(|| {
                let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(2);
                spawn_ingress_thread(key.clone(), rx);
                tx
            });
            match tx.try_send(body) {
                Ok(_) => {}
                Err(std::sync::mpsc::TrySendError::Full(_)) => {
                    // Back-pressure: SHM publisher thread can't drain.
                    // Drop the sample — staleness is preferable to a
                    // growing queue in a vision pipeline.
                    debug!(node = %node_id, "ingress: dropped (mailbox full)");
                }
                Err(std::sync::mpsc::TrySendError::Disconnected(_)) => {
                    warn!(node = %node_id, "ingress: mailbox channel closed");
                    mailboxes.remove(&node_id);
                }
            }
        }
    })
}

/// Run a dedicated thread that holds an iceoryx2 `Publisher<T>` for
/// the [`ServiceKey`] and forwards each received byte payload as a
/// typed sample.
fn spawn_ingress_thread(key: ServiceKey, rx: std::sync::mpsc::Receiver<Vec<u8>>) {
    let thread_name = format!(
        "mana-bus-zenoh/ingress/{}/{}",
        key.kind.as_str(),
        &*key.node_id
    );
    std::thread::Builder::new()
        .name(thread_name)
        .spawn(move || {
            if let Err(e) = run_ingress_thread(&key, rx) {
                warn!(
                    error = %e,
                    kind = key.kind.as_str(),
                    node = %key.node_id,
                    "ingress thread exited",
                );
            }
        })
        .expect("spawn ingress thread");
}

fn run_ingress_thread(
    key: &ServiceKey,
    rx: std::sync::mpsc::Receiver<Vec<u8>>,
) -> anyhow::Result<()> {
    let node = Node::current()?;
    match key.kind {
        KindCode::Events => ingress_loop::<CriticalEventMsg>(&node, key, rx),
        KindCode::Detections => ingress_loop::<DetectionMsg>(&node, key, rx),
        KindCode::Poses => ingress_loop::<PoseMsg>(&node, key, rx),
        KindCode::Segments => ingress_loop::<SegmentMsg>(&node, key, rx),
        KindCode::Pulse => ingress_loop::<PulseSnapshotMsg>(&node, key, rx),
        KindCode::Frames | KindCode::Crops => {
            warn!(kind = key.kind.as_str(), "heavy kinds not routed in v1");
            Ok(())
        }
    }
}

fn ingress_loop<T>(
    node: &Node,
    key: &ServiceKey,
    rx: std::sync::mpsc::Receiver<Vec<u8>>,
) -> anyhow::Result<()>
where
    T: Default + std::fmt::Debug + Copy + 'static + bytemuck::Pod,
{
    let topic: Topic<T> = Topic::new(bus_kind_for(key.kind), &*key.node_id);
    let publisher = node.publisher(&topic)?;
    debug!(
        kind = key.kind.as_str(),
        node = %key.node_id,
        "ingress publisher ready",
    );

    let expected = std::mem::size_of::<T>();
    while let Ok(bytes) = rx.recv() {
        if bytes.len() != expected {
            warn!(
                got = bytes.len(),
                expected,
                kind = key.kind.as_str(),
                "ingress: size mismatch — drop",
            );
            continue;
        }
        // `pod_read_unaligned` reads `size_of::<T>()` bytes from `bytes`
        // and reinterprets them as a `T` — safe because `T: Pod`
        // certifies any bit-pattern is a valid `T`, and we already
        // checked the size.  Unaligned read because the `Vec<u8>` from
        // Zenoh doesn't guarantee alignment for arbitrary `T`.
        let msg: T = bytemuck::pod_read_unaligned::<T>(&bytes);
        if let Err(e) = publisher.send(msg) {
            warn!(
                error = %e,
                kind = key.kind.as_str(),
                node = %key.node_id,
                "ingress publish failed",
            );
        }
    }
    Ok(())
}
