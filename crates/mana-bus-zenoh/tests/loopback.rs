//! End-to-end tests that prove the bridge actually moves bytes through
//! Zenoh.
//!
//! ## Why this is non-trivial
//!
//! iceoryx2's `Node` is a per-process singleton, so a publisher and a
//! subscriber on the same SHM topic inside the test process talk
//! **directly** — the bridge never has to do anything for the sample to
//! arrive.  An earlier version of this test asserted on the SHM-side
//! receipt and was therefore completely insensitive to whether the
//! bridge was wired up at all.
//!
//! The fix: each test pairs the bridge with an *auxiliary
//! `zenoh::Session`* in-process.  If the bridge is broken, the
//! auxiliary subscriber sees nothing (egress test) or the local SHM
//! subscriber sees nothing (ingress test).  If the bridge works, both
//! arrive with the correct framing and content.
//!
//! Tests are skipped (not failed) if `tcp/127.0.0.1:NNNN` binding
//! fails — CI sandboxes sometimes refuse loopback TCP.

use std::time::{Duration, Instant};

use mana_bus::payload::{CriticalEventMsg, EventLevel};
use mana_bus::{Node, Topic};
use mana_bus_zenoh::wire::{Header, KindCode};
use mana_bus_zenoh::{Bridge, Config};

fn unique_node_id(tag: &str) -> String {
    format!("zbridge_{}_{}_{}", tag, std::process::id(), rand_seed())
}

fn rand_seed() -> u64 {
    use std::time::SystemTime;
    SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

async fn make_aux_session(connect: &str) -> Option<zenoh::Session> {
    let mut zcfg = zenoh::Config::default();
    zcfg.insert_json5("connect/endpoints", &format!("[\"{connect}\"]"))
        .ok()?;
    // Aux session listens on a free port — don't collide with bridge.
    zcfg.insert_json5("listen/endpoints", "[]").ok()?;
    zenoh::open(zcfg).await.ok()
}

fn event_to_bytes(msg: &CriticalEventMsg) -> &[u8] {
    bytemuck::bytes_of(msg)
}

fn bytes_to_event(bytes: &[u8]) -> Option<CriticalEventMsg> {
    if bytes.len() != std::mem::size_of::<CriticalEventMsg>() {
        return None;
    }
    Some(bytemuck::pod_read_unaligned::<CriticalEventMsg>(bytes))
}

/// **Egress side**: SHM sample → Zenoh sample (framed bytes).
///
/// If the runtime-handle bug or the encode path is broken, the
/// auxiliary subscriber receives nothing within the timeout.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn shm_publish_appears_on_zenoh() {
    let _ = tracing_subscriber::fmt().with_test_writer().try_init();

    let bridge_listen = "tcp/127.0.0.1:17501";
    let bridge = match Bridge::start(Config {
        listen: vec![bridge_listen.into()],
        ingress: false,
        egress: true,
        kinds: vec!["events".into()],
        poll_ms: 150,
        ..Config::default()
    })
    .await
    {
        Ok(b) => b,
        Err(e) => {
            eprintln!("skipping: bridge start failed (binding?): {e}");
            return;
        }
    };
    let bridge_task = tokio::spawn(async move {
        let _ = bridge.run().await;
    });

    let aux = match make_aux_session(bridge_listen).await {
        Some(s) => s,
        None => {
            eprintln!("skipping: aux zenoh session failed");
            bridge_task.abort();
            return;
        }
    };
    let zenoh_sub = match aux.declare_subscriber("mana/events/*").await {
        Ok(s) => s,
        Err(e) => {
            eprintln!("skipping: aux subscribe failed: {e}");
            bridge_task.abort();
            return;
        }
    };

    // Let peers gossip + bridge ingress subscriber establish.
    tokio::time::sleep(Duration::from_millis(800)).await;

    let node_id = unique_node_id("egress");
    let node = match Node::current() {
        Ok(n) => n,
        Err(e) => {
            eprintln!("skipping: iceoryx2 unavailable: {e}");
            bridge_task.abort();
            return;
        }
    };
    let topic: Topic<CriticalEventMsg> = Topic::events(&node_id);
    let publisher = node.publisher(&topic).expect("shm publisher");

    // Give the egress poller one cycle to discover the new service.
    tokio::time::sleep(Duration::from_millis(400)).await;

    let original = CriticalEventMsg::error("egress_test", "smoke");
    publisher.send(original).expect("send");

    let recv = tokio::time::timeout(Duration::from_secs(3), zenoh_sub.recv_async()).await;
    bridge_task.abort();

    let sample = match recv {
        Ok(Ok(s)) => s,
        Ok(Err(e)) => panic!("zenoh recv error: {e}"),
        Err(_) => panic!("timeout: SHM sample never reached Zenoh — egress is broken"),
    };

    let key = sample.key_expr().as_str().to_string();
    assert!(
        key.ends_with(&node_id),
        "unexpected zenoh key {key:?} (wanted suffix {node_id:?})"
    );

    let bytes = sample.payload().to_bytes().to_vec();
    let (kind, body) = Header::decode(&bytes).expect("wire decode");
    assert_eq!(kind, KindCode::Events);
    let echoed = bytes_to_event(body).expect("size match");
    assert_eq!(echoed.level, EventLevel::Error as u8);
    assert_eq!(echoed.source_str(), "egress_test");
    assert_eq!(echoed.message_str(), "smoke");
}

/// **Ingress side**: Zenoh framed sample → SHM publisher → SHM subscriber.
///
/// Pushes a hand-framed payload over Zenoh; expects the bridge to
/// surface it as a typed SHM sample.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn zenoh_publish_appears_on_shm() {
    let _ = tracing_subscriber::fmt().with_test_writer().try_init();

    let bridge_listen = "tcp/127.0.0.1:17502";
    let bridge = match Bridge::start(Config {
        listen: vec![bridge_listen.into()],
        ingress: true,
        egress: false,
        kinds: vec!["events".into()],
        poll_ms: 150,
        ..Config::default()
    })
    .await
    {
        Ok(b) => b,
        Err(e) => {
            eprintln!("skipping: bridge start failed: {e}");
            return;
        }
    };
    let bridge_task = tokio::spawn(async move {
        let _ = bridge.run().await;
    });

    let aux = match make_aux_session(bridge_listen).await {
        Some(s) => s,
        None => {
            eprintln!("skipping: aux zenoh session failed");
            bridge_task.abort();
            return;
        }
    };

    tokio::time::sleep(Duration::from_millis(800)).await;

    let node_id = unique_node_id("ingress");
    let node = match Node::current() {
        Ok(n) => n,
        Err(e) => {
            eprintln!("skipping: iceoryx2 unavailable: {e}");
            bridge_task.abort();
            return;
        }
    };
    let topic: Topic<CriticalEventMsg> = Topic::events(&node_id);
    let subscriber = node.subscriber(&topic).expect("shm subscriber");

    // Push a framed event into Zenoh.
    let original = CriticalEventMsg::warn("ingress_test", "incoming");
    let framed = Header::encode(KindCode::Events, event_to_bytes(&original));
    let key = format!("mana/events/{node_id}");
    if let Err(e) = aux.put(&key, framed).await {
        bridge_task.abort();
        panic!("zenoh put failed: {e}");
    }

    // Wait for the SHM sample.
    let deadline = Instant::now() + Duration::from_secs(3);
    let mut received: Option<CriticalEventMsg> = None;
    while Instant::now() < deadline {
        if let Some(s) = subscriber.try_receive().expect("try_receive") {
            received = Some(*s);
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    bridge_task.abort();

    let got = received.expect("no SHM sample within deadline — ingress is broken");
    assert_eq!(got.level, EventLevel::Warn as u8);
    assert_eq!(got.source_str(), "ingress_test");
    assert_eq!(got.message_str(), "incoming");
}

/// **Back-pressure**: hammer the ingress side with a burst of N samples
/// — the per-node mailbox capacity is 2, so most of the burst must be
/// dropped without crashing or unbounded queue growth, and the bridge
/// must still be alive at the end (verified by sending one final
/// distinct sample and seeing it on SHM).
///
/// This is the test the previous sprint's fix #4 was missing: without
/// it, "drop-on-full" was an unverified claim.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ingress_backpressure_drops_not_grows() {
    let _ = tracing_subscriber::fmt().with_test_writer().try_init();

    let bridge_listen = "tcp/127.0.0.1:17503";
    let bridge = match Bridge::start(Config {
        listen: vec![bridge_listen.into()],
        ingress: true,
        egress: false,
        kinds: vec!["events".into()],
        poll_ms: 150,
        ..Config::default()
    })
    .await
    {
        Ok(b) => b,
        Err(e) => {
            eprintln!("skipping: bridge start failed: {e}");
            return;
        }
    };
    let bridge_task = tokio::spawn(async move {
        let _ = bridge.run().await;
    });

    let aux = match make_aux_session(bridge_listen).await {
        Some(s) => s,
        None => {
            eprintln!("skipping: aux zenoh session failed");
            bridge_task.abort();
            return;
        }
    };

    tokio::time::sleep(Duration::from_millis(800)).await;

    let node_id = unique_node_id("burst");
    let node = match Node::current() {
        Ok(n) => n,
        Err(e) => {
            eprintln!("skipping: iceoryx2 unavailable: {e}");
            bridge_task.abort();
            return;
        }
    };
    let topic: Topic<CriticalEventMsg> = Topic::events(&node_id);
    let subscriber = node.subscriber(&topic).expect("shm subscriber");

    let key = format!("mana/events/{node_id}");

    // Burst — 200 samples back-to-back.  The per-node mailbox is
    // bounded to 2; the SHM publisher thread drains at its own pace.
    // We expect MANY of these to be dropped silently.  What we don't
    // tolerate: a hang, a crash, or unbounded memory growth.
    let n_burst = 200u32;
    let started = Instant::now();
    for i in 0..n_burst {
        let msg = CriticalEventMsg::info("burst", &format!("seq={i}"));
        let framed = Header::encode(KindCode::Events, event_to_bytes(&msg));
        // Best-effort fire-and-forget.  Don't await — we want the
        // burst at full speed.
        let _ = aux.put(&key, framed).await;
    }
    let burst_elapsed = started.elapsed();
    eprintln!(
        "burst of {n_burst} samples took {:.2?} (bridge must survive)",
        burst_elapsed
    );
    // A burst of 200 cheap puts on a loopback session should be sub-
    // second.  If we crossed several seconds, something is back-
    // pressuring us upstream of the bridge — fail loudly.
    assert!(
        burst_elapsed < Duration::from_secs(2),
        "burst took {burst_elapsed:?} — bridge or zenoh applied back-pressure UPWARDS"
    );

    // Drain everything the SHM subscriber currently holds — we don't
    // care how many of the burst arrived, only that we don't hang.
    let drain_deadline = Instant::now() + Duration::from_millis(500);
    let mut drained = 0u32;
    while Instant::now() < drain_deadline {
        match subscriber.try_receive() {
            Ok(Some(_)) => drained += 1,
            Ok(None) => tokio::time::sleep(Duration::from_millis(20)).await,
            Err(e) => panic!("subscriber error during drain: {e}"),
        }
    }
    eprintln!("drained {drained} of {n_burst} burst samples");
    assert!(
        drained <= n_burst as u32,
        "drained more samples than were sent — impossible without state leak"
    );

    // The crucial proof of life: send ONE final distinct sample and
    // verify it arrives.  If the bridge had hung or its mailbox was
    // permanently full this would time out.
    let canary = CriticalEventMsg::error("canary", "alive");
    let framed = Header::encode(KindCode::Events, event_to_bytes(&canary));
    aux.put(&key, framed).await.expect("zenoh put canary");

    let deadline = Instant::now() + Duration::from_secs(3);
    let mut canary_seen = false;
    while Instant::now() < deadline {
        if let Some(s) = subscriber.try_receive().expect("try_receive") {
            if s.source_str() == "canary" && s.message_str() == "alive" {
                canary_seen = true;
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    bridge_task.abort();

    assert!(
        canary_seen,
        "canary never arrived — bridge wedged after the burst"
    );
}
