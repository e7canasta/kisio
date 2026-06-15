use mana_monitor::app::AppState;
use mana_monitor::domain::{Alarm, Severity};
use mana_monitor::intern::{Interner, NodeId};

fn alarm(node: NodeId, sev: Severity, ts: u64) -> Alarm {
    Alarm {
        node,
        severity: sev,
        source: "src".into(),
        message: format!("m{ts}"),
        ts_ns: ts,
    }
}

#[test]
fn ring_keeps_only_last_cap_events() {
    let mut s = AppState::default();
    let mut intern = Interner::default();
    let n = intern.intern("n");
    s.ring.cap = 4;
    for i in 0..10u64 {
        s.ring.push(alarm(n.clone(), Severity::Info, i));
    }
    assert_eq!(s.ring.items.len(), 4);
    assert_eq!(s.ring.items.front().unwrap().ts_ns, 6);
    assert_eq!(s.ring.items.back().unwrap().ts_ns, 9);
}

#[test]
fn pause_does_not_grow_ring() {
    let mut s = AppState::default();
    let mut intern = Interner::default();
    let n = intern.intern("n");
    s.ring.cap = 100;
    s.ring.push(alarm(n.clone(), Severity::Info, 1));
    s.ring.paused = true;
    for i in 2..10u64 {
        let ok = s.ring.push(alarm(n.clone(), Severity::Info, i));
        assert!(!ok);
    }
    assert_eq!(s.ring.items.len(), 1);
    s.ring.paused = false;
    assert!(s.ring.push(alarm(n.clone(), Severity::Info, 99)));
    assert_eq!(s.ring.items.len(), 2);
}
