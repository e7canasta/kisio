use mana_monitor::app::AppState;
use mana_monitor::intern::Interner;

#[test]
fn selection_survives_node_drops() {
    let mut s = AppState::default();
    let mut intern = Interner::default();
    let a = intern.intern("a");
    let b = intern.intern("b");
    let c = intern.intern("c");
    s.upsert_node(a.clone(), &["events"]);
    s.upsert_node(b.clone(), &["events"]);
    s.upsert_node(c.clone(), &["events"]);
    s.move_selection(1); // "b"
    let mut alive = std::collections::BTreeSet::new();
    alive.insert(a);
    alive.insert(c);
    s.retain_nodes(&alive);
    s.rehydrate_selection();
    assert_eq!(s.nodes.len(), 2);
    assert!(s.selection.idx < s.nodes.len());
}

#[test]
fn selected_node_returns_correct_pair() {
    let mut s = AppState::default();
    let mut intern = Interner::default();
    s.upsert_node(intern.intern("alpha"), &["events"]);
    s.upsert_node(intern.intern("beta"), &["pulse"]);
    s.move_selection(1);
    let (id, _v) = s.selected_node().unwrap();
    assert_eq!(id.as_ref(), "beta");
}
