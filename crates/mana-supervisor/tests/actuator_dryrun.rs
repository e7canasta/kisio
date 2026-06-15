use mana_supervisor::actuator::{Actuator, DryRunActuator};

#[test]
fn dry_run_returns_ok_and_counts() {
    let a = DryRunActuator::default();
    a.restart("foo.service").unwrap();
    a.restart("bar.service").unwrap();
    a.restart("baz.service").unwrap();
    assert_eq!(a.invocations(), 3);
}
