use mana_supervisor::{NodeConfig, RestartPolicy, SupervisorConfig};

#[test]
fn defaults_round_trip_empty_toml() {
    let cfg: SupervisorConfig = SupervisorConfig::from_toml("").unwrap();
    assert_eq!(cfg.supervisor.node_id, "supervisor");
    assert!(cfg.supervisor.restart_on_fatal);
    assert!(cfg.nodes.is_empty());
    assert_eq!(cfg.unit_for("cam_north"), "mana-cam_north.service");
    assert_eq!(cfg.policy_for("cam_north"), RestartPolicy::OnFatal);
}

#[test]
fn explicit_node_override() {
    let body = r#"
[supervisor]
node_id = "sup1"
default_unit_template = "vision-{node_id}@gpu0.service"

[nodes.cam_north]
unit = "mana-cam-north.service"
restart_policy = "on-pulse-stale"

[nodes.cam_south]
restart_policy = "any"
"#;
    let cfg = SupervisorConfig::from_toml(body).unwrap();
    assert_eq!(cfg.supervisor.node_id, "sup1");
    assert_eq!(cfg.unit_for("cam_north"), "mana-cam-north.service");
    assert_eq!(cfg.policy_for("cam_north"), RestartPolicy::OnPulseStale);
    // cam_south uses the template.
    assert_eq!(cfg.unit_for("cam_south"), "vision-cam_south@gpu0.service");
    assert_eq!(cfg.policy_for("cam_south"), RestartPolicy::Any);
    // Unknown node falls back to template + OnFatal.
    assert_eq!(cfg.unit_for("ghost"), "vision-ghost@gpu0.service");
    assert_eq!(cfg.policy_for("ghost"), RestartPolicy::OnFatal);

    // Sanity on shape.
    let _: &NodeConfig = cfg.nodes.get("cam_north").unwrap();
}
