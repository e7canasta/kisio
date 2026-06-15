//! Service discovery — enumerate `mana/<kind>/<node_id>` services.
//!
//! iceoryx2 0.5 exposes a `Service::list` API on the runtime config.  We
//! walk the published services and filter by the `mana/` prefix so the
//! caller can subscribe to any node that appears (or disappears) at
//! runtime without static configuration — the SCADA pattern.

use crate::error::ManaBusError;
use iceoryx2::prelude::*;
use iceoryx2::service::Service as ServiceTrait;

/// One discovered service entry.
#[derive(Debug, Clone)]
pub struct ServiceInfo {
    /// Full service name, e.g. `mana/pulse/cam_north`.
    pub name: String,
    /// Path segment after `mana/` (e.g. `pulse`, `events`, `detections`).
    pub kind: String,
    /// Node id segment after the kind.
    pub node_id: String,
}

/// List every active iceoryx2 service whose name starts with `mana/`.
///
/// `kind_filter` is an optional whitelist of kinds (e.g. `&["pulse",
/// "detections"]`).  Pass `&[]` to return everything under `mana/`.
pub fn list_mana_services(kind_filter: &[&str]) -> Result<Vec<ServiceInfo>, ManaBusError> {
    let cfg = iceoryx2::config::Config::global_config();
    let mut out = Vec::new();

    ipc::Service::list(cfg, |details| {
        let name = details.static_details.name().as_str().to_string();
        let parts: Vec<&str> = name.split('/').collect();
        if parts.len() == 3 && parts[0] == "mana" {
            let kind = parts[1];
            if kind_filter.is_empty() || kind_filter.contains(&kind) {
                out.push(ServiceInfo {
                    name: name.clone(),
                    kind: kind.to_string(),
                    node_id: parts[2].to_string(),
                });
            }
        }
        CallbackProgression::Continue
    })
    .map_err(|e| ManaBusError::Receive(format!("service list: {e}")))?;

    Ok(out)
}
