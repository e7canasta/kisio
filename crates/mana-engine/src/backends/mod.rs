//! Inference-backend implementations.
//!
//! OpenVINO is always compiled-in. Each backend registers itself in the
//! global registry via `register_all()`.

use crate::registry;
use crate::traits::{InferBackend, InferOutput};
use mana_core::{Device, ManaError, ModelMetadata};
use mana_models::{ManaSession, ModelRegistry};
use std::path::Path;

mod onnx;

// ── Session backend — wraps a ManaSession into an InferBackend ──

/// Adapter that wraps a [`ManaSession`] and implements [`InferBackend`].
pub struct SessionBackend {
    session: ManaSession,
    cached: Vec<(Vec<f32>, Vec<usize>)>,
}

impl SessionBackend {
    /// Create a new backend from an already-loaded session.
    pub fn new(session: ManaSession) -> Self {
        Self {
            session,
            cached: Vec::new(),
        }
    }
}

impl InferBackend for SessionBackend {
    fn infer(&mut self, input_tensor: &[f32]) -> Result<InferOutput, ManaError> {
        let tensor = self.session.create_input_tensor(input_tensor)?;

        let all = self.session.infer_all(&tensor)?;

        let num_outputs = all.len();

        for i in 0..num_outputs {
            let data = self.session.get_output_data_f32(&all[i])?;

            let shape = all[i]
                .get_shape()
                .map_err(|e| ManaError::Inference(e.to_string()))?;
            let dims: Vec<usize> = shape.get_dimensions().iter().map(|&d| d as usize).collect();

            if i < self.cached.len() {
                self.cached[i] = (data, dims);
            } else {
                self.cached.push((data, dims));
            }
        }

        let (tensors, shapes): (Vec<_>, Vec<_>) = (0..num_outputs)
            .map(|i| std::mem::take(&mut self.cached[i]))
            .unzip();

        Ok(InferOutput { tensors, shapes })
    }

    fn metadata(&self) -> &ModelMetadata {
        &self.session.metadata
    }
}

// ── OpenVINO factory ──

fn register_openvino() {
    registry::backends().register("openvino", |config| {
        let models_dir = crate::registry::require_str(config, "dir", "inference.dir / model.dir")?;
        let model_name = crate::registry::require_str(config, "name", "inference.name / model.name")?;
        let precision = config.get("precision").and_then(|v| v.as_str()).unwrap_or("fp16");
        let device_str = config.get("device").and_then(|v| v.as_str()).unwrap_or("cpu");

        let models_dir = Path::new(models_dir);
        if !models_dir.exists() {
            return Err(ManaError::config(format!(
                "models dir not found: {}",
                models_dir.display()
            )));
        }

        let registry = ModelRegistry::discover(models_dir)
            .map_err(|e| ManaError::config(format!("model registry: {e}")))?;

        let key = if precision == "fp32" {
            format!("{}@fp32", model_name)
        } else {
            model_name.to_string()
        };

        let entry = registry
            .get(&key)
            .ok_or_else(|| ManaError::config(format!(
                "model '{key}' not found in registry"
            )))?;

        let device = Device::parse(device_str);

        let session = ManaSession::load(
            &entry.xml_path,
            &entry.bin_path,
            device,
            entry.metadata.clone(),
        )
        .map_err(|e| ManaError::config(format!("session: {e}")))?;

        Ok(Box::new(SessionBackend::new(session)) as Box<dyn InferBackend>)
    });
}

/// Register all compiled-in inference backends.
pub fn register_all() {
    register_openvino();
    #[cfg(feature = "backend-onnx")]
    onnx::register();
}
