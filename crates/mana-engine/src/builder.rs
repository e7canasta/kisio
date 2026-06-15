//! Pipeline builder — single TOML parse, pure registry dispatch.

use crate::config::PipelineConfig;
use crate::engine::Pipeline;
use crate::traits::Annotator;
use mana_core::{ManaError, NmsParams};

/// Build a [`Pipeline`] from a TOML configuration file.
///
/// Parses the TOML once, derives [`PipelineConfig`] from the raw value,
/// and passes sub-tables directly to each registry factory. Model config
/// is merged into the inference sub-table so backend factories have
/// access to `name`, `dir`, `precision`, etc.
pub fn build_from_toml<P: AsRef<std::path::Path>>(
    toml_path: P,
) -> Result<
    (
        Pipeline<Box<dyn crate::traits::InferBackend>, Box<dyn crate::traits::Postprocessor>>,
        PipelineConfig,
    ),
    ManaError,
> {
    // 1. Register all compiled-in implementations
    crate::register_all();

    // 2. Parse TOML once
    let path = toml_path.as_ref();
    let raw: toml::Value = std::fs::read_to_string(path)
        .map_err(|e| ManaError::io(format!("read {path:?}: {e}")))
        .and_then(|s| {
            toml::from_str(&s).map_err(|e| ManaError::config(format!("parse {path:?}: {e}")))
        })?;

    let cfg: PipelineConfig = raw
        .clone()
        .try_into()
        .map_err(|e| ManaError::config(format!("invalid config: {e}")))?;

    // 3. Build source via registry
    let toml_source = raw
        .get("source")
        .cloned()
        .unwrap_or(toml::Value::Table(toml::value::Table::new()));
    let source = crate::registry::sources().build(&cfg.source.source_type, &toml_source)?;

    // 4. Build backend via registry — merge [model] into [inference]
    let toml_inference = {
        let mut tbl = raw
            .get("inference")
            .and_then(|v| v.as_table())
            .cloned()
            .unwrap_or_default();
        if let Some(model) = raw.get("model") {
            for (k, v) in model.as_table().iter().flat_map(|m| m.iter()) {
                tbl.entry(k.clone()).or_insert_with(|| v.clone());
            }
        }
        toml::Value::Table(tbl)
    };
    let backend = crate::registry::backends().build(&cfg.inference.backend, &toml_inference)?;

    // 5. Postprocessor + annotator via registry
    let postprocessor = crate::registry::postprocessors()
        .build("default", &toml::Value::Table(toml::value::Table::new()))?;
    let mut annotator = crate::registry::annotators()
        .build("default", &toml::Value::Table(toml::value::Table::new()))?;
    annotator.set_draw_polygons(cfg.output.draw_polygons);

    // 6. Assemble
    let nms = NmsParams {
        confidence_threshold: cfg.postprocess.confidence,
        iou_threshold: cfg.postprocess.iou,
        max_det: cfg.postprocess.max_det,
    };

    let mut pipeline = Pipeline::new(
        source,
        backend,
        postprocessor,
        annotator,
        nms,
        cfg.preprocess.crop,
    );

    let raw_branches = raw
        .get("branches")
        .and_then(toml::Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    if raw_branches.len() != cfg.branches.len() {
        return Err(ManaError::config("invalid inference branch configuration"));
    }
    for (branch_cfg, raw_branch) in cfg.branches.iter().zip(raw_branches) {
        let mut inference = raw_branch
            .get("inference")
            .and_then(toml::Value::as_table)
            .cloned()
            .unwrap_or_default();
        if let Some(model) = raw_branch.get("model").and_then(toml::Value::as_table) {
            for (key, value) in model {
                inference
                    .entry(key.clone())
                    .or_insert_with(|| value.clone());
            }
        }
        let branch_backend = crate::registry::backends().build(
            &branch_cfg.inference.backend,
            &toml::Value::Table(inference),
        )?;
        let branch_nms = NmsParams {
            confidence_threshold: branch_cfg.postprocess.confidence,
            iou_threshold: branch_cfg.postprocess.iou,
            max_det: branch_cfg.postprocess.max_det,
        };
        let precision = if branch_cfg.model.precision.eq_ignore_ascii_case("fp16") {
            "FP16"
        } else {
            "FP32"
        };
        pipeline.add_inference_branch(
            &branch_cfg.id,
            branch_backend,
            branch_nms,
            &branch_cfg.inference.device,
            precision,
        )?;
    }

    Ok((pipeline, cfg))
}
