//! Model metadata extracted from OpenVINO IR metadata.yaml files.
//!
//! Enables automatic discovery of model task, class names, input size,
//! and other export-time parameters without user configuration.

use crate::dims::Dims;
use crate::task::Task;
use serde::{Deserialize, Serialize};

/// Metadata extracted from an OpenVINO IR model's `metadata.yaml`.
///
/// Contains the model's task type, input dimensions, class name mapping,
/// and export parameters. Populated by [`from_yaml`](Self::from_yaml)
/// or constructed manually via [`new`](Self::new).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelMetadata {
    /// YOLO task type (detect, segment, pose).
    pub task: Task,
    /// Expected input dimensions `(height, width)`.
    pub imgsz: Dims,
    /// Model stride (controls feature map grid size).
    pub stride: u32,
    /// Class ID → class name mapping. Index `i` gives the name for class `i`.
    /// Unknown classes fall back to `"object"`.
    pub names: Vec<String>,
    /// Model was exported with half-precision weights.
    pub half: bool,
    /// Model uses end-to-end (NMS-free) output format.
    pub end2end: bool,
    /// Pose keypoint dimensions `(num_keypoints, dims_per_kpt)`.
    /// `None` for non-pose tasks. COCO models use `(17, 3)`.
    pub kpt_shape: Option<(usize, usize)>,
    /// Number of mask coefficients in the output.
    /// `None` for non-segment tasks. YOLO segment models use 32.
    pub nm: Option<usize>,
    /// Human-readable model name (e.g. `"yolo11x-seg"`).
    pub model_name: String,
}

impl ModelMetadata {
    /// Create metadata manually with sensible defaults.
    ///
    /// Use [`from_yaml`](Self::from_yaml) for production metadata parsing.
    #[must_use]
    pub fn new(task: Task, imgsz: Dims) -> Self {
        Self {
            task,
            imgsz,
            stride: 32,
            names: vec!["object".to_string()],
            half: false,
            end2end: false,
            kpt_shape: None,
            nm: None,
            model_name: String::new(),
        }
    }

    /// Parse metadata from a `metadata.yaml` string (Ultralytics format).
    ///
    /// Only available with the `yaml` feature flag.
    ///
    /// The parser handles both `half` at top level and inside the `args`
    /// block (different Ultralytics versions place it in different locations).
    #[cfg(feature = "yaml")]
    pub fn from_yaml(yaml: &str) -> Result<Self, crate::error::ManaError> {
        use serde::Deserialize;

        #[derive(Deserialize)]
        struct YamlArgs {
            #[serde(default)]
            half: bool,
        }

        #[derive(Deserialize)]
        struct YamlMeta {
            task: Option<String>,
            imgsz: Option<Vec<u32>>,
            stride: Option<u32>,
            names: Option<std::collections::HashMap<usize, String>>,
            #[serde(default)]
            half: bool,
            #[serde(default)]
            end2end: bool,
            kpt_shape: Option<Vec<usize>>,
            #[serde(default)]
            args: Option<YamlArgs>,
            #[serde(default)]
            #[allow(dead_code)]
            description: Option<String>,
            #[serde(default)]
            #[allow(dead_code)]
            channels: Option<serde::de::IgnoredAny>,
            #[serde(default)]
            #[allow(dead_code)]
            batch: Option<serde::de::IgnoredAny>,
            #[serde(default)]
            #[allow(dead_code)]
            kpt_names: Option<serde::de::IgnoredAny>,
            #[serde(default)]
            #[allow(dead_code)]
            version: Option<serde::de::IgnoredAny>,
            #[serde(default)]
            #[allow(dead_code)]
            license: Option<serde::de::IgnoredAny>,
            #[serde(default)]
            #[allow(dead_code)]
            docs: Option<serde::de::IgnoredAny>,
            #[serde(default)]
            #[allow(dead_code)]
            author: Option<serde::de::IgnoredAny>,
            #[serde(default)]
            #[allow(dead_code)]
            date: Option<serde::de::IgnoredAny>,
        }

        let raw: YamlMeta = serde_yaml::from_str(yaml)
            .map_err(|e| crate::error::ManaError::Config(format!("invalid metadata yaml: {e}")))?;

        let task: Task = raw
            .task
            .as_deref()
            .unwrap_or("detect")
            .parse()
            .unwrap_or(Task::Detect);

        let imgsz: Dims = raw.imgsz.map_or(Dims::new(640, 640), |v| {
            Dims::new(
                v.first().copied().unwrap_or(640),
                v.get(1).copied().unwrap_or(640),
            )
        });

        let names_vec = {
            let m = raw.names.unwrap_or_default();
            if m.is_empty() {
                vec!["object".to_string()]
            } else {
                let max_idx = m.keys().max().copied().unwrap_or(0);
                let mut v = vec!["object".to_string(); max_idx + 1];
                for (k, name) in m {
                    v[k] = name;
                }
                v
            }
        };

        let kpt_shape = raw.kpt_shape.and_then(|v| {
            if v.len() >= 2 {
                Some((v[0], v[1]))
            } else {
                None
            }
        });

        let half = raw.half || raw.args.as_ref().map_or(false, |a| a.half);

        Ok(Self {
            task,
            imgsz,
            stride: raw.stride.unwrap_or(32),
            names: names_vec,
            half,
            end2end: raw.end2end,
            kpt_shape,
            nm: None,
            model_name: String::new(),
        })
    }
}
