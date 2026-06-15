//! Frame-source implementations, feature-gated by hardware support.

use crate::registry;
use crate::traits::{Frame, FrameSource};
use mana_core::ManaError;
use mana_io::{Source, SourceIterator};
use std::path::Path;

mod video_vaapi;

// ── IterSource (directory / image / video) — always compiled ──

/// Single frame-source implementation for all `SourceIterator`-based
/// sources. The same struct is used for images, directories, and video
/// files. Only the constructor path differs and may be feature-gated.
pub(super) struct IterSource {
    iter: SourceIterator,
}

#[cfg(feature = "video-vaapi")]
impl IterSource {
    /// Wrap an existing [`SourceIterator`] without re-validating paths.
    /// Used by feature-gated source factories (video-vaapi, …).
    pub(super) fn from_iter(iter: SourceIterator) -> Self {
        Self { iter }
    }
}

impl FrameSource for IterSource {
    fn next_frame(&mut self) -> Result<Option<Frame>, ManaError> {
        match self.iter.next() {
            Some(Ok((img, sm))) => Ok(Some(Frame {
                image: img,
                meta: sm.into(),
            })),
            Some(Err(e)) => Err(e),
            None => Ok(None),
        }
    }
}

fn make_iter_source(path: &Path) -> Result<IterSource, ManaError> {
    let source = if path.is_file() {
        Source::Image(path.to_path_buf())
    } else if path.is_dir() {
        Source::Directory(path.to_path_buf())
    } else {
        return Err(ManaError::config(format!(
            "source path not found: {}",
            path.display()
        )));
    };
    let iter = SourceIterator::new(source)?;
    Ok(IterSource { iter })
}

// ── image / directory registration ──

fn register_directory_image() {
    registry::sources().register("image", |config| {
        let path = registry::require_str(config, "path", "source.image")?;
        let p = Path::new(path);
        if !p.is_file() {
            return Err(ManaError::config(format!(
                "image source: path not a file: {path}"
            )));
        }
        make_iter_source(p)
            .map(|s| Box::new(s) as Box<dyn FrameSource>)
            .map_err(|e| ManaError::config(format!("image source: {e}")))
    });

    registry::sources().register("directory", |config| {
        let path = registry::require_str(config, "path", "source.directory")?;
        let p = Path::new(path);
        if !p.is_dir() {
            return Err(ManaError::config(format!(
                "directory source: path not a directory: {path}"
            )));
        }
        make_iter_source(p)
            .map(|s| Box::new(s) as Box<dyn FrameSource>)
            .map_err(|e| ManaError::config(format!("directory source: {e}")))
    });
}

// ── video software (video-rs) ──

#[cfg(feature = "video")]
fn register_video_software() {
    use mana_io::Source as IoSource;
    use std::path::PathBuf;

    registry::sources().register("video", |config| {
        let path = registry::require_str(config, "path", "source.video")?;
        let source = IoSource::Video(PathBuf::from(path));
        let iter = SourceIterator::new(source)
            .map_err(|e| ManaError::config(format!("video source: {e}")))?;
        Ok(Box::new(IterSource { iter }) as Box<dyn FrameSource>)
    });
}

// ── RTSP camera source (retina + ffmpeg decode) ──

#[cfg(any(feature = "source-rtsp", feature = "source-rtsp-vaapi"))]
fn build_rtsp_config(config: &toml::Value) -> Result<(mana_io::rtsp::RtspConfig, bool), ManaError> {
    use mana_io::rtsp::{RtspConfig, RtspDecode, RtspTransport};

    let url = registry::require_str(config, "url", "source.rtsp")?;
    let username = config
        .get("username")
        .and_then(|v| v.as_str())
        .map(String::from);
    let password = config
        .get("password")
        .and_then(|v| v.as_str())
        .map(String::from);
    let transport = config
        .get("transport")
        .and_then(|v| v.as_str())
        .map(|s| match s.to_lowercase().as_str() {
            "udp" => RtspTransport::Udp,
            _ => RtspTransport::Tcp,
        })
        .unwrap_or_default();
    let want_vaapi = config
        .get("decode")
        .and_then(|v| v.as_str())
        .map(|s| s.to_lowercase() == "vaapi")
        .unwrap_or(false);
    let keyframe_only = config
        .get("keyframe_only")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let decode = if want_vaapi {
        #[cfg(feature = "source-rtsp-vaapi")]
        {
            RtspDecode::Vaapi
        }
        #[cfg(not(feature = "source-rtsp-vaapi"))]
        {
            return Err(ManaError::config(
                "RTSP decode=vaapi requires --features source-rtsp-vaapi",
            ));
        }
    } else {
        RtspDecode::Software
    };

    Ok((
        RtspConfig {
            url: url.to_owned(),
            username,
            password,
            transport,
            decode,
            keyframe_only,
        },
        want_vaapi,
    ))
}

#[cfg(feature = "source-rtsp")]
fn register_rtsp() {
    registry::sources().register("rtsp", |config| {
        let (rtsp_config, vaapi) = build_rtsp_config(config)?;
        let source = if vaapi {
            #[cfg(feature = "source-rtsp-vaapi")]
            {
                mana_io::Source::RtspVaapi(rtsp_config)
            }
            #[cfg(not(feature = "source-rtsp-vaapi"))]
            {
                unreachable!()
            }
        } else {
            mana_io::Source::Rtsp(rtsp_config)
        };
        let iter = SourceIterator::new(source)
            .map_err(|e| ManaError::config(format!("rtsp source: {e}")))?;
        Ok(Box::new(IterSource { iter }) as Box<dyn FrameSource>)
    });
}

#[cfg(feature = "source-rtsp-vaapi")]
fn register_rtsp_vaapi() {
    registry::sources().register("rtsp-vaapi", |config| {
        let (rtsp_config, _) = build_rtsp_config(config)?;
        let source = mana_io::Source::RtspVaapi(rtsp_config);
        let iter = SourceIterator::new(source)
            .map_err(|e| ManaError::config(format!("rtsp-vaapi source: {e}")))?;
        Ok(Box::new(IterSource { iter }) as Box<dyn FrameSource>)
    });
}

/// Register all compiled-in frame sources.
pub fn register_all() {
    register_directory_image();

    #[cfg(feature = "video")]
    register_video_software();

    #[cfg(feature = "video-vaapi")]
    video_vaapi::register();

    #[cfg(feature = "source-rtsp")]
    register_rtsp();

    #[cfg(feature = "source-rtsp-vaapi")]
    register_rtsp_vaapi();
}
