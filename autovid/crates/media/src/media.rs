//! Frame payload helpers: local files → base64 JPEG for model calls.

use std::collections::HashMap;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex, PoisonError};
use std::time::SystemTime;

use autovid_core::{Error, Result};
use base64::Engine;
use image::codecs::jpeg::JpegEncoder;
use image::imageops::FilterType;

pub const DEFAULT_MAX_WIDTH: u32 = 768;
pub const DEFAULT_QUALITY: u8 = 80;

type Key = (PathBuf, Option<SystemTime>, u32, u8);
static CACHE: LazyLock<Mutex<HashMap<Key, String>>> = LazyLock::new(Mutex::default);
const CACHE_MAX: usize = 128;

/// Read an image file and return it as a base64-encoded JPEG string.
///
/// Frames are downscaled to `max_width` (never upscaled) before encoding — decision and VLM calls
/// do not need full-resolution pixels, and payload size dominates cloud call cost.
///
/// Results are cached per (path, mtime): the same immutable frame is encoded repeatedly across
/// phases and the encode is deterministic. Bounded — payloads are large.
pub fn b64_jpeg(path: &Path, max_width: u32, quality: u8) -> Result<String> {
    let fail = |e: &dyn std::fmt::Display| Error::new(format!("cannot encode frame {}: {e}", path.display()));
    let meta = std::fs::metadata(path).map_err(|e| fail(&e))?;
    let key = (path.to_path_buf(), meta.modified().ok(), max_width, quality);
    if let Some(hit) = CACHE.lock().unwrap_or_else(PoisonError::into_inner).get(&key) {
        return Ok(hit.clone());
    }
    let encoded = encode(path, max_width, quality).map_err(|e| fail(&e))?;
    let mut cache = CACHE.lock().unwrap_or_else(PoisonError::into_inner);
    // shortcut: emptied when full instead of LRU eviction, like the probe cache.
    if cache.len() >= CACHE_MAX {
        cache.clear();
    }
    cache.insert(key, encoded.clone());
    Ok(encoded)
}

fn encode(path: &Path, max_width: u32, quality: u8) -> image::ImageResult<String> {
    let mut img = image::ImageReader::open(path)?.with_guessed_format()?.decode()?.to_rgb8();
    if img.width() > max_width {
        let ratio = f64::from(max_width) / f64::from(img.width());
        let height = ((f64::from(img.height()) * ratio).round() as u32).max(1);
        img = image::imageops::resize(&img, max_width, height, FilterType::CatmullRom); // PIL's default bicubic
    }
    let mut buf = Cursor::new(Vec::new());
    img.write_with_encoder(JpegEncoder::new_with_quality(&mut buf, quality))?;
    Ok(base64::engine::general_purpose::STANDARD.encode(buf.into_inner()))
}

pub fn data_uri(b64: &str) -> String {
    format!("data:image/jpeg;base64,{b64}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::tmp_dir;

    fn decoded_size(b64: &str) -> (u32, u32) {
        let bytes = base64::engine::general_purpose::STANDARD.decode(b64).unwrap();
        let img = image::load_from_memory_with_format(&bytes, image::ImageFormat::Jpeg).unwrap();
        (img.width(), img.height())
    }

    #[test]
    fn downscales_never_upscales_and_caches() {
        let dir = tmp_dir();
        let big = dir.join("big.png");
        image::RgbImage::from_pixel(1000, 501, image::Rgb([200, 30, 30])).save(&big).unwrap();
        let small = dir.join("small.jpg");
        image::RgbImage::from_pixel(100, 50, image::Rgb([0, 90, 0])).save(&small).unwrap();

        let b = b64_jpeg(&big, DEFAULT_MAX_WIDTH, DEFAULT_QUALITY).unwrap();
        assert_eq!(decoded_size(&b), (768, 385)); // round(501 * 0.768) = 385
        assert_eq!(b64_jpeg(&big, DEFAULT_MAX_WIDTH, DEFAULT_QUALITY).unwrap(), b);
        assert_eq!(decoded_size(&b64_jpeg(&small, DEFAULT_MAX_WIDTH, DEFAULT_QUALITY).unwrap()), (100, 50));
        assert_eq!(decoded_size(&b64_jpeg(&big, 256, 60).unwrap()).0, 256);

        assert!(b64_jpeg(&dir.join("nope.jpg"), 768, 80).unwrap_err().0.starts_with("cannot encode frame"));
        std::fs::write(dir.join("junk.jpg"), b"junk").unwrap();
        assert!(b64_jpeg(&dir.join("junk.jpg"), 768, 80).unwrap_err().0.starts_with("cannot encode frame"));
        assert_eq!(data_uri("QUJD"), "data:image/jpeg;base64,QUJD");
        let _ = std::fs::remove_dir_all(dir);
    }
}
