//! Output shapes of the d1 decision tools ([`crate::d1`]).
//!
//! Validating each tool's output against these keeps a mismatch between a tool and its parser a
//! loud, typed error instead of silently wrong data.

use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};

type Check = Result<(), String>;

fn unit(field: &str, x: f64) -> Check {
    if (0.0..=1.0).contains(&x) { Ok(()) } else { Err(format!("{field}: should be between 0 and 1, got {x}")) }
}

fn level(field: &str, x: i64, max: Option<i64>) -> Check {
    if x >= 0 && max.is_none_or(|m| x <= m) {
        Ok(())
    } else {
        Err(format!("{field}: should be between 0 and {}, got {x}", max.map_or("∞".into(), |m| m.to_string())))
    }
}

/// Deserialize then range-check: `T::from_value(&raw)`.
pub trait Shape: DeserializeOwned {
    fn check(&self) -> Check;

    fn from_value(raw: &Value) -> Result<Self, String> {
        let out = Self::deserialize(raw).map_err(|e| e.to_string())?;
        out.check()?;
        Ok(out)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct VideoRegionOutput {
    pub action: String,
    #[serde(default)]
    pub suggested_interval_s: Option<f64>,
    pub has_content: f64,
    pub ambiguity_level: i64,
    pub ambiguity_text: String,
    pub confidence: f64,
    #[serde(default)]
    pub details: Map<String, Value>,
}

impl Shape for VideoRegionOutput {
    fn check(&self) -> Check {
        if let Some(s) = self.suggested_interval_s
            && s.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
        {
            return Err(format!("suggested_interval_s: should be greater than 0, got {s}"));
        }
        unit("has_content", self.has_content)?;
        level("ambiguity_level", self.ambiguity_level, None)?;
        unit("confidence", self.confidence)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct VideoBoundaryOutput {
    pub verdict: String,
    pub position_hint: String,
    pub cut_probability: f64,
    pub confidence: f64,
    #[serde(default)]
    pub details: Map<String, Value>,
}

impl Shape for VideoBoundaryOutput {
    fn check(&self) -> Check {
        unit("cut_probability", self.cut_probability)?;
        unit("confidence", self.confidence)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct VideoContinuityOutput {
    /// `same_scene` | `different_scene` | `needs_verification`
    pub relation: String,
    pub shared_subjects: f64,
    pub change_level: i64,
    pub change_text: String,
    pub confidence: f64,
    #[serde(default)]
    pub details: Map<String, Value>,
}

impl Shape for VideoContinuityOutput {
    fn check(&self) -> Check {
        unit("shared_subjects", self.shared_subjects)?;
        level("change_level", self.change_level, Some(3))?;
        unit("confidence", self.confidence)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct MusicSequenceOutput {
    /// approve | `replace_clip` | `slow_pace` | `fast_pace`
    pub action: String,
    /// none | pacing | repetition | `mood_fit`
    pub concern: String,
    pub confidence: f64,
    #[serde(default)]
    pub details: Map<String, Value>,
}

impl Shape for MusicSequenceOutput {
    fn check(&self) -> Check {
        unit("confidence", self.confidence)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct MusicMoodOutput {
    /// calm | neutral | energetic | driving
    pub mood: String,
    pub energy_level: i64,
    pub builds: f64,
    pub confidence: f64,
    #[serde(default)]
    pub details: Map<String, Value>,
}

impl Shape for MusicMoodOutput {
    fn check(&self) -> Check {
        level("energy_level", self.energy_level, Some(3))?;
        unit("builds", self.builds)?;
        unit("confidence", self.confidence)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct VideoSegmentOutput {
    pub verdict: String,
    pub is_highlight: f64,
    pub self_contained: f64,
    pub quality_level: i64,
    pub quality_text: String,
    pub confidence: f64,
    #[serde(default)]
    pub details: Map<String, Value>,
}

impl Shape for VideoSegmentOutput {
    fn check(&self) -> Check {
        unit("is_highlight", self.is_highlight)?;
        unit("self_contained", self.self_contained)?;
        level("quality_level", self.quality_level, Some(3))?;
        unit("confidence", self.confidence)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ShotLookOutput {
    /// overcast | lush | golden | night | water | people
    pub look: String,
    pub exposure_level: i64,
    pub confidence: f64,
    #[serde(default)]
    pub details: Map<String, Value>,
}

impl Shape for ShotLookOutput {
    fn check(&self) -> Check {
        level("exposure_level", self.exposure_level, Some(2))?;
        unit("confidence", self.confidence)
    }
}
