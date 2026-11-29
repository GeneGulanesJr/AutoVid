//! Organization stage: tags, quality flags, filename suggestions, search.
//!
//! Tags come from the temporal map the VLM already produced (activity, objects, environment,
//! camera motion) — no extra model calls. Every segment gets a deterministic, human-readable
//! suggested filename that keeps the source provenance; renames of extracted clips go through a
//! journal table (`renames`) so any filesystem change can be undone.

use std::path::Path;

use autovid_core::{Error, Result, db};
use autovid_core::config::Settings;
use autovid_llm::py_json_dumps;
use autovid_media::ingest::get_asset;
use rusqlite::{Connection, OptionalExtension, Row, params};
use serde::Serialize;
use serde_json::Value;
use unicode_normalization::UnicodeNormalization;

use crate::{fail_stage, py_str, truthy};

pub const MAX_SLUG_WORDS: usize = 6;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct OrganizeResult {
    pub asset_id: String,
    pub segments_tagged: usize,
    pub renames_applied: usize,
    pub notes: Vec<String>,
}

/// One `segments` row.
#[derive(Debug, Clone, PartialEq)]
pub struct Segment {
    pub id: i64,
    pub asset_id: String,
    pub start_s: f64,
    pub end_s: f64,
    pub description: String,
    pub tags_json: String,
    pub highlight_score: Option<f64>,
    pub quality_json: String,
    pub verdict: Option<String>,
    pub decision_confidence: Option<f64>,
    pub review_status: String,
    pub clip_path: Option<String>,
    pub suggested_name: Option<String>,
    pub created_at: String,
}

impl Segment {
    pub fn from_row(r: &Row) -> rusqlite::Result<Self> {
        Ok(Self {
            id: r.get("id")?,
            asset_id: r.get("asset_id")?,
            start_s: r.get("start_s")?,
            end_s: r.get("end_s")?,
            description: r.get("description")?,
            tags_json: r.get("tags_json")?,
            highlight_score: r.get("highlight_score")?,
            quality_json: r.get("quality_json")?,
            verdict: r.get("verdict")?,
            decision_confidence: r.get("decision_confidence")?,
            review_status: r.get("review_status")?,
            clip_path: r.get("clip_path")?,
            suggested_name: r.get("suggested_name")?,
            created_at: r.get("created_at")?,
        })
    }
}

/// Description → lowercase hyphenated filename fragment.
pub fn slugify(text: &str, max_words: usize) -> String {
    let ascii: String = text.nfkd().filter(char::is_ascii).collect::<String>().to_ascii_lowercase();
    let words: Vec<&str> = ascii.split(|c: char| !c.is_ascii_alphanumeric()).filter(|w| !w.is_empty()).take(max_words).collect();
    if words.is_empty() { "clip".into() } else { words.join("-") }
}

/// Merged, normalized tags from a temporal-map entry.
pub fn build_tags(analysis: &Value) -> Vec<String> {
    let mut tags = Vec::new();
    for key in ["activity", "environment"] {
        if let Some(v) = analysis.get(key).filter(|v| truthy(Some(v))) {
            tags.push(py_str(v).trim().to_lowercase());
        }
    }
    for obj in analysis.get("objects").and_then(Value::as_array).into_iter().flatten() {
        let tag = py_str(obj).trim().to_lowercase();
        if !tag.is_empty() {
            tags.push(tag);
        }
    }
    if let Some(motion) = analysis.get("camera_motion").filter(|v| truthy(Some(v)))
        && motion.as_str() != Some("static")
    {
        tags.push(format!("cam-{}", py_str(motion)));
    }
    let mut ordered: Vec<String> = Vec::with_capacity(tags.len());
    for tag in tags {
        if !ordered.contains(&tag) {
            ordered.push(tag);
        }
    }
    ordered
}

/// `segments.quality_json` (absent keys are not written).
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct QualityFlags {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub needs_review: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub low_decision_confidence: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weak_quality: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub uncertain_understanding: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quality_score: Option<f64>,
}

pub fn build_quality_flags(verdict: &str, decision_confidence: Option<f64>, quality_level: Option<i64>, uncertainty: Option<f64>) -> QualityFlags {
    let set = |b: bool| b.then_some(true);
    QualityFlags {
        needs_review: set(verdict != "accept"),
        low_decision_confidence: set(decision_confidence.is_some_and(|c| c < 0.5)),
        weak_quality: set(quality_level.is_some_and(|q| q <= 1)),
        uncertain_understanding: set(uncertainty.is_some_and(|u| u >= 0.6)),
        quality_score: quality_level.map(|q| q as f64 / 3.0),
    }
}

/// `<slug>__<asset8>__<start>-<end>.mp4` — readable + provenance-preserving.
pub fn suggested_name(asset_id: &str, start_s: f64, end_s: f64, description: &str) -> String {
    // slugify never returns "", so Python's `or tags[0]` fallback cannot apply.
    let asset8: String = asset_id.chars().skip(2).take(8).collect();
    format!("{}__{asset8}__{start_s:.3}-{end_s:.3}.mp4", slugify(description, MAX_SLUG_WORDS))
}

/// Tag every segment, suggest names, prepare the searchable catalog.
pub fn organize_asset(conn: &Connection, settings: &Settings, asset_id: &str) -> Result<OrganizeResult> {
    let _ = settings; // the Python signature takes settings; organize needs none of them
    if get_asset(conn, asset_id)?.is_none() {
        return Err(Error::new(format!("Unknown asset {asset_id}")));
    }
    db::job_start(conn, asset_id, "organize")?;
    organize(conn, asset_id).or_else(|e| {
        fail_stage(conn, asset_id, "organize", &e)?;
        Err(e)
    })
}

fn organize(conn: &Connection, asset_id: &str) -> Result<OrganizeResult> {
    let mut result = OrganizeResult { asset_id: asset_id.to_string(), ..OrganizeResult::default() };
    let windows: Vec<(f64, f64, Value)> = {
        let mut stmt = conn.prepare("SELECT window_start, window_end, response_json FROM analyses WHERE asset_id = ?1")?;
        let rows = stmt.query_map([asset_id], |r| Ok((r.get::<_, f64>(0)?, r.get::<_, f64>(1)?, r.get::<_, String>(2)?)))?;
        let mut out = Vec::new();
        for row in rows {
            let (ws, we, json) = row?;
            out.push((ws, we, serde_json::from_str(&json)?));
        }
        out
    };
    let segments: Vec<Segment> = {
        let mut stmt = conn.prepare("SELECT * FROM segments WHERE asset_id = ?1")?;
        stmt.query_map([asset_id], Segment::from_row)?.collect::<rusqlite::Result<_>>()?
    };

    for seg in &segments {
        // a segment (logical scene) contains every window it spans
        let mut tags: Vec<String> = Vec::new();
        let mut uncertainty: f64 = 0.0;
        for (_, _, data) in windows.iter().filter(|(ws, we, _)| *ws >= seg.start_s - 0.01 && *we <= seg.end_s + 0.01) {
            for tag in build_tags(data) {
                if !tags.contains(&tag) {
                    tags.push(tag);
                }
            }
            if let Some(u) = data.get("uncertainty").and_then(|u| u.as_f64().or_else(|| u.as_bool().map(f64::from))) {
                uncertainty = uncertainty.max(u);
            }
        }
        let quality_json = if seg.quality_json.is_empty() { "{}" } else { &seg.quality_json };
        let quality_level = serde_json::from_str::<Value>(quality_json).ok().and_then(|q| q.get("quality_level").and_then(Value::as_i64));
        let quality = build_quality_flags(
            seg.verdict.as_deref().filter(|v| !v.is_empty()).unwrap_or("accept"),
            seg.decision_confidence,
            quality_level,
            Some(uncertainty).filter(|u| *u != 0.0),
        );
        let name = suggested_name(asset_id, seg.start_s, seg.end_s, &seg.description);
        conn.execute(
            "UPDATE segments SET tags_json = ?1, quality_json = ?2, suggested_name = ?3 WHERE id = ?4",
            params![py_json_dumps(&tags, false), py_json_dumps(&quality, false), name, seg.id],
        )?;
        result.segments_tagged += 1;
    }
    conn.execute("UPDATE assets SET status = 'organized', updated_at = datetime('now') WHERE id = ?1", [asset_id])?;
    db::job_finish(conn, asset_id, "organize", None)?;
    Ok(result)
}

// ---------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------

/// A [`search`] hit: the segment and its asset's original filename.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchHit {
    pub segment: Segment,
    pub original_name: String,
}

/// Segments matching the query across description, tags, asset name (Python default limit 50).
///
/// Simple LIKE-based matching over a bounded catalog; an FTS index is the upgrade path once a
/// catalog outgrows it.
pub fn search(conn: &Connection, query: &str, limit: i64) -> Result<Vec<SearchHit>> {
    let pattern = format!("%{}%", query.trim().to_lowercase());
    let mut stmt = conn.prepare(
        "SELECT s.*, a.original_name FROM segments s
         JOIN assets a ON a.id = s.asset_id
         WHERE lower(s.description) LIKE ?1
            OR lower(s.tags_json) LIKE ?1
            OR lower(a.original_name) LIKE ?1
         ORDER BY s.highlight_score DESC
         LIMIT ?2",
    )?;
    let rows = stmt.query_map(params![pattern, limit], |r| Ok(SearchHit { segment: Segment::from_row(r)?, original_name: r.get("original_name")? }))?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

// ---------------------------------------------------------------------------
// Recoverable renames
// ---------------------------------------------------------------------------

/// Rename an extracted clip to its suggested name; journal the mapping. Returns the rename id.
pub fn apply_rename(conn: &Connection, segment_id: i64) -> Result<i64> {
    let seg = conn
        .query_row("SELECT * FROM segments WHERE id = ?1", [segment_id], Segment::from_row)
        .optional()?
        .ok_or_else(|| Error::new(format!("Unknown segment {segment_id}")))?;
    let Some(clip_path) = seg.clip_path.filter(|p| !p.is_empty()) else {
        return Err(Error::new(format!("Segment {segment_id} has no extracted clip to rename")));
    };
    let Some(suggested) = seg.suggested_name else {
        return Err(Error::new(format!("Segment {segment_id} has no suggested name (run organize first)")));
    };
    let old = Path::new(&clip_path);
    if !old.exists() {
        return Err(Error::new(format!("Clip file missing: {}", old.display())));
    }
    let new = old.with_file_name(&suggested);
    if new.exists() {
        return Err(Error::new(format!("Target name already exists: {}", new.display())));
    }
    std::fs::rename(old, &new)?;
    let (old_s, new_s) = (old.to_string_lossy(), new.to_string_lossy());
    conn.execute("UPDATE segments SET clip_path = ?1 WHERE id = ?2", params![new_s, segment_id])?;
    conn.execute("INSERT INTO renames (asset_id, old_path, new_path) VALUES (?1, ?2, ?3)", params![seg.asset_id, old_s, new_s])?;
    Ok(conn.last_insert_rowid())
}

/// Restore a journaled rename (only if it has not been reverted yet).
pub fn undo_rename(conn: &Connection, rename_id: i64) -> Result<()> {
    let row: Option<(String, String, Option<String>)> = conn
        .query_row("SELECT old_path, new_path, reverted_at FROM renames WHERE id = ?1", [rename_id], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
        .optional()?;
    let (old, new, reverted_at) = row.ok_or_else(|| Error::new(format!("Unknown rename {rename_id}")))?;
    if reverted_at.is_some() {
        return Err(Error::new(format!("Rename {rename_id} was already reverted")));
    }
    let (old_p, new_p) = (Path::new(&old), Path::new(&new));
    if new_p.exists() {
        std::fs::rename(new_p, old_p)?;
    } else if !old_p.exists() {
        return Err(Error::new(format!("Neither {new} nor {old} exists; cannot undo rename {rename_id}")));
    }
    conn.execute("UPDATE renames SET reverted_at = datetime('now') WHERE id = ?1", [rename_id])?;
    conn.execute("UPDATE segments SET clip_path = ?1 WHERE clip_path = ?2", params![old, new])?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use autovid_llm::WindowAnalysis;
    use serde_json::json;

    use super::*;
    use crate::analyze::analyze_asset;
    use crate::refine::cut_asset;
    use crate::testutil::*;

    /// Cut 3-scene clip: 3 accepted segments with extracted clips.
    fn cut() -> Sampled {
        let t = Sampled::new(3);
        let vlm = FakeVlm::new(|_, _, _| {
            Ok(WindowAnalysis {
                activity: Some("walking".into()),
                objects: vec!["stalls".into(), "umbrellas".into()],
                environment: Some("market".into()),
                camera_motion: Some("handheld".into()),
                ..analysis("A person walks through an outdoor market", 0.8, 0.1)
            })
        });
        analyze_asset(&t.conn, &t.coarse, &t.asset_id, &vlm, &heuristic(&t.conn)).unwrap();
        // heuristic continuity: the detector cuts at 3 s / 6 s split the windows into 3 scenes
        let decisions = with_tools(&t.conn, |name, _| match name {
            "decision_video_boundary" => Some(json!({"verdict": "boundary", "position_hint": "at", "cut_probability": 0.9, "confidence": 0.9})),
            "decision_video_segment" => Some(json!({"verdict": "accept", "is_highlight": 0.9, "self_contained": 0.9,
                "quality_level": 2, "quality_text": "", "confidence": 0.9})),
            _ => None,
        });
        cut_asset(&t.conn, &t.coarse, &t.asset_id, &decisions).unwrap();
        drop(decisions);
        t
    }

    fn segments(conn: &Connection) -> Vec<Segment> {
        query(conn, "SELECT * FROM segments ORDER BY start_s", Segment::from_row)
    }

    #[test]
    fn slugify_strips_and_limits() {
        assert_eq!(slugify("A Person walks, talks! Ünïcode…", MAX_SLUG_WORDS), "a-person-walks-talks-unicode");
        assert_eq!(slugify("one two three four five six seven eight", MAX_SLUG_WORDS), "one-two-three-four-five-six");
        assert_eq!(slugify("???", MAX_SLUG_WORDS), "clip");
        assert_eq!(slugify("ﬁve ½ cups", MAX_SLUG_WORDS), "five-12-cups"); // NFKD compatibility forms, as Python
    }

    #[test]
    fn build_tags_merges_analysis_fields() {
        let tags = build_tags(&json!({
            "activity": "Walking", "environment": "Market",
            "objects": ["stalls", " Umbrellas ", "stalls"], "camera_motion": "handheld"}));
        assert_eq!(tags, ["walking", "market", "stalls", "umbrellas", "cam-handheld"]);
        assert_eq!(build_tags(&json!({"error": "x", "camera_motion": "static"})), Vec::<String>::new());
    }

    #[test]
    fn quality_flags() {
        let flags = build_quality_flags("accept", Some(0.9), Some(2), Some(0.1));
        assert_eq!(flags, QualityFlags { quality_score: Some(2.0 / 3.0), ..QualityFlags::default() });
        assert_eq!(py_json_dumps(&flags, false), r#"{"quality_score": 0.6666666666666666}"#);
        let flagged = build_quality_flags("needs_evidence", Some(0.3), Some(1), Some(0.7));
        assert_eq!(
            py_json_dumps(&flagged, false),
            r#"{"needs_review": true, "low_decision_confidence": true, "weak_quality": true, "uncertain_understanding": true, "quality_score": 0.3333333333333333}"#
        );
    }

    #[test]
    fn suggested_name_keeps_provenance() {
        assert_eq!(suggested_name("a_abcdef1234567890", 3.0, 6.0, "Market walk"), "market-walk__abcdef12__3.000-6.000.mp4");
    }

    #[test]
    fn organize_tags_segments_and_updates_status() {
        let t = cut();
        assert_eq!(organize_asset(&t.conn, &t.coarse, &t.asset_id).unwrap().segments_tagged, 3);
        for s in segments(&t.conn) {
            let tags: Vec<String> = serde_json::from_str(&s.tags_json).unwrap();
            assert!(tags.contains(&"walking".into()) && tags.contains(&"market".into()), "{tags:?}");
            let quality: Value = serde_json::from_str(&s.quality_json).unwrap();
            assert!((quality["quality_score"].as_f64().unwrap() - 2.0 / 3.0).abs() < 1e-9);
            assert!(quality.get("needs_review").is_none());
            let name = s.suggested_name.unwrap();
            assert!(name.starts_with("a-person-walks-through-an-outdoor__"), "{name}");
            assert!(name.ends_with(&format!("{:.3}-{:.3}.mp4", s.start_s, s.end_s)));
        }
        assert_eq!(status(&t.conn, &t.asset_id), "organized");
        assert!(db::job_done(&t.conn, &t.asset_id, "organize").unwrap());
    }

    #[test]
    fn search_finds_by_description_and_tags() {
        let t = cut();
        organize_asset(&t.conn, &t.coarse, &t.asset_id).unwrap();
        let hits = search(&t.conn, "market", 50).unwrap();
        assert_eq!(hits.len(), 3);
        assert!(hits.iter().all(|h| h.segment.tags_json.contains("\"market\"") && h.original_name == "ms.mp4"));
        assert_eq!(search(&t.conn, "nonexistent-thing", 50).unwrap().len(), 0);
        assert_eq!(search(&t.conn, "  MS.MP4 ", 2).unwrap().len(), 2); // asset name, trimmed, limited
    }

    #[test]
    fn rename_and_undo_roundtrip() {
        let t = cut();
        organize_asset(&t.conn, &t.coarse, &t.asset_id).unwrap();
        let seg = segments(&t.conn).remove(0);
        let old = std::path::PathBuf::from(seg.clip_path.clone().unwrap());
        assert!(old.exists());

        let rename_id = apply_rename(&t.conn, seg.id).unwrap();
        let clip = |id| -> String { t.conn.query_row("SELECT clip_path FROM segments WHERE id = ?1", [id], |r| r.get(0)).unwrap() };
        let new = std::path::PathBuf::from(clip(seg.id));
        assert!(new.exists() && !old.exists());
        // provenance stays embedded in the suggested name
        assert!(new.to_string_lossy().ends_with(&format!("{:.3}-{:.3}.mp4", seg.start_s, seg.end_s)));

        undo_rename(&t.conn, rename_id).unwrap();
        let restored = std::path::PathBuf::from(clip(seg.id));
        assert!(restored == old && restored.exists());
        assert!(undo_rename(&t.conn, rename_id).unwrap_err().0.contains("already reverted"));
        assert_eq!(undo_rename(&t.conn, 999).unwrap_err().0, "Unknown rename 999");
    }

    #[test]
    fn rename_requires_organized_segment() {
        let t = cut();
        let seg = segments(&t.conn).remove(0);
        assert!(apply_rename(&t.conn, seg.id).unwrap_err().0.contains("no suggested name"));
        assert_eq!(apply_rename(&t.conn, 999).unwrap_err().0, "Unknown segment 999");
    }

    /// Real-data check against the Python app: `AUTOVID_ORGANIZE_CHECK=<copy of a catalog db>`
    /// whose segments the Python `organize_asset` already wrote; re-organizing must reproduce
    /// every `tags_json` / `quality_json` / `suggested_name` byte for byte. Never point it at a live catalog.
    #[test]
    #[ignore = "needs a catalog copy organized by the Python app"]
    fn organize_matches_python_on_a_catalog_copy() {
        let db_path = std::env::var("AUTOVID_ORGANIZE_CHECK").expect("AUTOVID_ORGANIZE_CHECK");
        let conn = Connection::open(&db_path).unwrap();
        let before = segments(&conn);
        let ids: Vec<String> = query(&conn, "SELECT DISTINCT asset_id FROM segments", |r| r.get(0));
        for id in &ids {
            organize(&conn, id).unwrap();
        }
        let after = segments(&conn);
        let mut diffs = 0;
        for (b, a) in before.iter().zip(&after) {
            if (&b.tags_json, &b.quality_json, &b.suggested_name) != (&a.tags_json, &a.quality_json, &a.suggested_name) {
                diffs += 1;
                eprintln!("segment {}:\n  py {} {} {:?}\n  rs {} {} {:?}", b.id, b.tags_json, b.quality_json, b.suggested_name, a.tags_json, a.quality_json, a.suggested_name);
            }
        }
        eprintln!("{} segments over {} assets, {diffs} differ", after.len(), ids.len());
        assert_eq!(diffs, 0);
    }
}
