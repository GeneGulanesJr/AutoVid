//! Storyboard selection: objective + duration + style → ordered EDL.
//!
//! Selection runs over the accepted-segment catalog only (`verdict='accept'`, review status not
//! pending), scored by highlight score weighted by decision confidence. Constraints:
//!
//! - **Pacing**: each style defines a preferred clip-length range; longer clips are trimmed at
//!   their tail (source provenance keeps the original end).
//! - **Diversity**: adjacent items from the same asset, or sharing most tags, are avoided when an
//!   alternative exists (duplicate-content guard).
//! - **Shape**: when the pool allows, the earliest clip opens (a natural beginning) and the
//!   highest-scoring clip closes (a strong ending); the middle fills by score.
//!
//! Deterministic: same catalog + same inputs → same EDL.

use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap};

use autovid_core::edl::{self, Edl, EdlItem};
use autovid_core::{Error, Result};
use rusqlite::Connection;
use serde_json::Value;

use crate::{py_round, py_str};

/// style → (`min_clip_s`, `max_clip_s`)
pub const STYLE_CLIP_LENGTHS: [(&str, (f64, f64)); 5] = [
    ("fast_paced", (1.5, 5.0)),
    ("social", (2.0, 8.0)),
    ("cinematic", (4.0, 12.0)),
    ("informative", (3.0, 20.0)),
    ("food", (2.5, 5.0)),
];
pub const DEFAULT_STYLE: &str = "cinematic";
/// Never exceed target × this unless the pool is smaller.
pub const OVERSHOOT_TOLERANCE: f64 = 1.2;
/// Adjacent items sharing more than this tag fraction are "similar".
pub const TAG_OVERLAP_MAX: f64 = 0.5;

pub(crate) const NO_SEGMENTS: &str = "no accepted segments in the catalog — run the cut stage first";

/// A style's clip-length range; unknown styles get the cinematic one.
pub fn clip_lengths(style: &str) -> (f64, f64) {
    STYLE_CLIP_LENGTHS.iter().find(|(s, _)| *s == style).map_or((4.0, 12.0), |(_, r)| *r)
}

#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    pub segment_id: i64,
    pub asset_id: String,
    pub start_s: f64,
    pub end_s: f64,
    pub highlight: f64,
    pub confidence: f64,
    pub tags: BTreeSet<String>,
}

impl Candidate {
    pub fn duration_s(&self) -> f64 {
        self.end_s - self.start_s
    }

    pub fn score(&self) -> f64 {
        self.highlight * (0.5 + 0.5 * self.confidence)
    }
}

/// Python's sort key `(-c.score, c.start_s)`.
pub(crate) fn by_rank(a: &Candidate, b: &Candidate) -> Ordering {
    b.score().total_cmp(&a.score()).then(a.start_s.total_cmp(&b.start_s))
}

/// Shared tags over all tags (0 when both are empty).
pub(crate) fn tag_overlap(a: &BTreeSet<String>, b: &BTreeSet<String>) -> f64 {
    a.intersection(b).count() as f64 / a.union(b).count().max(1) as f64
}

/// Accepted segments, plus anything a human approved in review.
///
/// The decision layer's conservative fallbacks (`needs_evidence`, `flag_review`) go to the review
/// queue; an approval there makes a segment storyboard-eligible even though the model never
/// accepted it.
pub fn load_candidates(conn: &Connection) -> Result<Vec<Candidate>> {
    let mut stmt = conn.prepare(
        "SELECT id, asset_id, start_s, end_s, highlight_score, decision_confidence,
                tags_json FROM segments
         WHERE ((verdict = 'accept' AND review_status != 'pending')
                OR review_status = 'approved')",
    )?;
    let rows = stmt.query_map([], |r| {
        let tags_json: Option<String> = r.get(6)?;
        let tags = match serde_json::from_str(tags_json.as_deref().filter(|t| !t.is_empty()).unwrap_or("[]")) {
            Ok(Value::Array(items)) => items.iter().map(py_str).collect(),
            _ => BTreeSet::new(),
        };
        Ok(Candidate {
            segment_id: r.get(0)?,
            asset_id: r.get(1)?,
            start_s: r.get(2)?,
            end_s: r.get(3)?,
            highlight: r.get::<_, Option<f64>>(4)?.unwrap_or(0.0),
            confidence: r.get::<_, Option<f64>>(5)?.unwrap_or(0.0),
            tags,
        })
    })?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

fn trim(c: &Candidate, style: &str) -> (f64, f64) {
    let (_, hi) = clip_lengths(style);
    let end = if c.duration_s() > hi { c.start_s + hi } else { c.end_s };
    (c.start_s, end)
}

fn similar(a: &Candidate, b: &Candidate) -> bool {
    if a.asset_id == b.asset_id {
        return true;
    }
    if a.tags.is_empty() || b.tags.is_empty() {
        return false;
    }
    tag_overlap(&a.tags, &b.tags) > TAG_OVERLAP_MAX
}

/// Build an EDL from the accepted-segment catalog (Python defaults: style `cinematic`, name
/// `rough-cut`, persist true).
///
/// `persist=false` builds the selection without storing it — the storyboard document flow wraps
/// the items into scenes and persists those instead.
pub fn select_clips(
    conn: &Connection,
    objective: &str,
    target_duration_s: f64,
    style: &str,
    name: &str,
    persist: bool,
) -> Result<Edl> {
    if style == "food" {
        return select_food(conn, objective, target_duration_s, name, persist);
    }
    let mut ranked = load_candidates(conn)?;
    if ranked.is_empty() {
        return Err(Error::new(NO_SEGMENTS));
    }
    ranked.sort_by(by_rank);

    let mut chosen: Vec<&Candidate> = Vec::new();
    let mut total = 0.0;
    let budget = target_duration_s * OVERSHOOT_TOLERANCE;
    for cand in &ranked {
        if total >= target_duration_s {
            break;
        }
        let length = trim(cand, style).1 - cand.start_s; // budget the trimmed length we'll actually emit
        if total + length > budget && !chosen.is_empty() {
            continue;
        }
        chosen.push(cand);
        total += length;
    }
    if chosen.is_empty() {
        chosen.push(&ranked[0]);
    }

    // Ordering: earliest-clip opening, strongest closing, score-ordered middle.
    chosen.sort_by(|a, b| by_rank(a, b));
    let opener = (0..chosen.len()).fold(0, |m, i| if chosen[i].start_s < chosen[m].start_s { i } else { m });
    let closer = (0..chosen.len()).fold(0, |m, i| if chosen[i].score() > chosen[m].score() { i } else { m });
    // Diversity pass: avoid adjacent similar clips when a swap exists.
    let mut remaining: Vec<&Candidate> =
        (0..chosen.len()).filter(|&i| i != opener && i != closer).map(|i| chosen[i]).collect();
    let mut ordered = vec![chosen[opener]];
    while !remaining.is_empty() {
        let prev = ordered[ordered.len() - 1];
        let pick = remaining.iter().position(|c| !similar(prev, c)).unwrap_or(0);
        ordered.push(remaining.remove(pick));
    }
    if closer != opener {
        ordered.push(chosen[closer]);
    }

    let items = ordered
        .iter()
        .map(|c| {
            let (start, end) = trim(c, style);
            EdlItem::new(c.segment_id, c.asset_id.clone(), py_round(start, 3), py_round(end, 3))
        })
        .collect();
    let mut board = Edl {
        name: name.into(),
        objective: objective.into(),
        style: style.into(),
        target_duration_s,
        items,
        ..Edl::default()
    };
    if persist {
        edl::save(conn, &mut board)?;
    }
    Ok(board)
}

fn dish_key(name: &str) -> String {
    let n = name.to_lowercase().trim().to_string();
    if n.ends_with('s') && !n.ends_with("ss") { n[..n.len() - 1].to_string() } else { n }
}

/// Fold "pork siomai" / "steamed siomai" into "siomai": the shortest listed name it ends with.
fn canonical_dishes(names: &BTreeSet<String>) -> HashMap<String, String> {
    let toks: Vec<(&String, Vec<&str>)> = names.iter().map(|n| (n, n.split_whitespace().collect())).collect();
    toks.iter()
        .map(|(n, t)| {
            let mut best: Option<&(&String, Vec<&str>)> = None;
            for m in toks.iter().filter(|(_, u)| t.ends_with(u)) {
                if best.is_none_or(|b| m.1.len() < b.1.len()) {
                    best = Some(m);
                }
            }
            ((*n).clone(), best.map_or_else(|| (*n).clone(), |b| b.0.clone()))
        })
        .collect()
}

/// One food shot: (file name, window start, end, segment id, asset id).
#[derive(Debug, Clone, PartialEq)]
struct Shot {
    name: String,
    start: f64,
    end: f64,
    segment_id: i64,
    asset_id: String,
}

/// JSON `float(x or 0)`.
fn num(v: Option<&Value>) -> f64 {
    v.and_then(|v| v.as_f64().or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))).unwrap_or(0.0)
}

/// Food-vlog edit: one shot per distinct dish, in the order it was eaten.
///
/// shortcut: variants fold into the shortest dish name they end with ("shrimp siomai" ->
/// "siomai"), and the shot is the first seconds of the dish's best window because the VLM says
/// which dishes a window shows, not when. Upgrade: per-frame dish timing, finer variants.
fn select_food(conn: &Connection, objective: &str, target_duration_s: f64, name: &str, persist: bool) -> Result<Edl> {
    let (lo, hi) = clip_lengths("food");
    let pool = load_candidates(conn)?;
    if pool.is_empty() {
        return Err(Error::new(NO_SEGMENTS));
    }
    // candidates grouped per asset, sorted by start — window lookup bisects
    let mut by_asset: HashMap<String, Vec<Candidate>> = HashMap::new();
    for c in pool {
        by_asset.entry(c.asset_id.clone()).or_default().push(c);
    }
    for cands in by_asset.values_mut() {
        cands.sort_by(|a, b| a.start_s.total_cmp(&b.start_s));
    }
    let mut stmt = conn.prepare(
        "SELECT an.asset_id, an.window_start, an.window_end, an.response_json, a.original_name
         FROM analyses an JOIN assets a ON a.id = an.asset_id
         ORDER BY a.original_name, an.window_start",
    )?;
    let rows = stmt
        .query_map([], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?, r.get::<_, f64>(2)?, r.get::<_, String>(3)?, r.get::<_, String>(4)?))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let mut hits: Vec<(f64, String, Shot)> = Vec::new(); // (quality, dish, shot) for every food seen in a usable window
    for (asset_id, ws, we, response, original_name) in rows {
        let Ok(Value::Object(a)) = serde_json::from_str::<Value>(&response) else { continue };
        let description = a.get("description").and_then(Value::as_str).unwrap_or("");
        if description.to_lowercase().contains("menu") {
            continue; // shortcut: the VLM lists dishes printed on a menu board; skip those windows
        }
        let quality = num(a.get("highlight_score")) * (1.0 - num(a.get("uncertainty")));
        let seg = by_asset.get(&asset_id).and_then(|cands| {
            let i = cands.partition_point(|c| c.start_s <= ws).checked_sub(1)?;
            Some(&cands[i]).filter(|c| c.start_s <= ws && ws < c.end_s)
        });
        let Some(seg) = seg else { continue };
        let end = (ws + hi).min(we).min(seg.end_s);
        if end - ws < lo {
            continue;
        }
        let shot = Shot { name: original_name, start: ws, end, segment_id: seg.segment_id, asset_id };
        for food in a.get("foods").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str) {
            if !food.trim().is_empty() {
                hits.push((quality, food.trim().to_string(), shot.clone()));
            }
        }
    }
    if hits.is_empty() {
        return Err(Error::new(
            "no foods found — re-run analyze (with a short AUTOVID_COARSE_WINDOW_S) after the foods update",
        ));
    }
    let canon = canonical_dishes(&hits.iter().map(|h| dish_key(&h.1)).collect());
    let mut best: Vec<(String, (f64, String, Shot))> = Vec::new(); // dish -> its best hit, in first-seen order
    for (q, food, shot) in hits {
        let key = &canon[&dish_key(&food)];
        match best.iter_mut().find(|(k, _)| k == key) {
            Some((_, b)) if q > b.0 => *b = (q, food, shot),
            Some(_) => {}
            None => best.push((key.clone(), (q, food, shot))),
        }
    }
    // one shot per window, labelled with every dish it was picked for
    let mut shots: Vec<(Shot, f64, Vec<String>)> = Vec::new();
    for (_, (q, food, shot)) in best {
        match shots.iter_mut().find(|(s, _, _)| *s == shot) {
            Some(w) => {
                w.1 = w.1.max(q);
                w.2.push(food);
            }
            None => shots.push((shot, 0.0f64.max(q), vec![food])),
        }
    }
    shots.sort_by(|a, b| b.1.total_cmp(&a.1));
    let budget = target_duration_s * OVERSHOOT_TOLERANCE;
    let mut total: f64 = shots.iter().map(|(s, _, _)| s.end - s.start).sum();
    while total > budget && shots.len() > 1 {
        let weakest = shots.pop().expect("more than one shot");
        total -= weakest.0.end - weakest.0.start;
    }
    // meal order: file name is capture time
    shots.sort_by(|a, b| a.0.name.cmp(&b.0.name).then(a.0.start.total_cmp(&b.0.start)));
    let items = shots
        .into_iter()
        .map(|(s, _, dishes)| EdlItem {
            note: dishes.join(" + "),
            audio: "clip".into(),
            ..EdlItem::new(s.segment_id, s.asset_id, py_round(s.start, 3), py_round(s.end, 3))
        })
        .collect();
    let mut board = Edl {
        name: name.into(),
        objective: objective.into(),
        style: "food".into(),
        target_duration_s,
        items,
        ..Edl::default()
    };
    if persist {
        edl::save(conn, &mut board)?;
    }
    Ok(board)
}
