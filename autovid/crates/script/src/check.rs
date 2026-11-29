//! EDL lint: measure what made earlier cuts "bad", so it shows up after every edit.
//!
//! Levels: `fail` (the cut has a real defect: footage that plays twice, look-alike shots, a
//! missing source), `warn` (worth a look), `info` / `ok` (facts).

use std::collections::{BTreeSet, HashMap};

use autovid_core::Result;
use autovid_core::edl::{Edl, EdlItem};
use autovid_media::kinds::classify;
use rusqlite::Connection;

use crate::script::SAME_SCENE_BITS;

/// More than this much footage played twice is a defect.
pub const REPLAY_FAIL_S: f64 = 0.5;
pub const REPLAY_WARN_S: f64 = 0.1;
pub const TINY_ITEM_S: f64 = 0.5;
/// Of the runtime, when the cut has food shots at all.
pub const FOOD_SHARE_MIN: f64 = 0.25;
/// Of a timelapse clip's own length.
pub const TIMELAPSE_MAX_SHARE: f64 = 0.5;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Finding {
    /// ok | info | warn | fail
    pub level: &'static str,
    pub name: &'static str,
    pub detail: String,
}

fn finding(level: &'static str, name: &'static str, detail: String) -> Finding {
    Finding { level, name, detail }
}

fn is_food(item: &EdlItem) -> bool {
    item.note.contains("[food]")
}

/// Python's list repr, e.g. `[2, 3]`.
fn py_list(v: impl IntoIterator<Item = usize>) -> String {
    format!("[{}]", v.into_iter().map(|n| n.to_string()).collect::<Vec<_>>().join(", "))
}

struct Asset {
    id: String,
    path: String,
    duration_s: f64,
    /// (width, height, fps x 100, `has_audio`)
    format: (Option<i64>, Option<i64>, i64, bool),
}

/// The lint findings for `board`, in report order.
pub fn check_edl(conn: &Connection, board: &Edl, fingerprint: &dyn Fn(&str, f64) -> Option<u64>) -> Result<Vec<Finding>> {
    let items = &board.items;
    let total: f64 = items.iter().map(EdlItem::span).sum();
    if items.is_empty() {
        return Ok(vec![finding("fail", "items", "the EDL is empty".into())]);
    }
    let mut out = vec![finding("ok", "length", format!("{} items, {total:.1}s", items.len()))];

    let mut stmt = conn.prepare("SELECT id, path, duration_s, width, height, fps, has_audio FROM assets")?;
    let rows: Vec<Asset> = stmt
        .query_map([], |r| {
            // fps compared at 2 decimals, like Python's round(fps or 0, 2)
            let fps: Option<f64> = r.get(5)?;
            Ok(Asset {
                id: r.get(0)?,
                path: r.get(1)?,
                duration_s: r.get(2)?,
                format: (r.get(3)?, r.get(4)?, (fps.unwrap_or(0.0) * 100.0).round() as i64, r.get::<_, Option<i64>>(6)?.unwrap_or(0) != 0),
            })
        })?
        .collect::<rusqlite::Result<_>>()?;
    let assets: HashMap<&str, &Asset> = rows.iter().map(|a| (a.id.as_str(), a)).collect();
    let missing: BTreeSet<&str> = items.iter().map(|i| i.asset_id.as_str()).filter(|a| !assets.contains_key(a)).collect();
    if !missing.is_empty() {
        out.push(finding("fail", "sources", format!("unknown assets: {}", missing.into_iter().collect::<Vec<_>>().join(", "))));
        return Ok(out);
    }

    // footage that plays twice (the same stretch of one source used by two items)
    let mut replay = 0.0;
    for (a, x) in items.iter().enumerate() {
        for y in &items[a + 1..] {
            if x.asset_id == y.asset_id {
                replay += (x.source_end.min(y.source_end) - x.source_start.max(y.source_start)).max(0.0);
            }
        }
    }
    let level = if replay > REPLAY_FAIL_S {
        "fail"
    } else if replay > REPLAY_WARN_S {
        "warn"
    } else {
        "ok"
    };
    out.push(finding(level, "replay", format!("{replay:.2}s of footage plays twice")));

    let tiny: Vec<usize> = (1..=items.len()).filter(|&n| items[n - 1].span() < TINY_ITEM_S).collect();
    if !tiny.is_empty() {
        out.push(finding("warn", "tiny clips", format!("items {} are under {TINY_ITEM_S}s", py_list(tiny))));
    }

    // food: share of the runtime, and shots that look the same as another shot of the same take
    let food: Vec<(usize, &EdlItem)> = items.iter().enumerate().filter(|(_, i)| is_food(i)).map(|(n, i)| (n + 1, i)).collect();
    if !food.is_empty() {
        let food_s: f64 = food.iter().map(|(_, i)| i.span()).sum();
        let share = food_s / total;
        out.push(finding(
            if share >= FOOD_SHARE_MIN { "ok" } else { "warn" },
            "food share",
            format!("{} food shots = {food_s:.1}s ({:.0}% of the runtime)", food.len(), 100.0 * share),
        ));
        let prints: Vec<(usize, &str, Option<u64>)> = food
            .iter()
            .map(|(n, i)| (*n, i.asset_id.as_str(), fingerprint(&assets[i.asset_id.as_str()].path, f64::midpoint(i.source_start, i.source_end))))
            .collect();
        let mut alike: Vec<(usize, usize)> = Vec::new();
        for (k, (a, ta, fa)) in prints.iter().enumerate() {
            for (b, tb, fb) in &prints[k + 1..] {
                if let (Some(fa), Some(fb)) = (fa, fb)
                    && ta == tb
                    && (fa ^ fb).count_ones() <= SAME_SCENE_BITS
                {
                    alike.push((*a, *b));
                }
            }
        }
        let detail = if alike.is_empty() {
            "no look-alike food shots".to_string()
        } else {
            let ns: BTreeSet<usize> = alike.iter().flat_map(|&(a, b)| [a, b]).collect();
            format!("{} pairs of food shots look the same, items {}", alike.len(), py_list(ns))
        };
        out.push(finding(if alike.is_empty() { "ok" } else { "fail" }, "look-alikes", detail));
    }

    // footage kinds in use (assets in catalog order, as Python's classify dict)
    let kinds = classify(conn)?;
    for a in &rows {
        let used: f64 = items.iter().filter(|i| i.asset_id == a.id).map(EdlItem::span).sum();
        if kinds.get(&a.id).is_some_and(|t| t.contains("timelapse")) && used > TIMELAPSE_MAX_SHARE * a.duration_s {
            let short: String = a.id.chars().take(10).collect();
            out.push(finding(
                "warn",
                "timelapse",
                format!("{short} is a timelapse and {used:.0}s of its {:.0}s is used", a.duration_s),
            ));
        }
    }
    let formats: BTreeSet<_> = items.iter().map(|i| assets[i.asset_id.as_str()].format).collect();
    if formats.len() > 1 {
        out.push(finding(
            "info",
            "formats",
            format!("{} different formats in use; rendering conforms them (re-encode, a bit slower)", formats.len()),
        ));
    }
    Ok(out)
}
