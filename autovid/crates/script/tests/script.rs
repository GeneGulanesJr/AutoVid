//! Script stage with a fake LLM (scripted JSON over a fake transport, never the real API).
//! Port of the Python app's `tests/test_script.py` (the transcription tests live in the media crate).

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};

use autovid_core::config::Settings;
use autovid_core::db;
use autovid_core::edl::Edl;
use autovid_core::ffmpeg::ffmpeg_path;
use autovid_llm::http::Request;
use autovid_llm::{FakeTransport, HttpResponse, VlmClient};
use autovid_script::script::{DEFAULT_NAME, JUDGE_SYSTEM, SPINE_SYSTEM, Shot, pick_best_shots};
use autovid_script::{fingerprint, write_script};
use rusqlite::{Connection, params};
use serde_json::{Value, json};

struct Fixture {
    dir: PathBuf,
    conn: Connection,
    settings: Settings,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn fixture() -> Fixture {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "autovid-script-test-{}-{}",
        std::process::id(),
        N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let conn = db::connect(&dir.join("t.db")).unwrap();
    for (n, name) in ["DJI_0001.MP4", "DJI_0002.MP4"].iter().enumerate() {
        let f = dir.join(name);
        std::fs::write(&f, b"x").unwrap();
        let f = f.to_string_lossy().into_owned();
        conn.execute(
            "INSERT INTO assets (id, sha256, path, original_path, original_name, duration_s, has_audio) VALUES (?,?,?,?,?,?,1)",
            params![format!("a_{n}"), format!("sha{n}"), f, f, name, 30.0],
        )
        .unwrap();
    }
    let settings = Settings {
        data_dir: dir.join("data"),
        whispercpp_dir: dir.join("no-whisper"),
        vlm_api_key: "test-key".into(),
        vlm_base_url: "https://vlm.test/api".into(),
        vlm_max_retries: 0,
        ..Settings::default()
    };
    Fixture { dir, conn, settings }
}

fn line(c: &Connection, asset: &str, start: f64, end: f64, text: &str) -> i64 {
    c.execute("INSERT INTO transcripts (asset_id, start_s, end_s, text) VALUES (?,?,?,?)", params![asset, start, end, text]).unwrap();
    c.last_insert_rowid()
}

fn window_scored(c: &Connection, asset: &str, start: f64, end: f64, desc: &str, foods: &[&str], score: f64) -> i64 {
    let j = json!({"description": desc, "foods": foods, "highlight_score": score, "uncertainty": 0.0});
    c.execute(
        "INSERT INTO analyses (asset_id, window_start, window_end, provider, model, response_json) VALUES (?,?,?,?,?,?)",
        params![asset, start, end, "claude", "m", j.to_string()],
    )
    .unwrap();
    c.last_insert_rowid()
}

fn window(c: &Connection, asset: &str, start: f64, end: f64, desc: &str, foods: &[&str]) -> i64 {
    window_scored(c, asset, start, end, desc, foods, 0.5)
}

/// The Python tests' `FakeLLM`: the story-plan call gets `spine`, every other call pops the next
/// scripted reply and records its prompt; `fail(system)` answers with an HTTP error instead.
struct FakeLlm {
    client: VlmClient,
    prompts: Arc<Mutex<Vec<Value>>>,
}

impl FakeLlm {
    fn prompts(&self) -> Vec<Value> {
        self.prompts.lock().unwrap().clone()
    }

    fn prompt(&self, n: usize) -> String {
        self.prompts()[n].as_str().unwrap().to_string()
    }
}

fn completion(answer: &Value) -> HttpResponse {
    HttpResponse::json(200, &json!({"choices": [{"message": {"content": answer.to_string()}}]}))
}

fn fake_llm_with(settings: &Settings, replies: Vec<Value>, spine: Value, fail: fn(&str) -> bool) -> FakeLlm {
    let queue = Mutex::new(VecDeque::from(replies));
    let prompts = Arc::new(Mutex::new(Vec::new()));
    let seen = prompts.clone();
    let http = FakeTransport::new(move |req: &Request| {
        let body = req.json();
        let system = body["messages"][0]["content"].as_str().unwrap_or_default().to_string();
        if fail(&system) {
            return Ok(HttpResponse::new(400, "down"));
        }
        if system == SPINE_SYSTEM {
            return Ok(completion(&spine));
        }
        seen.lock().unwrap().push(body["messages"][1]["content"].clone());
        Ok(completion(&queue.lock().unwrap().pop_front().expect("an unscripted model call")))
    });
    FakeLlm { client: VlmClient::with_transport(settings.clone(), Box::new(http)), prompts }
}

fn fake_llm(f: &Fixture, replies: Vec<Value>) -> FakeLlm {
    fake_llm_with(&f.settings, replies, json!({}), |_| false)
}

fn run(f: &Fixture, llm: &FakeLlm) -> (Edl, String) {
    write_script(&f.conn, &llm.client, "o", DEFAULT_NAME, &|p, t| fingerprint(&f.settings, p, t), None).unwrap()
}

fn cut(title: &str, order: &[String]) -> Value {
    json!({"title": title, "beats": [{"label": "b", "order": order}]})
}

fn food_notes(board: &Edl) -> Vec<String> {
    board.items.iter().filter(|i| i.note.contains("[food]")).map(|i| i.note.split("[food] ").nth(1).unwrap().to_string()).collect()
}

fn is_food(board: &Edl) -> Vec<bool> {
    board.items.iter().map(|i| i.note.contains("[food]")).collect()
}

#[test]
fn script_orders_lines_and_shots_and_merges_adjacent_speech() {
    let f = fixture();
    let a = line(&f.conn, "a_0", 1.0, 3.0, "Tara na!");
    let b = line(&f.conn, "a_0", 3.5, 6.0, "Dito tayo kakain."); // 0.5s gap → merges with a
    let c = line(&f.conn, "a_1", 10.0, 12.0, "Ang sarap!");
    let food = window(&f.conn, "a_1", 14.0, 22.0, "A plate of pancakes", &["pancakes"]);
    let reply = json!({"title": "Pancake day", "beats": [
        {"label": "intro", "order": [format!("L{a}"), format!("L{b}")]},
        {"label": "payoff", "order": [format!("S{food}"), format!("L{c}"), "L9999", format!("L{a}"), "junk"]}]});
    let llm = fake_llm(&f, vec![reply.clone(), reply]); // 8s of speech vs 4s of food → one food-focus re-ask, same answer kept
    let (board, title) = write_script(&f.conn, &llm.client, "pancakes", DEFAULT_NAME, &|p, t| fingerprint(&f.settings, p, t), None).unwrap();
    assert_eq!(title, "Pancake day");
    let spans: Vec<(&str, f64, f64)> = board.items.iter().map(|i| (i.asset_id.as_str(), i.source_start, i.source_end)).collect();
    assert_eq!(spans, [("a_0", 0.8, 6.3), ("a_1", 16.0, 20.0), ("a_1", 9.8, 12.3)]); // shot = middle 4s of the window
    assert_eq!(board.items[0].note, "intro: Tara na! Dito tayo kakain.");
    assert_eq!(board.items[1].note, "payoff: [food] pancakes");
    assert!(board.items.iter().all(|i| i.audio == "clip"));
    assert_eq!(board.target_duration_s, (board.duration_s() * 10.0).round() / 10.0); // no target, records the result
    // items point at whole-asset script-source segments, one per asset, reused on re-run
    let seg_ids: std::collections::BTreeSet<i64> = board.items.iter().map(|i| i.clip_id).collect();
    let again = fake_llm(&f, vec![json!({"title": "", "beats": [{"label": "x", "order": [format!("L{a}")]}]})]);
    write_script(&f.conn, &again.client, "pancakes", DEFAULT_NAME, &|_, _| None, None).unwrap();
    let all: std::collections::BTreeSet<i64> =
        f.conn.prepare("SELECT id FROM segments").unwrap().query_map([], |r| r.get(0)).unwrap().map(Result::unwrap).collect();
    assert_eq!(all, seg_ids);
    // the EDL is saved
    assert_eq!(autovid_core::edl::load(&f.conn, &board.id).unwrap().items, board.items);
}

#[test]
fn every_food_moment_gets_a_shot_even_when_the_model_skips_it() {
    let f = fixture();
    let a = line(&f.conn, "a_0", 1.0, 3.0, "Tara na!");
    let z = line(&f.conn, "a_1", 28.0, 29.0, "Sarap!");
    let chicken = window(&f.conn, "a_0", 5.0, 13.0, "fried chicken on a plate", &["fried chicken"]);
    let waffle = window(&f.conn, "a_1", 10.0, 18.0, "a waffle with butter", &["waffle"]);
    window(&f.conn, "a_1", 18.0, 26.0, "A menu board with pasta", &["pasta"]); // never a dish to show
    let judge = json!({"dishes": [{"dish": "chicken", "best": chicken}, {"dish": "waffle", "best": waffle}]});
    let llm = fake_llm(&f, vec![judge, cut("t", &[format!("L{a}"), format!("S{chicken}"), format!("L{z}")])]);
    let (board, _) = run(&f, &llm); // the model forgot the waffle
    let notes: Vec<&str> = board.items.iter().map(|i| i.note.as_str()).collect();
    assert!(!notes.iter().any(|n| n.contains("pasta")));
    // inserted in capture order: after take 1's chicken, before the take-2 line at 28s
    let shape: Vec<(bool, bool, bool)> =
        notes.iter().map(|n| (n.contains("[food] fried chicken"), n.contains("[food] waffle"), n.ends_with("Sarap!"))).collect();
    assert_eq!(shape, [(false, false, false), (true, false, false), (false, true, false), (false, false, true)]);
}

#[test]
fn script_requires_transcripts() {
    let f = fixture();
    let llm = fake_llm(&f, vec![]);
    let err = write_script(&f.conn, &llm.client, "o", DEFAULT_NAME, &|_, _| None, None).unwrap_err();
    assert!(err.0.contains("transcribe"), "{err}");
}

#[test]
fn food_shot_never_replays_footage_the_speech_already_used() {
    let f = fixture();
    // speech at 1.4-3.8s of take 1; the food window is 0-8s of the same take
    let a = line(&f.conn, "a_0", 1.6, 3.6, "Ang sarap!"); // padded to 1.4-3.9
    let food = window(&f.conn, "a_0", 0.0, 8.0, "crispy fried chicken", &["fried chicken"]);
    let llm = fake_llm(&f, vec![cut("t", &[format!("S{food}"), format!("L{a}")])]);
    let (board, _) = run(&f, &llm);
    let speech = board.items.iter().find(|i| !i.note.contains("[food]")).unwrap();
    let shot = board.items.iter().find(|i| i.note.contains("[food]")).unwrap();
    assert!(shot.source_end <= speech.source_start || shot.source_start >= speech.source_end);
    assert!(shot.span() >= 2.0); // the free 3.9-8.0s stretch, not dropped
}

#[test]
fn food_shot_is_dropped_when_speech_leaves_no_room() {
    let f = fixture();
    let a = line(&f.conn, "a_0", 0.5, 7.8, "Grabe ang sarap talaga nito"); // covers the whole 8s window
    let food = window(&f.conn, "a_0", 0.0, 8.0, "pancakes", &["pancakes"]);
    let llm = fake_llm(&f, vec![cut("t", &[format!("L{a}"), format!("S{food}")])]);
    let (board, _) = run(&f, &llm);
    assert_eq!(is_food(&board), [false]);
}

#[test]
fn lookalike_shots_of_one_scene_are_dropped_and_not_re_added() {
    let f = fixture();
    let w1 = window(&f.conn, "a_1", 0.0, 8.0, "friends eating", &["fried rice"]);
    let w2 = window(&f.conn, "a_1", 8.0, 16.0, "friends eating", &["fried rice", "fried fish"]);
    let w3 = window(&f.conn, "a_1", 16.0, 24.0, "friends eating", &["noodle dish"]);
    let a = line(&f.conn, "a_0", 1.0, 3.0, "Kain na");
    // w1, w2 identical; w3 differs in all 64 bits
    let fp = |_: &str, ts: f64| Some(if ts < 16.0 { 0 } else { u64::MAX });
    let judge = json!({"dishes": [{"dish": "rice", "best": w1}, {"dish": "fish", "best": w2}, {"dish": "noodles", "best": w3}]});
    let llm = fake_llm(&f, vec![judge, cut("t", &[format!("L{a}"), format!("S{w1}"), format!("S{w2}"), format!("S{w3}")])]);
    let (board, _) = write_script(&f.conn, &llm.client, "o", DEFAULT_NAME, &fp, None).unwrap();
    assert_eq!(food_notes(&board), ["fried rice", "noodle dish"]); // w2 dropped, w3 kept
    assert!(!board.items.iter().any(|i| i.note.contains("fried fish"))); // step 3 does not bring the look-alike back
}

#[test]
fn speech_heavy_story_is_reasked_once_with_a_budget_and_the_lighter_one_wins() {
    let f = fixture();
    let a = line(&f.conn, "a_0", 1.0, 9.0, "Mahabang kwento tungkol sa ordering"); // 8.5s with padding
    let b = line(&f.conn, "a_1", 1.0, 3.0, "Ang sarap!");
    let food = window(&f.conn, "a_1", 10.0, 18.0, "plate of pancakes", &["pancakes"]);
    let heavy = cut("heavy", &[format!("L{a}"), format!("S{food}"), format!("L{b}")]);
    let light = cut("light", &[format!("S{food}"), format!("L{b}")]);
    let llm = fake_llm(&f, vec![heavy, light]);
    let (board, title) = run(&f, &llm);
    assert_eq!(title, "light");
    assert_eq!(llm.prompts().len(), 2);
    assert!(llm.prompt(1).contains("at most 6s")); // 1.5 x the 4s of food
    assert_eq!(is_food(&board), [true, false]);
}

#[test]
fn speech_clips_of_one_take_never_replay_each_others_padding() {
    let f = fixture();
    let a = line(&f.conn, "a_0", 1.0, 4.0, "Una");
    let b = line(&f.conn, "a_0", 4.6, 7.0, "Ikalawa"); // 0.6s gap: not merged, but the pads (0.3 + 0.2) touch at 4.3-4.4
    let c = line(&f.conn, "a_0", 4.5, 6.0, "Overlapping"); // whisper segments can overlap
    let llm = fake_llm(&f, vec![cut("t", &[format!("L{a}"), format!("L{c}"), format!("L{b}")])]);
    let (board, _) = run(&f, &llm);
    let mut spans: Vec<(f64, f64)> = board.items.iter().map(|i| (i.source_start, i.source_end)).collect();
    spans.sort_by(|x, y| x.partial_cmp(y).unwrap());
    assert!(spans.windows(2).all(|w| w[0].1 <= w[1].0 + 1e-9), "{spans:?}");
}

#[test]
fn each_dish_is_shown_once_from_the_shot_the_judge_calls_best() {
    let f = fixture();
    let close = window(&f.conn, "a_0", 5.0, 13.0, "close-up of pancakes with syrup", &["pancakes"]);
    let wide = window(&f.conn, "a_0", 13.0, 21.0, "pancakes on a far table", &["pancakes"]); // same dish, worse shot
    let waffle = window(&f.conn, "a_1", 10.0, 18.0, "a waffle with butter", &["waffle"]);
    let a = line(&f.conn, "a_0", 1.0, 3.0, "Tara na!");
    let judge = json!({"dishes": [{"dish": "pancakes", "best": close}, {"dish": "waffle", "best": waffle}]});
    let llm = fake_llm(&f, vec![judge, cut("t", &[format!("L{a}")])]);
    let (board, _) = run(&f, &llm);
    let judge_parts = llm.prompts()[0].as_array().unwrap().clone(); // the judge saw every candidate (as content parts)
    let seen = judge_parts
        .iter()
        .flat_map(|p| [close, wide, waffle].map(|x| p["text"].as_str().unwrap_or_default().contains(&format!("S{x} ("))))
        .filter(|b| *b)
        .count();
    assert_eq!(seen, 3);
    assert!(!llm.prompt(1).contains(&format!("S{wide} "))); // the story never sees the worse angle
    let mut shots = food_notes(&board);
    shots.sort();
    assert_eq!(shots, ["pancakes", "waffle"]);
    assert!(!board.items.iter().any(|i| i.source_start >= 13.0 && i.asset_id == "a_0" && i.note.contains("[food]")));
}

#[test]
fn failed_dish_judge_falls_back_to_every_food_shot() {
    let f = fixture();
    window(&f.conn, "a_0", 5.0, 13.0, "pancakes", &["pancakes"]);
    window(&f.conn, "a_1", 10.0, 18.0, "waffle", &["waffle"]);
    let a = line(&f.conn, "a_0", 1.0, 3.0, "Tara na!");
    let llm = fake_llm_with(&f.settings, vec![cut("t", &[format!("L{a}")])], json!({}), |s| s.contains("judge"));
    let (board, _) = run(&f, &llm);
    assert_eq!(is_food(&board).iter().filter(|b| **b).count(), 2);
}

#[test]
fn food_shot_is_dropped_when_only_a_sliver_of_its_window_is_free() {
    let f = fixture();
    let a = line(&f.conn, "a_0", 0.0, 3.8, "Pancake dool"); // speech takes 0-4.1 and 6.0-8.0 of the 8s window
    let b = line(&f.conn, "a_0", 5.9, 7.9, "Spicy chicken");
    let food = window(&f.conn, "a_0", 0.0, 8.0, "a plate of pancakes", &["pancakes"]); // only ~1.9s free between
    let llm = fake_llm(&f, vec![cut("t", &[format!("L{a}"), format!("S{food}"), format!("L{b}")])]);
    let (board, _) = run(&f, &llm);
    assert!(!is_food(&board).contains(&true));
}

#[test]
fn a_timelapse_contributes_at_most_its_best_shot_and_is_labelled_for_the_judge() {
    let f = fixture();
    // Python monkeypatches classify; here the recording times make a_1 a timelapse (next clip 1 h later)
    for (id, at) in [("a_1", "01:00:00"), ("a_0", "02:00:00")] {
        let tags = json!({"format": {"tags": {"creation_time": format!("2026-10-06T{at}Z")}}});
        f.conn.execute("UPDATE assets SET ffprobe_json = ? WHERE id = ?", params![tags.to_string(), id]).unwrap();
    }
    let plain = window(&f.conn, "a_0", 5.0, 13.0, "close-up pancakes", &["pancakes"]);
    let t1 = window_scored(&f.conn, "a_1", 0.0, 8.0, "table", &["fried rice"], 0.4);
    let t2 = window_scored(&f.conn, "a_1", 8.0, 16.0, "table", &["noodles"], 0.9); // the timelapse's best
    let t3 = window_scored(&f.conn, "a_1", 16.0, 24.0, "table", &["fish"], 0.5);
    let a = line(&f.conn, "a_0", 1.0, 3.0, "Tara na!");
    let dishes: Vec<Value> =
        [("pancakes", plain), ("rice", t1), ("noodles", t2), ("fish", t3)].iter().map(|(d, i)| json!({"dish": d, "best": i})).collect();
    let judge = json!({"dishes": dishes});
    let llm = fake_llm(&f, vec![judge, cut("t", &[format!("L{a}")])]);
    let (board, _) = run(&f, &llm);
    let parts = llm.prompts()[0].as_array().unwrap().clone();
    assert!(parts.iter().any(|p| p["text"].as_str().unwrap_or_default().contains("TIMELAPSE"))); // the judge was told
    let mut food = food_notes(&board);
    food.sort();
    assert_eq!(food, ["noodles", "pancakes"]);
}

struct Story {
    why: i64,
    sayang: i64,
    close: i64,
    food: i64,
    spine: Value,
}

fn story_fixture(c: &Connection) -> Story {
    let why = line(c, "a_0", 1.0, 2.0, "Birthday ko kasi");
    let sayang = line(c, "a_0", 10.0, 11.0, "Sayang, light breakfast lang");
    let close = line(c, "a_1", 1.0, 2.0, "Ang sarap talaga");
    let food = window(c, "a_1", 10.0, 18.0, "birthday pancakes", &["pancakes"]);
    let spine = json!({"premise": "a birthday breakfast", "hook": [format!("S{food}")], "ending": [format!("L{close}")],
                       "threads": [{"name": "birthday", "refs": [format!("S{food}"), format!("L{why}"), format!("L{sayang}")]}]});
    Story { why, sayang, close, food, spine }
}

fn refs(ids: &[(char, i64)]) -> Vec<String> {
    ids.iter().map(|(k, i)| format!("{k}{i}")).collect()
}

#[test]
fn a_thread_told_by_halves_is_reasked_and_the_whole_thread_wins() {
    let f = fixture();
    let s = story_fixture(&f.conn);
    let halves = cut("halves", &refs(&[('S', s.food), ('L', s.sayang), ('L', s.close)])); // the reason for the hook is missing
    let whole = cut("whole", &refs(&[('S', s.food), ('L', s.why), ('L', s.sayang), ('L', s.close)]));
    let llm = fake_llm_with(&f.settings, vec![halves, whole], s.spine.clone(), |_| false);
    let (board, title) = run(&f, &llm);
    assert_eq!(title, "whole");
    assert!(llm.prompt(1).contains("told by halves") && llm.prompt(1).contains(&format!("add L{}", s.why)));
    assert!(board.items.iter().map(|i| i.note.as_str()).collect::<Vec<_>>().join(" ").contains("Birthday ko kasi"));
    assert_eq!(board.story.as_ref().unwrap()["premise"], "a birthday breakfast"); // the plan is saved with the cut
}

#[test]
fn a_cut_that_ends_on_setup_is_reasked() {
    let f = fixture();
    let s = story_fixture(&f.conn);
    let wrong = cut("wrong", &refs(&[('S', s.food), ('L', s.close), ('L', s.why), ('L', s.sayang)])); // ends on the sayang line
    let right = cut("right", &refs(&[('S', s.food), ('L', s.why), ('L', s.sayang), ('L', s.close)]));
    let llm = fake_llm_with(&f.settings, vec![wrong, right], s.spine.clone(), |_| false);
    let (_, title) = run(&f, &llm);
    assert_eq!(title, "right");
    assert!(llm.prompt(1).contains(&format!("end on one of L{}", s.close)));
}

#[test]
fn a_story_retry_that_does_not_improve_is_ignored() {
    let f = fixture();
    let s = story_fixture(&f.conn);
    let first = cut("first", &refs(&[('S', s.food), ('L', s.sayang), ('L', s.close)]));
    let second = cut("second", &refs(&[('S', s.food), ('L', s.sayang), ('L', s.close)])); // same problem again
    let llm = fake_llm_with(&f.settings, vec![first, second], s.spine.clone(), |_| false);
    let (_, title) = run(&f, &llm);
    assert_eq!(title, "first");
    assert_eq!(llm.prompts().len(), 2);
}

#[test]
fn a_cut_that_keeps_the_plan_costs_no_extra_story_call() {
    let f = fixture();
    let s = story_fixture(&f.conn);
    let ok = cut("ok", &refs(&[('S', s.food), ('L', s.why), ('L', s.sayang), ('L', s.close)]));
    let llm = fake_llm_with(&f.settings, vec![ok], s.spine.clone(), |_| false);
    run(&f, &llm);
    assert_eq!(llm.prompts().len(), 1);
    assert!(llm.prompt(0).contains("Story plan"));
}

#[test]
fn a_failed_plan_call_means_no_story_rules_not_a_failed_run() {
    let f = fixture();
    let a = line(&f.conn, "a_0", 1.0, 3.0, "Tara na!");
    let llm = fake_llm_with(&f.settings, vec![cut("t", &[format!("L{a}")])], json!({}), |s| s == SPINE_SYSTEM);
    let (board, title) = run(&f, &llm);
    assert_eq!(title, "t");
    assert_ne!(board.items.len(), 0);
    assert_eq!(board.story, Some(json!({"premise": "", "acts": [], "hook": [], "threads": [], "ending": []})));
}

fn make_video(path: &Path, size: &str, duration: u32) {
    let out = Command::new(ffmpeg_path(&Settings::default()).unwrap())
        .args(["-y", "-v", "error", "-f", "lavfi", "-i", &format!("testsrc=size={size}:rate=10:duration={duration}")])
        .args(["-c:v", "libx264", "-pix_fmt", "yuv420p"])
        .arg(path)
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
}

#[test]
fn fingerprint_and_judge_frames_work_on_a_real_video() {
    // frame_at returns (ts, path); both Python callers once treated it as a path and failed silently
    let f = fixture();
    let mp4 = f.dir.join("real.mp4");
    make_video(&mp4, "160x120", 3);
    let mp4 = mp4.to_string_lossy().into_owned();
    assert!(fingerprint(&f.settings, &mp4, 1.0).is_some());
    assert_eq!(fingerprint(&f.settings, &f.dir.join("DJI_0001.MP4").to_string_lossy(), 1.0), None);

    let shot = |id: i64| Shot {
        id,
        asset_id: "a".into(),
        name: "real.mp4".into(),
        path: mp4.clone(),
        start: 0.0,
        end: 3.0,
        foods: vec!["x".into()],
        quality: 0.5,
        timelapse: false,
    };
    let llm = fake_llm(&f, vec![json!({"dishes": [{"dish": "x", "best": "S1"}]})]);
    assert_eq!(pick_best_shots(&llm.client, &[shot(1), shot(2)]), [1].into());
    let parts = llm.prompts()[0].as_array().unwrap().clone();
    assert!(parts.iter().any(|p| p["type"] == "image_url")); // the judge really got the frames
}

#[test]
fn a_cut_that_skips_a_stage_of_the_outing_is_reasked() {
    let f = fixture();
    let mut s = story_fixture(&f.conn);
    s.spine["acts"] = json!([{"name": "arriving", "refs": [format!("L{}", s.why)]}, {"name": "tasting", "refs": [format!("L{}", s.close)]},
                             {"name": "the food", "refs": [format!("S{}", s.food)]}]);
    s.spine["threads"] = json!([]);
    let skips = cut("skips", &refs(&[('L', s.sayang), ('L', s.close)])); // arriving is missing; the food shot is added back later
    let full = cut("full", &refs(&[('S', s.food), ('L', s.why), ('L', s.sayang), ('L', s.close)]));
    let llm = fake_llm_with(&f.settings, vec![skips, full], s.spine.clone(), |_| false);
    let (_, title) = run(&f, &llm);
    assert_eq!(title, "full");
    assert!(llm.prompt(1).contains(&format!("stage \"arriving\" is missing: add one of L{}", s.why)));
    assert!(!llm.prompt(1).contains("stage \"the food\""));
    assert!(llm.prompt(0).contains("tell the whole outing"));
}

#[test]
fn malformed_judge_reply_keeps_every_shot_and_judge_prompt_is_verbatim() {
    let f = fixture();
    window(&f.conn, "a_0", 5.0, 13.0, "pancakes", &["pancakes"]);
    window(&f.conn, "a_1", 10.0, 18.0, "waffle", &["waffle"]);
    let a = line(&f.conn, "a_0", 1.0, 3.0, "Tara na!");
    // a float id fails Python's int(str(...)) for the whole reply
    let llm = fake_llm(&f, vec![json!({"dishes": [{"dish": "p", "best": 1.0}]}), cut("t", &[format!("L{a}")])]);
    let (board, _) = run(&f, &llm);
    assert_eq!(is_food(&board).iter().filter(|b| **b).count(), 2);
    assert!(JUDGE_SYSTEM.ends_with("{\"dishes\": [{\"dish\": str, \"best\": <S number>}, ...]}"));
}

#[test]
fn music_ducks_speech_and_plays_alone_over_food() {
    let f = fixture();
    let a = line(&f.conn, "a_0", 1.0, 3.0, "Tara na!");
    let food = window(&f.conn, "a_1", 10.0, 18.0, "pancakes", &["pancakes"]);
    let song = f.dir.join("song.wav");
    let out = Command::new(ffmpeg_path(&Settings::default()).unwrap())
        .args(["-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:beep_factor=4:duration=20", "-c:a", "pcm_s16le"])
        .arg(&song)
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    // no whisper in the test settings: the song has no lyrics, so no lyric call is made
    let llm = fake_llm(&f, vec![cut("t", &[format!("S{food}"), format!("L{a}")])]);
    let (board, _) = write_script(&f.conn, &llm.client, "o", DEFAULT_NAME, &|_, _| None, Some(&song)).unwrap();
    let audio: Vec<(&str, bool)> = board.items.iter().map(|i| (i.audio.as_str(), i.note.contains("[food]"))).collect();
    assert_eq!(audio, [("music", true), ("duck", false)]);
    assert_eq!(board.music_path.as_deref(), Some(song.to_string_lossy().as_ref()));
    assert!(board.music_offset_s >= 0.0);
    assert_eq!(llm.prompts().len(), 1);
}
