//! Compare `analyze_music` with the Python reference: `compare_ref <ref.json>`, where ref.json maps
//! audio path → {`tempo_bpm`, beats, downbeats, sections: [[start, end, mean, trend]]} as dumped
//! from `autovid.music.analyze_music`.

use std::path::Path;

use autovid_core::config::Settings;
use autovid_music::analyze_music;
use serde_json::Value;

fn floats(v: &Value) -> Vec<f64> {
    v.as_array().into_iter().flatten().filter_map(Value::as_f64).collect()
}

fn within(ours: &[f64], theirs: &[f64], tol: f64) -> usize {
    theirs.iter().filter(|t| ours.iter().any(|o| (o - *t).abs() <= tol)).count()
}

fn main() {
    let arg = std::env::args().nth(1).expect("usage: compare_ref <ref.json>");
    let refs: Value = serde_json::from_str(&std::fs::read_to_string(arg).unwrap()).unwrap();
    for (path, r) in refs.as_object().unwrap() {
        let t0 = std::time::Instant::now();
        let a = analyze_music(&Settings::default(), Path::new(path)).unwrap();
        let (pb, pd) = (floats(&r["beats"]), floats(&r["downbeats"]));
        let ps: Vec<f64> = r["sections"].as_array().unwrap().iter().map(|s| s[0].as_f64().unwrap()).collect();
        let pct = |n: usize, d: usize| 100.0 * n as f64 / d.max(1) as f64;
        println!("{}", Path::new(path).file_name().unwrap().to_string_lossy());
        println!("  analysis took {:.2} s", t0.elapsed().as_secs_f64());
        println!("  tempo   py {} rs {}", r["tempo_bpm"], a.tempo_bpm);
        println!("  beats   py {} rs {}  py beats with an rs beat within 50 ms: {:.1}%  exact frame: {:.1}%",
            pb.len(), a.beats.len(), pct(within(&a.beats, &pb, 0.05), pb.len()), pct(within(&a.beats, &pb, 0.0005), pb.len()));
        println!("  downbeats py {} rs {}  within 50 ms: {:.1}%", pd.len(), a.downbeats.len(), pct(within(&a.downbeats, &pd, 0.05), pd.len()));
        println!("  sections py {:?}", ps.iter().map(|s| (s * 10.0).round() / 10.0).collect::<Vec<_>>());
        println!("  sections rs {:?}", a.sections.iter().map(|s| (s.start * 10.0).round() / 10.0).collect::<Vec<_>>());
        println!("  energy py {:?}", r["sections"].as_array().unwrap().iter().map(|s| (s[2].clone(), s[3].clone())).collect::<Vec<_>>());
        println!("  energy rs {:?}", a.sections.iter().map(|s| (s.energy_mean, s.energy_trend)).collect::<Vec<_>>());
    }
}
