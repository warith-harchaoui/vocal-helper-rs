//! L'écoute en flux, de Rust, contre le jumeau Python (feature `sherpa`).
//!
//! Même export, mêmes trames de 100 ms, même horloge : le texte et le début de
//! chaque mot doivent être ceux que `vocal_helper.nemotron_stream.Listener`
//! rend, consignés dans `tests/fixtures/stream_python.json`.
//!
//! `VH_NEMOTRON_STREAM_MODEL` désigne le dossier de l'export, qui porte les
//! extraits `test_wavs/`. Sans elle, le test télécharge l'archive (475 Mo) une
//! fois, par `curl` et `tar`, dans `$VOCAL_HELPER_RS_CACHE`, sinon
//! `$XDG_CACHE_HOME/vocal-helper-rs` ou `~/.cache/vocal-helper-rs`. En CI
//! (`CI` défini), il ne télécharge rien et se saute : la CI reste légère, le
//! conflit de symboles entre `ort` et sherpa s'y voit sans modèle.

#![cfg(feature = "sherpa")]

use std::path::{Path, PathBuf};
use std::process::Command;

use vocal_helper_rs::stream_session::SherpaStream;

const MODEL_NAME: &str = "sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11";

fn cache_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("VOCAL_HELPER_RS_CACHE") {
        return Some(PathBuf::from(dir));
    }
    if let Some(dir) = std::env::var_os("XDG_CACHE_HOME") {
        return Some(PathBuf::from(dir).join("vocal-helper-rs"));
    }
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/vocal-helper-rs"))
}

fn run(cmd: &mut Command) {
    let status = cmd.status().expect("commande introuvable");
    assert!(status.success(), "{cmd:?} : {status}");
}

/// Le dossier de l'export, téléchargé et extrait une fois si besoin.
fn model_folder() -> Option<PathBuf> {
    if let Some(folder) = std::env::var_os("VH_NEMOTRON_STREAM_MODEL") {
        return Some(PathBuf::from(folder));
    }
    let root = cache_dir()?;
    let folder = root.join(MODEL_NAME);
    if folder.join("test_wavs/fr.wav").is_file() && folder.join("tokens.txt").is_file() {
        return Some(folder);
    }
    if std::env::var_os("CI").is_some() {
        return None;
    }
    std::fs::create_dir_all(&root).expect("dossier de cache");
    let archive = root.join(format!("{MODEL_NAME}.tar.bz2"));
    let url = format!(
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{MODEL_NAME}.tar.bz2"
    );
    eprintln!("téléchargement de {url} (475 Mo, une seule fois)");
    run(Command::new("curl")
        .args(["-fL", "--retry", "3", "--retry-delay", "5", "-o"])
        .arg(&archive)
        .arg(&url));
    run(Command::new("tar")
        .arg("-xjf")
        .arg(&archive)
        .arg("-C")
        .arg(&root));
    let _ = std::fs::remove_file(&archive);
    Some(folder)
}

#[test]
fn le_flux_rend_les_mots_du_jumeau_python() {
    let Some(folder) = model_folder() else {
        eprintln!("CI sans VH_NEMOTRON_STREAM_MODEL : test sauté, rien téléchargé");
        return;
    };
    let folder: &Path = &folder;
    let fixture = std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/stream_python.json"),
    )
    .expect("fixture");
    let expected: serde_json::Value = serde_json::from_str(&fixture).expect("json");
    for lang in ["fr", "de", "es"] {
        let mut reader =
            hound::WavReader::open(folder.join(format!("test_wavs/{lang}.wav"))).expect("wav");
        let spec = reader.spec();
        let scale = 32_768.0f32; // comme soundfile côté Python
        let audio: Vec<f32> = match spec.sample_format {
            hound::SampleFormat::Int => reader
                .samples::<i16>()
                .map(|s| f32::from(s.expect("échantillon")) / scale)
                .collect(),
            hound::SampleFormat::Float => reader
                .samples::<f32>()
                .map(|s| s.expect("échantillon"))
                .collect(),
        };
        let mut listener = SherpaStream::listener(folder, 4, "cpu").expect("modèle");
        let step = spec.sample_rate as usize / 10;
        for (i, frame) in audio.chunks(step).enumerate() {
            listener.feed(
                (i * step) as f64 / f64::from(spec.sample_rate),
                spec.sample_rate,
                frame,
            );
        }
        listener.finish();
        let words = listener.take(0.0, audio.len() as f64 / f64::from(spec.sample_rate));
        let text: Vec<&str> = words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(
            text.join(" "),
            expected[lang]["text"].as_str().unwrap(),
            "{lang}"
        );
        let starts = expected[lang]["starts"].as_array().unwrap();
        assert_eq!(words.len(), starts.len(), "{lang}");
        for (w, s) in words.iter().zip(starts) {
            assert!(
                (w.start_s - s.as_f64().unwrap()).abs() < 1e-3,
                "{lang} {} : {} contre {}",
                w.text,
                w.start_s,
                s
            );
        }
    }
}
