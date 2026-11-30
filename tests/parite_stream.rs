//! L'écoute en flux, de Rust, contre le jumeau Python (feature `sherpa`).
//!
//! Même export, mêmes trames de 100 ms, même horloge : le texte et le début de
//! chaque mot doivent être ceux que `vocal_helper.nemotron_stream.Listener`
//! rend, consignés dans `tests/fixtures/stream_python.json`. Ne tourne que si
//! `VH_NEMOTRON_STREAM_MODEL` désigne le dossier de l'export, qui porte les
//! extraits `test_wavs/`.

#![cfg(feature = "sherpa")]

use std::path::PathBuf;

use vocal_helper_rs::stream_session::SherpaStream;

#[test]
fn le_flux_rend_les_mots_du_jumeau_python() {
    let Some(folder) = std::env::var_os("VH_NEMOTRON_STREAM_MODEL").map(PathBuf::from) else {
        eprintln!("VH_NEMOTRON_STREAM_MODEL non défini : test sauté");
        return;
    };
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
        let mut listener = SherpaStream::listener(&folder, 4, "cpu").expect("modèle");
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
