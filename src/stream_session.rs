//! Le moteur de [`crate::stream_asr`] : Nemotron 3.5 ASR en flux par la caisse `sherpa-onnx`.
//!
//! Feature `sherpa`. Le dossier est l'export int8 que sherpa-onnx publie
//! (`sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11` dans sa
//! version `asr-models`) : `encoder.int8.onnx`, `decoder.int8.onnx`,
//! `joiner.int8.onnx`, `tokens.txt`. Mêmes réglages que le jumeau Python :
//! langue `auto`, pas de fin d'énoncé. Chaque remise à zéro perd l'état du
//! décodeur et le cache de l'encodeur ; avec des fins à 2,4 s / 1,2 s / 20 s,
//! l'écoute perdait tout le gain du flux continu (mesuré côté Python,
//! `studies/asr_sherpa_candidates.py`).

use std::path::Path;

use sherpa_onnx::{OnlineRecognizer, OnlineRecognizerConfig, OnlineStream};

use crate::stream_asr::{Listener, StreamResult, StreamingRecognizer};

/// Ce qui empêche d'ouvrir le modèle.
#[derive(Debug, thiserror::Error)]
pub enum StreamError {
    /// Un fichier de l'export manque.
    #[error("fichier du modèle en flux introuvable : {0}")]
    Missing(String),
    /// sherpa-onnx a refusé la configuration.
    #[error("sherpa-onnx n'a pas ouvert le modèle en flux de {0}")]
    Refused(String),
}

/// Un reconnaisseur et son flux, branchés sur [`StreamingRecognizer`].
pub struct SherpaStream {
    recognizer: OnlineRecognizer,
    stream: OnlineStream,
}

impl SherpaStream {
    /// Ouvrir l'export de `folder` ; `provider` vaut `"cpu"`, `"cuda"` ou `"coreml"`.
    pub fn open(folder: &Path, threads: i32, provider: &str) -> Result<Self, StreamError> {
        let file = |name: &str| -> Result<String, StreamError> {
            let path = folder.join(name);
            if !path.exists() {
                return Err(StreamError::Missing(path.display().to_string()));
            }
            Ok(path.display().to_string())
        };
        let mut config = OnlineRecognizerConfig::default();
        config.model_config.transducer.encoder = Some(file("encoder.int8.onnx")?);
        config.model_config.transducer.decoder = Some(file("decoder.int8.onnx")?);
        config.model_config.transducer.joiner = Some(file("joiner.int8.onnx")?);
        config.model_config.tokens = Some(file("tokens.txt")?);
        config.model_config.num_threads = threads;
        config.model_config.provider = Some(provider.to_owned());
        config.enable_endpoint = false;
        let recognizer = OnlineRecognizer::create(&config)
            .ok_or_else(|| StreamError::Refused(folder.display().to_string()))?;
        let stream = recognizer.create_stream();
        stream.set_option("language", "auto");
        Ok(Self { recognizer, stream })
    }

    /// Un [`Listener`] prêt à entendre une source.
    pub fn listener(
        folder: &Path,
        threads: i32,
        provider: &str,
    ) -> Result<Listener<Self>, StreamError> {
        Ok(Listener::new(Self::open(folder, threads, provider)?))
    }
}

impl StreamingRecognizer for SherpaStream {
    fn accept(&mut self, sample_rate: u32, pcm: &[f32]) {
        self.stream.accept_waveform(sample_rate as i32, pcm);
    }

    fn decode_ready(&mut self) {
        while self.recognizer.is_ready(&self.stream) {
            self.recognizer.decode(&self.stream);
        }
    }

    fn is_endpoint(&self) -> bool {
        self.recognizer.is_endpoint(&self.stream)
    }

    fn reset(&mut self) {
        self.recognizer.reset(&self.stream);
    }

    fn input_finished(&mut self) {
        self.stream.input_finished();
    }

    fn result(&self) -> StreamResult {
        match self.recognizer.get_result(&self.stream) {
            Some(r) => StreamResult {
                tokens: r.tokens,
                timestamps: r
                    .timestamps
                    .unwrap_or_default()
                    .into_iter()
                    .map(f64::from)
                    .collect(),
                start_time: f64::from(r.start_time.unwrap_or(0.0)),
            },
            None => StreamResult::default(),
        }
    }
}
