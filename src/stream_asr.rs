//! Transcription en flux par Nemotron 3.5 ASR : l'écoute continue, sans le moteur.
//!
//! Jumeau de `vocal_helper/nemotron_stream.py`. Le modèle
//! (`nvidia/nemotron-3.5-asr-streaming-0.6b`, export int8 de sherpa-onnx,
//! licence OpenMDW-1.1) est un transducteur à cache : il veut le flux continu,
//! pas des segments isolés. Poussé segment par segment, il perd ce qu'il gagne
//! (−0,003 [−0,031 ; +0,028] au lieu de −0,031 ; AMI 0,253 au lieu de 0,201). Côté Python il est le
//! défaut en direct : −0,031 de WER apparié contre la tête CTC segment par
//! segment sur 24 fichiers, intervalle à 95 % [−0,051 ; −0,008].
//!
//! Ce module tient tout ce qui vit autour du moteur, donc se vérifie sans
//! modèle :
//!
//! - l'horloge : le temps absolu des mots à travers les remises à zéro du
//!   décodeur (`start_time` + horodatage du jeton, comme sherpa-onnx le rend),
//!   et les trames perdues comblées par du silence ;
//! - le regroupement des pièces en mots ;
//! - la reprise des mots par segment diarisé, dans l'ordre, chacun une fois.
//!
//! Le moteur est un [`StreamingRecognizer`] ; `stream_session::SherpaStream`
//! (feature `sherpa`) le branche sur la caisse `sherpa-onnx`.

use crate::asr::Word;

/// La durée d'une trame de l'encodeur, donc d'un jeton au plus.
pub const TOKEN_S: f64 = 0.08;
/// Le silence poussé en fin de flux : il vide le contexte droit du dernier morceau.
pub const TAIL_S: f64 = 0.6;
/// Le retard du décodeur sur l'audio reçu : un morceau de 560 ms et son contexte droit.
pub const LOOKAHEAD_S: f64 = 0.6;
/// La marge autour d'un segment dans laquelle un mot lui revient encore.
pub const SLACK_S: f64 = 0.3;
/// Un écart d'horloge au-delà duquel des trames sont tenues pour perdues.
pub const GAP_S: f64 = 0.05;

/// L'hypothèse courante d'un flux, depuis sa dernière remise à zéro.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StreamResult {
    /// Les pièces ; une espace (ou `▁`) en tête ouvre un mot.
    pub tokens: Vec<String>,
    /// Le début de chaque pièce, en secondes depuis `start_time`.
    pub timestamps: Vec<f64>,
    /// L'instant de la dernière remise à zéro, en secondes de flux.
    pub start_time: f64,
}

/// Un reconnaisseur en flux : ce que [`Listener`] attend du moteur.
pub trait StreamingRecognizer {
    /// Pousser des échantillons mono.
    fn accept(&mut self, sample_rate: u32, pcm: &[f32]);
    /// Décoder tout ce qui est prêt.
    fn decode_ready(&mut self);
    /// Fin d'énoncé selon les règles du moteur.
    fn is_endpoint(&self) -> bool;
    /// Remettre le décodeur à zéro ; l'horloge du flux continue.
    fn reset(&mut self);
    /// Fin de l'entrée : le moteur vide son contexte.
    fn input_finished(&mut self);
    /// L'hypothèse depuis la dernière remise à zéro.
    fn result(&self) -> StreamResult;
}

/// Regrouper des pièces en mots horodatés : une espace en tête ouvre un mot.
///
/// Un mot finit où commence le jeton suivant, au plus une trame après son
/// dernier jeton ; le dernier finit au plus à `end_s`.
pub fn stream_tokens_to_words(tokens: &[String], starts: &[f64], end_s: f64) -> Vec<Word> {
    let mut words = Vec::new();
    let mut text = String::new();
    let (mut start, mut last) = (0.0f64, 0.0f64);
    let word = |text: &str, start: f64, end: f64| Word {
        text: text.trim().to_owned(),
        start_s: start,
        end_s: end,
        confidence: 1.0,
    };
    for (raw, &at) in tokens.iter().zip(starts) {
        let piece = raw.replace('▁', " ");
        if piece.starts_with(' ') && !text.trim().is_empty() {
            words.push(word(&text, start, at.min(last + TOKEN_S)));
            text.clear();
        }
        if text.trim().is_empty() {
            start = at;
        }
        text.push_str(&piece);
        last = at;
    }
    if !text.trim().is_empty() {
        words.push(word(&text, start, end_s.min(last + TOKEN_S)));
    }
    words
}

fn mid(w: &Word) -> f64 {
    (w.start_s + w.end_s) / 2.0
}

/// Le flux entier, entendu au fil de l'eau : des trames dedans, des mots datés dehors.
pub struct Listener<R: StreamingRecognizer> {
    recognizer: R,
    origin: Option<f64>,
    rate: u32,
    fed: u64,
    final_words: Vec<Word>,
    claimed: f64,
    finished: bool,
}

impl<R: StreamingRecognizer> Listener<R> {
    /// Rien n'est entendu encore.
    pub fn new(recognizer: R) -> Self {
        Self {
            recognizer,
            origin: None,
            rate: 16_000,
            fed: 0,
            final_words: Vec::new(),
            claimed: f64::NEG_INFINITY,
            finished: false,
        }
    }

    fn now(&self) -> f64 {
        self.origin.unwrap_or(0.0) + self.fed as f64 / f64::from(self.rate)
    }

    /// Jusqu'où les mots sont sûrs, en secondes de la source.
    pub fn heard_s(&self) -> f64 {
        match (self.origin, self.finished) {
            (None, _) => f64::NEG_INFINITY,
            (Some(_), true) => f64::INFINITY,
            (Some(_), false) => self.now() - LOOKAHEAD_S,
        }
    }

    /// Pousser une trame qui commence à `t0` ; un trou est comblé par du silence.
    pub fn feed(&mut self, t0: f64, sample_rate: u32, pcm: &[f32]) {
        if self.origin.is_none() {
            self.origin = Some(t0);
            self.rate = sample_rate;
        }
        let gap = t0 - self.now();
        if gap > GAP_S {
            let silence = vec![0.0f32; (gap * f64::from(self.rate)) as usize];
            self.push(&silence);
        }
        self.push(pcm);
    }

    /// Fin de la source : vider le contexte droit et clore le dernier énoncé.
    pub fn finish(&mut self) {
        if self.origin.is_some() && !self.finished {
            let tail = vec![0.0f32; (TAIL_S * f64::from(self.rate)) as usize];
            self.push(&tail);
            self.recognizer.input_finished();
            self.decode();
            let words = self.current();
            self.final_words.extend(words);
        }
        self.finished = true;
    }

    /// Les mots pas encore rendus dont le milieu tombe dans `[t0, t1]`, à la marge près.
    ///
    /// Les segments arrivent dans l'ordre : un mot rendu ne revient jamais, et un
    /// mot tombé entre deux segments n'est rendu à personne.
    pub fn take(&mut self, t0: f64, t1: f64) -> Vec<Word> {
        let mut words = self.final_words.clone();
        words.extend(self.current());
        let out: Vec<Word> = words
            .into_iter()
            .filter(|w| {
                let m = mid(w);
                m > self.claimed && m <= t1 + SLACK_S && m >= t0 - SLACK_S
            })
            .collect();
        if let Some(last) = out.last() {
            self.claimed = mid(last);
        }
        let claimed = self.claimed;
        self.final_words.retain(|w| mid(w) > claimed);
        out
    }

    fn push(&mut self, pcm: &[f32]) {
        self.recognizer.accept(self.rate, pcm);
        self.fed += pcm.len() as u64;
        self.decode();
    }

    fn decode(&mut self) {
        self.recognizer.decode_ready();
        if !self.finished && self.recognizer.is_endpoint() {
            let words = self.current();
            self.final_words.extend(words);
            self.recognizer.reset();
        }
    }

    fn current(&self) -> Vec<Word> {
        if self.finished {
            return Vec::new();
        }
        let result = self.recognizer.result();
        if result.tokens.is_empty() {
            return Vec::new();
        }
        let base = self.origin.unwrap_or(0.0) + result.start_time;
        let starts: Vec<f64> = result.timestamps.iter().map(|t| base + t).collect();
        stream_tokens_to_words(&result.tokens, &starts, self.now())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: u32 = 16_000;

    /// Le même faux moteur que `tests/test_nemotron_stream.py` : un mot `w<k>` à
    /// chaque seconde entendue, fin d'énoncé toutes les 4 s.
    #[derive(Default)]
    struct Fake {
        fed: u64,
        start: f64,
        resets: usize,
    }

    impl StreamingRecognizer for Fake {
        fn accept(&mut self, _rate: u32, pcm: &[f32]) {
            self.fed += pcm.len() as u64;
        }
        fn decode_ready(&mut self) {}
        fn is_endpoint(&self) -> bool {
            self.fed as f64 / f64::from(SR) - self.start >= 4.0
        }
        fn reset(&mut self) {
            self.resets += 1;
            self.start = self.fed as f64 / f64::from(SR);
        }
        fn input_finished(&mut self) {}
        fn result(&self) -> StreamResult {
            let heard = self.fed as f64 / f64::from(SR) - LOOKAHEAD_S;
            let ks: Vec<u64> = (self.start as u64..=heard.max(0.0) as u64)
                .filter(|&k| self.start <= k as f64 && (k as f64) < heard)
                .collect();
            StreamResult {
                tokens: ks.iter().map(|k| format!(" w{k}")).collect(),
                timestamps: ks.iter().map(|&k| k as f64 - self.start).collect(),
                start_time: self.start,
            }
        }
    }

    fn feed_for(listener: &mut Listener<Fake>, seconds: f64, t0: f64) {
        let step = 320; // 20 ms
        let n = (seconds * f64::from(SR)) as usize / step;
        let frame = vec![0.0f32; step];
        for i in 0..n {
            listener.feed(t0 + (i * step) as f64 / f64::from(SR), SR, &frame);
        }
    }

    fn texts(words: &[Word]) -> Vec<&str> {
        words.iter().map(|w| w.text.as_str()).collect()
    }

    #[test]
    fn a_space_opens_a_word() {
        let tokens: Vec<String> = ["▁Bon", "jour", " à", " vous"].map(String::from).to_vec();
        let words = stream_tokens_to_words(&tokens, &[0.0, 0.16, 0.4, 0.56], 1.0);
        assert_eq!(texts(&words), ["Bonjour", "à", "vous"]);
        assert!((words[0].end_s - 0.24).abs() < 1e-9);
        assert!((words[2].end_s - 0.64).abs() < 1e-9);
    }

    #[test]
    fn absolute_time_survives_resets() {
        let mut listener = Listener::new(Fake::default());
        feed_for(&mut listener, 10.0, 100.0);
        listener.finish();
        assert!(listener.recognizer.resets >= 2);
        let words = listener.take(100.0, 110.0);
        let expected: Vec<String> = (0..10).map(|k| format!("w{k}")).collect();
        assert_eq!(texts(&words), expected);
        assert!((words[5].start_s - 105.0).abs() < 1e-6);
    }

    #[test]
    fn each_segment_gets_its_words_once_and_gaps_go_to_nobody() {
        let mut listener = Listener::new(Fake::default());
        feed_for(&mut listener, 12.0, 0.0);
        listener.finish();
        assert_eq!(texts(&listener.take(0.8, 3.2)), ["w1", "w2", "w3"]);
        assert_eq!(texts(&listener.take(6.8, 9.2)), ["w7", "w8", "w9"]);
        assert!(listener.take(0.0, 9.2).is_empty());
    }

    #[test]
    fn lost_frames_are_filled_so_the_clock_stays_on_the_source() {
        let mut listener = Listener::new(Fake::default());
        feed_for(&mut listener, 2.0, 0.0);
        feed_for(&mut listener, 4.0, 5.0);
        listener.finish();
        let words = listener.take(7.5, 8.5);
        assert_eq!(texts(&words), ["w8"]);
        assert!((words[0].start_s - 8.0).abs() < 1e-6);
    }

    #[test]
    fn heard_s_lags_by_the_lookahead_and_opens_at_the_end() {
        let mut listener = Listener::new(Fake::default());
        assert_eq!(listener.heard_s(), f64::NEG_INFINITY);
        feed_for(&mut listener, 3.0, 1.0);
        assert!((listener.heard_s() - (4.0 - LOOKAHEAD_S)).abs() < 1e-9);
        listener.finish();
        assert_eq!(listener.heard_s(), f64::INFINITY);
    }
}
