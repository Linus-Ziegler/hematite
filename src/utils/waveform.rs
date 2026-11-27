use std::f32::consts::TAU;
use std::path::Path;
use std::sync::OnceLock;
use hound::{SampleFormat, WavReader};

static CUSTOM_WAVEFORM: OnceLock<CustomWaveform> = OnceLock::new();

pub fn sine_waveform(t:f32) -> f32 {
    (TAU*t).sin()
}

pub fn square_waveform(t:f32) -> f32 {
    if t<0.5 {
        1.0
    }
    else {
        -1.0
    }
}

pub fn saw_waveform(t:f32) -> f32 {
    2.0*t-1.0
}

pub struct CustomWaveform {
    samples: Vec<f32>,
}

impl CustomWaveform {
    pub fn from_wav<P: AsRef<Path>>(path: P) -> Result<Self, hound::Error> {
        let mut reader = WavReader::open(path)?;
        let spec = reader.spec();
        let channels = spec.channels.max(1) as usize;

        let interleaved: Vec<f32> = match spec.sample_format {
            SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
            SampleFormat::Int => {
                let scale = (1i64 << (spec.bits_per_sample - 1)) as f32;
                reader
                    .samples::<i32>()
                    .map(|s| s.map(|v| v as f32 / scale))
                    .collect::<Result<_, _>>()?
            }
        };

        let samples: Vec<f32> = interleaved
            .into_iter()
            .step_by(channels)
            .map(|v| v.clamp(-1.0, 1.0))
            .collect();

        if samples.is_empty() {
            return Err(hound::Error::FormatError("WAV file contains no samples"));
        }

        Ok(Self {
            samples,
        })
    }

    pub fn sample(&self, t: f32) -> f32 {
        let n = self.samples.len();
        let t = t.clamp(0.0, 1.0 - f32::EPSILON);
        let i = (t * n as f32) as usize;
        self.samples[i.min(n - 1)]
    }
}

fn custom_waveform_fn(t: f32) -> f32 {
    CUSTOM_WAVEFORM
        .get()
        .expect("custom waveform not loaded")
        .sample(t)
}

pub struct Waveform {
    waveform_fn: fn(f32) -> f32,
}

impl Waveform {
    pub fn from_name(name: &str) -> Self {
        let waveform_fn: fn(f32) -> f32 = if name.contains(".wav") {
            let wf = CustomWaveform::from_wav(name).unwrap();
            let _ = CUSTOM_WAVEFORM.set(wf);
            custom_waveform_fn
        } else {
            match name.to_lowercase().as_str() {
                "square" => square_waveform,
                "saw" | "sawtooth" => saw_waveform,
                _ => sine_waveform, // "sin", "sine", and the fallback
            }
        };
        Self { waveform_fn }
    }

    pub fn default_sine() -> Self {
        Self { waveform_fn: sine_waveform }
    }

    pub fn sample(&self, t: f32) -> f32 {
        (self.waveform_fn)(t)
    }
}
