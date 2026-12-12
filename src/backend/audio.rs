//! Pure-Rust audio mixer + Symphonia decoder + Desktop (`cpal`) and
//! Android native NDK (`AAudio`) audio output backend.

use std::io::Cursor;
use std::marker::PhantomData;
use std::sync::{Arc, Mutex};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

const OUTPUT_SAMPLE_RATE: u32 = 44_100;

/// Decoded interleaved stereo f32 PCM buffer at `sample_rate`.
#[derive(Clone)]
struct PcmBuffer {
    samples: Arc<Vec<f32>>,
    sample_rate: u32,
}

impl PcmBuffer {
    fn frames(&self) -> usize {
        self.samples.len() / 2
    }
}

/// Active mixing voice (SFX or Music).
struct ActiveVoice {
    pcm: PcmBuffer,
    pos_frames: f64,
    volume: f32,
    pitch: f32,
    pan: f32,
    looping: bool,
    playing: bool,
    paused: bool,
}

impl ActiveVoice {
    fn new(pcm: PcmBuffer, looping: bool) -> Self {
        Self {
            pcm,
            pos_frames: 0.0,
            volume: 1.0,
            pitch: 1.0,
            pan: 0.5, // Raylib convention: 0.5 = center, 0.0 = right, 1.0 = left
            looping,
            playing: false,
            paused: false,
        }
    }
}

struct MixerState {
    voices: Vec<Option<ActiveVoice>>,
    master_volume: f32,
    sample_rate: u32,
}

impl MixerState {
    fn new(sample_rate: u32) -> Self {
        Self {
            voices: Vec::with_capacity(64),
            master_volume: 1.0,
            sample_rate,
        }
    }

    fn alloc_voice(&mut self, voice: ActiveVoice) -> usize {
        for (i, slot) in self.voices.iter_mut().enumerate() {
            if slot.is_none() {
                *slot = Some(voice);
                return i;
            }
        }
        let id = self.voices.len();
        self.voices.push(Some(voice));
        id
    }

    fn free_voice(&mut self, id: usize) {
        if let Some(slot) = self.voices.get_mut(id) {
            *slot = None;
        }
    }

    /// Mixes all active voices into interleaved stereo f32 output buffer.
    fn mix_stereo_f32(&mut self, out: &mut [f32]) {
        out.fill(0.0);
        let out_rate = self.sample_rate.max(1) as f64;
        let master = self.master_volume;

        for slot in self.voices.iter_mut().flatten() {
            if !slot.playing || slot.paused {
                continue;
            }
            let total_frames = slot.pcm.frames();
            if total_frames == 0 {
                slot.playing = false;
                continue;
            }
            let step = (slot.pcm.sample_rate as f64 / out_rate) * (slot.pitch.max(0.01) as f64);
            // Raylib pan: 0.5 = center, 1.0 = full left, 0.0 = full right
            let pan = slot.pan.clamp(0.0, 1.0);
            let gain_l = (pan * 2.0).min(1.0) * slot.volume * master;
            let gain_r = ((1.0 - pan) * 2.0).min(1.0) * slot.volume * master;
            let src = &slot.pcm.samples;

            for frame in out.chunks_exact_mut(2) {
                let idx = slot.pos_frames as usize;
                if idx >= total_frames {
                    if slot.looping {
                        slot.pos_frames %= total_frames as f64;
                    } else {
                        slot.playing = false;
                        break;
                    }
                }
                let i0 = (slot.pos_frames as usize) % total_frames;
                let i1 = (i0 + 1).min(total_frames - 1);
                let frac = (slot.pos_frames - (i0 as f64)) as f32;

                let l0 = src[i0 * 2];
                let r0 = src[i0 * 2 + 1];
                let l1 = src[i1 * 2];
                let r1 = src[i1 * 2 + 1];

                frame[0] += (l0 + (l1 - l0) * frac) * gain_l;
                frame[1] += (r0 + (r1 - r0) * frac) * gain_r;

                slot.pos_frames += step;
                if slot.pos_frames >= total_frames as f64 {
                    if slot.looping {
                        slot.pos_frames %= total_frames as f64;
                    } else {
                        slot.playing = false;
                        break;
                    }
                }
            }
        }

        for s in out.iter_mut() {
            *s = s.clamp(-1.0, 1.0);
        }
    }
}

fn decode_audio_bytes(ext: &str, bytes: &[u8]) -> Result<PcmBuffer, String> {
    let owned = bytes.to_vec();
    let mss = MediaSourceStream::new(Box::new(Cursor::new(owned)), Default::default());
    let mut hint = Hint::new();
    let clean_ext = ext.trim_start_matches('.');
    if !clean_ext.is_empty() {
        hint.with_extension(clean_ext);
    }

    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| format!("audio probe ({ext}): {e}"))?;

    let mut format = probed.format;
    let track = format
        .default_track()
        .ok_or_else(|| "no default audio track".to_string())?;
    let track_id = track.id;
    let codec_params = track.codec_params.clone();
    let sample_rate = codec_params.sample_rate.unwrap_or(OUTPUT_SAMPLE_RATE);

    let mut decoder = symphonia::default::get_codecs()
        .make(&codec_params, &DecoderOptions::default())
        .map_err(|e| format!("audio decoder: {e}"))?;

    let mut stereo = Vec::<f32>::new();
    let mut sample_buf: Option<SampleBuffer<f32>> = None;

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(symphonia::core::errors::Error::IoError(e))
                if e.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(symphonia::core::errors::Error::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(_) => break,
        };
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(symphonia::core::errors::Error::DecodeError(_)) => continue,
            Err(_) => break,
        };

        let spec = *decoded.spec();
        let channels = spec.channels.count().max(1);
        let duration = decoded.capacity() as u64;
        let sbuf = sample_buf.get_or_insert_with(|| SampleBuffer::<f32>::new(duration, spec));
        if sbuf.capacity() < decoded.capacity() * channels {
            *sbuf = SampleBuffer::<f32>::new(duration, spec);
        }
        sbuf.copy_interleaved_ref(decoded);
        let samples = sbuf.samples();

        match channels {
            1 => {
                stereo.reserve(samples.len() * 2);
                for &s in samples {
                    stereo.push(s);
                    stereo.push(s);
                }
            }
            2 => {
                stereo.extend_from_slice(samples);
            }
            n => {
                stereo.reserve((samples.len() / n) * 2);
                for frame in samples.chunks_exact(n) {
                    stereo.push(frame[0]);
                    stereo.push(frame[1]);
                }
            }
        }
    }

    Ok(PcmBuffer {
        samples: Arc::new(stereo),
        sample_rate,
    })
}

/// Top-level audio engine handle (owns the real-time desktop `cpal` or Android
/// NDK `AAudio` output stream and shared software mixer).
pub struct RaylibAudio {
    mixer: Arc<Mutex<MixerState>>,
    #[cfg(not(any(target_os = "android", target_os = "emscripten")))]
    _stream: Option<cpal::Stream>,
    #[cfg(target_os = "android")]
    _aaudio: Option<android_aaudio::AAudioOutput>,
}

impl RaylibAudio {
    pub fn init_audio_device() -> Result<Self, String> {
        #[cfg(not(any(target_os = "android", target_os = "emscripten")))]
        {
            use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
            let host = cpal::default_host();
            let Some(device) = host.default_output_device() else {
                // Headless / CI container without sound card: keep silent mixer alive.
                let mixer = Arc::new(Mutex::new(MixerState::new(OUTPUT_SAMPLE_RATE)));
                return Ok(Self {
                    mixer,
                    _stream: None,
                });
            };
            let config = match device.default_output_config() {
                Ok(c) => c,
                Err(_) => {
                    let mixer = Arc::new(Mutex::new(MixerState::new(OUTPUT_SAMPLE_RATE)));
                    return Ok(Self {
                        mixer,
                        _stream: None,
                    });
                }
            };
            let sample_rate = config.sample_rate().0;
            let channels = config.channels() as usize;
            let mixer = Arc::new(Mutex::new(MixerState::new(sample_rate)));
            let stream = build_cpal_stream(&device, &config, channels, Arc::clone(&mixer)).ok();
            if let Some(ref s) = stream {
                let _ = s.play();
            }
            Ok(Self {
                mixer,
                _stream: stream,
            })
        }

        #[cfg(target_os = "android")]
        {
            let mixer = Arc::new(Mutex::new(MixerState::new(OUTPUT_SAMPLE_RATE)));
            let aaudio = android_aaudio::AAudioOutput::start(Arc::clone(&mixer)).ok();
            Ok(Self {
                mixer,
                _aaudio: aaudio,
            })
        }

        #[cfg(target_os = "emscripten")]
        {
            let mixer = Arc::new(Mutex::new(MixerState::new(OUTPUT_SAMPLE_RATE)));
            Ok(Self { mixer })
        }
    }

    pub fn new_wave_from_memory(&self, ext: &str, bytes: &[u8]) -> Result<Wave, String> {
        let pcm = decode_audio_bytes(ext, bytes)?;
        Ok(Wave { pcm })
    }

    pub fn new_sound_from_wave(&self, wave: &Wave) -> Result<Sound<'_>, String> {
        let id = self
            .mixer
            .lock()
            .unwrap()
            .alloc_voice(ActiveVoice::new(wave.pcm.clone(), false));
        Ok(Sound {
            mixer: Arc::clone(&self.mixer),
            pcm: wave.pcm.clone(),
            id,
            _marker: PhantomData,
        })
    }

    pub fn new_music_from_memory(&self, ext: &str, bytes: &[u8]) -> Result<Music<'_>, String> {
        let pcm = decode_audio_bytes(ext, bytes)?;
        let id = self
            .mixer
            .lock()
            .unwrap()
            .alloc_voice(ActiveVoice::new(pcm, true));
        Ok(Music {
            mixer: Arc::clone(&self.mixer),
            id,
            looping: true,
            _marker: PhantomData,
        })
    }

    pub fn set_master_volume(&self, volume: f32) {
        self.mixer.lock().unwrap().master_volume = volume.clamp(0.0, 1.0);
    }
}

#[cfg(not(any(target_os = "android", target_os = "emscripten")))]
fn build_cpal_stream(
    device: &cpal::Device,
    config: &cpal::SupportedStreamConfig,
    channels: usize,
    mixer: Arc<Mutex<MixerState>>,
) -> Result<cpal::Stream, String> {
    use cpal::traits::DeviceTrait;
    let err_fn = |err| crate::msg::warn!("audio stream error: {err}");
    let stream_cfg: cpal::StreamConfig = config.clone().into();
    let ch = channels.max(1);

    let stream = match config.sample_format() {
        cpal::SampleFormat::F32 => {
            let mut scratch = Vec::<f32>::new();
            device.build_output_stream(
                &stream_cfg,
                move |data: &mut [f32], _| {
                    let frames = data.len() / ch;
                    scratch.resize(frames * 2, 0.0);
                    if let Ok(mut m) = mixer.lock() {
                        m.mix_stereo_f32(&mut scratch);
                    }
                    for (i, frame) in data.chunks_exact_mut(ch).enumerate() {
                        let l = scratch[i * 2];
                        let r = scratch[i * 2 + 1];
                        if ch == 1 {
                            frame[0] = (l + r) * 0.5;
                        } else {
                            frame[0] = l;
                            frame[1] = r;
                            for s in &mut frame[2..] {
                                *s = 0.0;
                            }
                        }
                    }
                },
                err_fn,
                None,
            )
        }
        cpal::SampleFormat::I16 => {
            let mut scratch = Vec::<f32>::new();
            device.build_output_stream(
                &stream_cfg,
                move |data: &mut [i16], _| {
                    let frames = data.len() / ch;
                    scratch.resize(frames * 2, 0.0);
                    if let Ok(mut m) = mixer.lock() {
                        m.mix_stereo_f32(&mut scratch);
                    }
                    for (i, frame) in data.chunks_exact_mut(ch).enumerate() {
                        let l = (scratch[i * 2] * 32767.0) as i16;
                        let r = (scratch[i * 2 + 1] * 32767.0) as i16;
                        if ch == 1 {
                            frame[0] = (((l as i32) + (r as i32)) / 2) as i16;
                        } else {
                            frame[0] = l;
                            frame[1] = r;
                            for s in &mut frame[2..] {
                                *s = 0;
                            }
                        }
                    }
                },
                err_fn,
                None,
            )
        }
        other => return Err(format!("unsupported cpal sample format: {other:?}")),
    }
    .map_err(|e| format!("build_output_stream: {e}"))?;

    Ok(stream)
}

pub struct Wave {
    pcm: PcmBuffer,
}

pub struct Sound<'a> {
    mixer: Arc<Mutex<MixerState>>,
    pcm: PcmBuffer,
    id: usize,
    _marker: PhantomData<&'a RaylibAudio>,
}

impl<'a> Sound<'a> {
    pub fn alias<'b>(&'b self) -> Result<SoundAlias<'b, 'a>, String> {
        let id = self
            .mixer
            .lock()
            .unwrap()
            .alloc_voice(ActiveVoice::new(self.pcm.clone(), false));
        Ok(SoundAlias {
            mixer: Arc::clone(&self.mixer),
            id,
            _marker: PhantomData,
        })
    }

    pub fn is_playing(&self) -> bool {
        self.mixer
            .lock()
            .unwrap()
            .voices
            .get(self.id)
            .and_then(|s| s.as_ref())
            .is_some_and(|v| v.playing && !v.paused)
    }

    pub fn play(&self) {
        if let Some(Some(v)) = self.mixer.lock().unwrap().voices.get_mut(self.id) {
            v.pos_frames = 0.0;
            v.playing = true;
            v.paused = false;
        }
    }

    pub fn stop(&self) {
        if let Some(Some(v)) = self.mixer.lock().unwrap().voices.get_mut(self.id) {
            v.playing = false;
            v.paused = false;
            v.pos_frames = 0.0;
        }
    }

    pub fn set_volume(&self, vol: f32) {
        if let Some(Some(v)) = self.mixer.lock().unwrap().voices.get_mut(self.id) {
            v.volume = vol;
        }
    }

    pub fn set_pitch(&self, pitch: f32) {
        if let Some(Some(v)) = self.mixer.lock().unwrap().voices.get_mut(self.id) {
            v.pitch = pitch;
        }
    }

    pub fn set_pan(&self, pan: f32) {
        if let Some(Some(v)) = self.mixer.lock().unwrap().voices.get_mut(self.id) {
            v.pan = pan;
        }
    }
}

impl Drop for Sound<'_> {
    fn drop(&mut self) {
        self.mixer.lock().unwrap().free_voice(self.id);
    }
}

pub struct SoundAlias<'b, 'a> {
    mixer: Arc<Mutex<MixerState>>,
    id: usize,
    _marker: PhantomData<(&'b Sound<'a>, &'a RaylibAudio)>,
}

impl SoundAlias<'_, '_> {
    pub fn is_playing(&self) -> bool {
        self.mixer
            .lock()
            .unwrap()
            .voices
            .get(self.id)
            .and_then(|s| s.as_ref())
            .is_some_and(|v| v.playing && !v.paused)
    }

    pub fn play(&self) {
        if let Some(Some(v)) = self.mixer.lock().unwrap().voices.get_mut(self.id) {
            v.pos_frames = 0.0;
            v.playing = true;
            v.paused = false;
        }
    }

    pub fn stop(&self) {
        if let Some(Some(v)) = self.mixer.lock().unwrap().voices.get_mut(self.id) {
            v.playing = false;
            v.paused = false;
            v.pos_frames = 0.0;
        }
    }

    pub fn set_volume(&self, vol: f32) {
        if let Some(Some(v)) = self.mixer.lock().unwrap().voices.get_mut(self.id) {
            v.volume = vol;
        }
    }

    pub fn set_pitch(&self, pitch: f32) {
        if let Some(Some(v)) = self.mixer.lock().unwrap().voices.get_mut(self.id) {
            v.pitch = pitch;
        }
    }

    pub fn set_pan(&self, pan: f32) {
        if let Some(Some(v)) = self.mixer.lock().unwrap().voices.get_mut(self.id) {
            v.pan = pan;
        }
    }
}

impl Drop for SoundAlias<'_, '_> {
    fn drop(&mut self) {
        self.mixer.lock().unwrap().free_voice(self.id);
    }
}

pub struct Music<'a> {
    mixer: Arc<Mutex<MixerState>>,
    id: usize,
    pub looping: bool,
    _marker: PhantomData<&'a RaylibAudio>,
}

impl<'a> Music<'a> {
    pub fn set_looping(&mut self, looping: bool) {
        self.looping = looping;
        if let Some(Some(v)) = self.mixer.lock().unwrap().voices.get_mut(self.id) {
            v.looping = looping;
        }
    }

    pub fn play_stream(&self) {
        if let Some(Some(v)) = self.mixer.lock().unwrap().voices.get_mut(self.id) {
            v.looping = self.looping;
            v.pos_frames = 0.0;
            v.playing = true;
            v.paused = false;
        }
    }

    pub fn stop_stream(&self) {
        if let Some(Some(v)) = self.mixer.lock().unwrap().voices.get_mut(self.id) {
            v.playing = false;
            v.paused = false;
            v.pos_frames = 0.0;
        }
    }

    pub fn pause_stream(&self) {
        if let Some(Some(v)) = self.mixer.lock().unwrap().voices.get_mut(self.id) {
            v.paused = true;
        }
    }

    pub fn resume_stream(&self) {
        if let Some(Some(v)) = self.mixer.lock().unwrap().voices.get_mut(self.id) {
            v.paused = false;
        }
    }

    pub fn update_stream(&self) {
        if let Some(Some(v)) = self.mixer.lock().unwrap().voices.get_mut(self.id) {
            v.looping = self.looping;
        }
    }

    pub fn set_volume(&self, vol: f32) {
        if let Some(Some(v)) = self.mixer.lock().unwrap().voices.get_mut(self.id) {
            v.volume = vol;
        }
    }

    pub fn set_pitch(&self, pitch: f32) {
        if let Some(Some(v)) = self.mixer.lock().unwrap().voices.get_mut(self.id) {
            v.pitch = pitch;
        }
    }

    pub fn set_pan(&self, pan: f32) {
        if let Some(Some(v)) = self.mixer.lock().unwrap().voices.get_mut(self.id) {
            v.pan = pan;
        }
    }
}

impl Drop for Music<'_> {
    fn drop(&mut self) {
        self.mixer.lock().unwrap().free_voice(self.id);
    }
}

/// Native Android NDK `AAudio` low-latency stereo f32 audio output (API 26+).
#[cfg(target_os = "android")]
mod android_aaudio {
    use super::{MixerState, OUTPUT_SAMPLE_RATE};
    use std::ffi::c_void;
    use std::ptr;
    use std::sync::{Arc, Mutex};

    type AAudioResult = i32;
    const AAUDIO_OK: AAudioResult = 0;
    const AAUDIO_DIRECTION_OUTPUT: i32 = 0;
    const AAUDIO_FORMAT_PCM_FLOAT: i32 = 2;
    const AAUDIO_PERFORMANCE_MODE_LOW_LATENCY: i32 = 12;
    const AAUDIO_CALLBACK_RESULT_CONTINUE: i32 = 0;

    #[repr(C)]
    struct AAudioStreamBuilder {
        _private: [u8; 0],
    }
    #[repr(C)]
    struct AAudioStream {
        _private: [u8; 0],
    }

    type DataCallback = extern "C" fn(
        stream: *mut AAudioStream,
        user_data: *mut c_void,
        audio_data: *mut c_void,
        num_frames: i32,
    ) -> i32;

    #[link(name = "aaudio")]
    unsafe extern "C" {
        fn AAudio_createStreamBuilder(builder: *mut *mut AAudioStreamBuilder) -> AAudioResult;
        fn AAudioStreamBuilder_delete(builder: *mut AAudioStreamBuilder) -> AAudioResult;
        fn AAudioStreamBuilder_setDirection(builder: *mut AAudioStreamBuilder, direction: i32);
        fn AAudioStreamBuilder_setSampleRate(builder: *mut AAudioStreamBuilder, rate: i32);
        fn AAudioStreamBuilder_setChannelCount(builder: *mut AAudioStreamBuilder, count: i32);
        fn AAudioStreamBuilder_setFormat(builder: *mut AAudioStreamBuilder, format: i32);
        fn AAudioStreamBuilder_setPerformanceMode(builder: *mut AAudioStreamBuilder, mode: i32);
        fn AAudioStreamBuilder_setDataCallback(
            builder: *mut AAudioStreamBuilder,
            cb: DataCallback,
            user_data: *mut c_void,
        );
        fn AAudioStreamBuilder_openStream(
            builder: *mut AAudioStreamBuilder,
            stream: *mut *mut AAudioStream,
        ) -> AAudioResult;
        fn AAudioStream_getSampleRate(stream: *mut AAudioStream) -> i32;
        fn AAudioStream_requestStart(stream: *mut AAudioStream) -> AAudioResult;
        fn AAudioStream_requestStop(stream: *mut AAudioStream) -> AAudioResult;
        fn AAudioStream_close(stream: *mut AAudioStream) -> AAudioResult;
    }

    extern "C" fn data_callback(
        _stream: *mut AAudioStream,
        user_data: *mut c_void,
        audio_data: *mut c_void,
        num_frames: i32,
    ) -> i32 {
        if user_data.is_null() || audio_data.is_null() || num_frames <= 0 {
            return AAUDIO_CALLBACK_RESULT_CONTINUE;
        }
        let mixer = unsafe { &*(user_data as *const Mutex<MixerState>) };
        let out = unsafe {
            std::slice::from_raw_parts_mut(audio_data as *mut f32, (num_frames as usize) * 2)
        };
        if let Ok(mut guard) = mixer.lock() {
            guard.mix_stereo_f32(out);
        } else {
            out.fill(0.0);
        }
        AAUDIO_CALLBACK_RESULT_CONTINUE
    }

    pub struct AAudioOutput {
        stream: *mut AAudioStream,
        _mixer_pin: *const Mutex<MixerState>,
    }

    unsafe impl Send for AAudioOutput {}

    impl AAudioOutput {
        pub fn start(mixer: Arc<Mutex<MixerState>>) -> Result<Self, String> {
            let mut builder: *mut AAudioStreamBuilder = ptr::null_mut();
            let res = unsafe { AAudio_createStreamBuilder(&mut builder) };
            if res != AAUDIO_OK || builder.is_null() {
                return Err(format!("AAudio_createStreamBuilder failed: {res}"));
            }

            let mixer_raw = Arc::into_raw(mixer);
            unsafe {
                AAudioStreamBuilder_setDirection(builder, AAUDIO_DIRECTION_OUTPUT);
                AAudioStreamBuilder_setSampleRate(builder, OUTPUT_SAMPLE_RATE as i32);
                AAudioStreamBuilder_setChannelCount(builder, 2);
                AAudioStreamBuilder_setFormat(builder, AAUDIO_FORMAT_PCM_FLOAT);
                AAudioStreamBuilder_setPerformanceMode(builder, AAUDIO_PERFORMANCE_MODE_LOW_LATENCY);
                AAudioStreamBuilder_setDataCallback(
                    builder,
                    data_callback,
                    mixer_raw as *mut c_void,
                );
            }

            let mut stream: *mut AAudioStream = ptr::null_mut();
            let open_res = unsafe { AAudioStreamBuilder_openStream(builder, &mut stream) };
            unsafe { AAudioStreamBuilder_delete(builder) };

            if open_res != AAUDIO_OK || stream.is_null() {
                unsafe { drop(Arc::from_raw(mixer_raw)) };
                return Err(format!("AAudioStreamBuilder_openStream failed: {open_res}"));
            }

            let actual_rate = unsafe { AAudioStream_getSampleRate(stream) };
            if actual_rate > 0 {
                let m = unsafe { &*mixer_raw };
                if let Ok(mut guard) = m.lock() {
                    guard.sample_rate = actual_rate as u32;
                }
            }

            let start_res = unsafe { AAudioStream_requestStart(stream) };
            if start_res != AAUDIO_OK {
                unsafe {
                    AAudioStream_close(stream);
                    drop(Arc::from_raw(mixer_raw));
                }
                return Err(format!("AAudioStream_requestStart failed: {start_res}"));
            }

            Ok(Self {
                stream,
                _mixer_pin: mixer_raw,
            })
        }
    }

    impl Drop for AAudioOutput {
        fn drop(&mut self) {
            unsafe {
                AAudioStream_requestStop(self.stream);
                AAudioStream_close(self.stream);
                drop(Arc::from_raw(self._mixer_pin));
            }
        }
    }
}
