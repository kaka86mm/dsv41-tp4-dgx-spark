//! Frames of the front-end ↔ rank-0 protocol (docs/protocol.md, engine/common/frontend_protocol.h).
//! An 8-byte header `{u32 size; u16 type; u16 reserved}`, then `size` payload bytes: a fixed
//! little-endian struct followed by arrays.

use tokio::io::{AsyncRead, AsyncReadExt};

pub const VERSION: u32 = 1;
pub const DEFAULT_SOCKET: &str = "/tmp/dsgb10-engine.sock";
/// Up to 100 image spans, plus room for a 1M-token prompt and framing.
pub const MAX_FRAME: usize = crate::vision::MAX_IMAGES * crate::vision::MAX_IMAGE_ROWS * crate::vision::IMAGE_DIM * 2 + (8 << 20);
/// Cap for frames the engine sends to the front-end (HELLO, TOKENS, DONE): 16 MiB.
pub const MAX_ENGINE_FRAME: usize = 16 << 20;

/// A SUBMIT's fields before stop_ids[] (docs/protocol.md).
const SUBMIT_FIXED: usize = 72;

pub const T_HELLO: u16 = 0x01;
pub const T_SUBMIT: u16 = 0x02;
pub const T_CANCEL: u16 = 0x03;
pub const T_RELEASE: u16 = 0x04;
pub const T_HELLO_ENGINE: u16 = 0x81;
pub const T_TOKENS: u16 = 0x82;
pub const T_DONE: u16 = 0x83;

pub const FLAG_SEED: u32 = 1;
pub const FLAG_KEEP: u32 = 2;
pub const FLAG_LOGPROBS: u32 = 4;
/// vision: the image part (vision::payload) follows prompt[]
pub const FLAG_IMAGES: u32 = 8;
/// vision: the image part is sparse (vision::payload_sparse): spans, present mask, then only the
/// present images' rows. Valid only together with FLAG_IMAGES.
pub const FLAG_IMAGES_SPARSE: u32 = 256;
/// copy drafts: the client's `prediction` as token ids after prompt[], their count in the header's
/// reserved word. Drafts only (the engine verifies every token); only requests with a prediction set
/// it, and only with `--prediction`.
pub const FLAG_PREDICTION: u32 = 16;
pub const FLAG_EXACT: u32 = 32;
pub const FLAG_LOOP: u32 = 64;
pub const FLAG_GLP: u32 = 128;

pub const TOK_LOGPROBS: u32 = 1;
pub const TOK_TOP: u32 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DoneReason {
    Stop = 0,
    Length = 1,
    Cancelled = 2,
    Context = 3,
    Error = 4,
    NeedImages = 5,
}

impl DoneReason {
    pub fn from_u32(v: u32) -> DoneReason {
        match v {
            0 => DoneReason::Stop,
            1 => DoneReason::Length,
            2 => DoneReason::Cancelled,
            3 => DoneReason::Context,
            4 => DoneReason::Error,
            5 => DoneReason::NeedImages,
            _ => DoneReason::Error,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Submit {
    pub req_id: u64,
    pub session_id: u64,
    pub base_session_id: u64,
    pub seed: u64,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub max_new_tokens: u32,
    pub flags: u32,
    pub n_top_logprobs: u32,
    pub prefix_hint: u32,
    pub stop_ids: Vec<u32>,
    pub prompt: Vec<u32>,
    /// vision: the image part after prompt[] (with FLAG_IMAGES); None for text
    pub images: Option<Vec<u8>>,
    /// copy drafts: the prediction's token ids (with FLAG_PREDICTION); empty for none
    pub prediction: Vec<u32>,
}

impl Submit {
    /// The image part's spans, (start, rows, hash) each, checked against the prompt: every span lies
    /// within it, on image placeholders, in order and without overlap. Empty for a text request.
    pub fn image_spans(&self) -> Result<Vec<(u32, u32, u64)>, String> {
        let Some(part) = &self.images else { return Ok(Vec::new()) };
        let n = u32::from_le_bytes(part.get(..4).ok_or("image part too short")?.try_into().unwrap()) as usize;
        let end = n.checked_mul(16).and_then(|x| x.checked_add(4)).ok_or("image part too large")?;
        let table = part.get(4..end).ok_or("image part too short")?;
        let mut spans = Vec::with_capacity(n);
        let mut end = 0usize;
        for t in table.chunks_exact(16) {
            let start = u32::from_le_bytes(t[..4].try_into().unwrap());
            let rows = u32::from_le_bytes(t[4..8].try_into().unwrap());
            let hash = u64::from_le_bytes(t[8..].try_into().unwrap());
            let (a, b) = (start as usize, (start as usize).checked_add(rows as usize).ok_or("image span overflows")?);
            // rank 0 requires start + rows < prompt.len(): the image-end token follows every span.
            if rows == 0 || a < end || b >= self.prompt.len() || self.prompt[a..b].iter().any(|&id| id != crate::vision::IMAGE_TOKEN_ID) {
                return Err(format!("image span {start}+{rows} is not on image placeholders of the prompt"));
            }
            end = b;
            spans.push((start, rows, hash));
        }
        Ok(spans)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct HelloEngine {
    pub version: u32,
    pub max_context: u32,
    pub vocab_size: u32,
    pub eos_id: u32,
    pub max_sessions: u32,
    pub name: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tokens {
    pub req_id: u64,
    pub ids: Vec<u32>,
    pub logprobs: Option<Vec<f32>>,
    /// n_top (id, logprob) pairs per token
    pub top: Option<Vec<(u32, f32)>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Done {
    pub req_id: u64,
    pub reason: DoneReason,
    pub prompt_tokens: u32,
    pub cached_tokens: u32,
    pub completion_tokens: u32,
    pub queue_us: u64,
    pub prefill_us: u64,
    pub decode_us: u64,
    /// Number of prompt tokens the engine had prefilled when this request ended (cancelled mid-prefill).
    pub prefilled_tokens: u32,
    pub error: String,
}

/// A decoded frame, either direction.
#[derive(Clone, Debug, PartialEq)]
pub enum Frame {
    Hello { version: u32 },
    Submit(Submit),
    Cancel { req_id: u64 },
    Release { session_id: u64 },
    HelloEngine(HelloEngine),
    Tokens(Tokens),
    Done(Done),
}

// ------------------------------------------------------------------ encoding

struct W(Vec<u8>);

impl W {
    fn new(ty: u16) -> W {
        let mut v = Vec::with_capacity(64);
        v.extend_from_slice(&0u32.to_le_bytes());
        v.extend_from_slice(&ty.to_le_bytes());
        v.extend_from_slice(&0u16.to_le_bytes());
        W(v)
    }
    fn u32(&mut self, x: u32) -> &mut Self {
        self.0.extend_from_slice(&x.to_le_bytes());
        self
    }
    fn u64(&mut self, x: u64) -> &mut Self {
        self.0.extend_from_slice(&x.to_le_bytes());
        self
    }
    fn f32(&mut self, x: f32) -> &mut Self {
        self.0.extend_from_slice(&x.to_le_bytes());
        self
    }
    fn u32s(&mut self, xs: &[u32]) -> &mut Self {
        self.0.reserve(xs.len() * 4);
        for x in xs {
            self.0.extend_from_slice(&x.to_le_bytes());
        }
        self
    }
    fn try_finish(mut self) -> Result<Vec<u8>, String> {
        let size = self.0.len() - 8;
        if size > MAX_FRAME {
            return Err(format!("frame of {size} bytes exceeds MAX_FRAME"));
        }
        self.0[..4].copy_from_slice(&(size as u32).to_le_bytes());
        Ok(self.0)
    }
}

impl Frame {
    pub fn try_encode(&self) -> Result<Vec<u8>, String> {
        match self {
            Frame::Hello { version } => {
                let mut w = W::new(T_HELLO);
                w.u32(*version).u32(0);
                w.try_finish()
            }
            Frame::Submit(s) => {
                let mut w = W::new(T_SUBMIT);
                // the whole frame at once: growing by doubling would hold up to twice an image part
                let npred = if s.flags & FLAG_PREDICTION != 0 { s.prediction.len() as u32 } else { 0 };
                let image_len = if s.flags & FLAG_IMAGES != 0 { s.images.as_ref().map_or(0, Vec::len) } else { 0 };
                w.0.reserve_exact(SUBMIT_FIXED + 4 * (s.stop_ids.len() + s.prompt.len() + npred as usize) + image_len);
                w.u64(s.req_id).u64(s.session_id).u64(s.base_session_id).u64(s.seed);
                w.f32(s.temperature).f32(s.top_p).u32(s.top_k).u32(s.max_new_tokens);
                w.u32(s.flags).u32(s.n_top_logprobs).u32(s.prefix_hint);
                w.u32(s.stop_ids.len() as u32).u32(s.prompt.len() as u32).u32(npred);
                w.u32s(&s.stop_ids).u32s(&s.prompt);
                if npred > 0 {
                    w.u32s(&s.prediction);
                }
                if s.flags & FLAG_IMAGES != 0 {
                    if let Some(img) = &s.images {
                        w.0.extend_from_slice(img);
                    }
                }
                w.try_finish()
            }
            Frame::Cancel { req_id } => {
                let mut w = W::new(T_CANCEL);
                w.u64(*req_id);
                w.try_finish()
            }
            Frame::Release { session_id } => {
                let mut w = W::new(T_RELEASE);
                w.u64(*session_id);
                w.try_finish()
            }
            Frame::HelloEngine(h) => {
                let mut w = W::new(T_HELLO_ENGINE);
                w.u32(h.version).u32(h.max_context).u32(h.vocab_size).u32(h.eos_id).u32(h.max_sessions);
                w.u32(h.name.len() as u32);
                w.0.extend_from_slice(h.name.as_bytes());
                w.try_finish()
            }
            Frame::Tokens(t) => {
                let mut w = W::new(T_TOKENS);
                let flags = if t.logprobs.is_some() { TOK_LOGPROBS } else { 0 } | if t.top.is_some() { TOK_TOP } else { 0 };
                w.u64(t.req_id).u32(t.ids.len() as u32).u32(flags).u32s(&t.ids);
                if let Some(lp) = &t.logprobs {
                    for x in lp {
                        w.f32(*x);
                    }
                }
                if let Some(top) = &t.top {
                    for (id, lp) in top {
                        w.u32(*id).f32(*lp);
                    }
                }
                w.try_finish()
            }
            Frame::Done(d) => {
                let mut w = W::new(T_DONE);
                w.u64(d.req_id).u32(d.reason as u32).u32(d.prompt_tokens).u32(d.cached_tokens).u32(d.completion_tokens);
                w.u64(d.queue_us).u64(d.prefill_us).u64(d.decode_us).u32(d.error.len() as u32).u32(d.prefilled_tokens);
                w.0.extend_from_slice(d.error.as_bytes());
                w.try_finish()
            }
        }
    }

    pub fn encode(&self) -> Vec<u8> {
        self.try_encode().expect("frame exceeds MAX_FRAME")
    }

    /// Decode one frame's payload. `n_top` is the request's n_top_logprobs, needed to size the
    /// top-logprob array of a TOKENS frame (pass 0 if it is not known; such arrays are then rejected).
    pub fn decode(ty: u16, p: &[u8], n_top: impl Fn(u64) -> u32) -> Result<Frame, String> {
        let mut r = R { p, i: 0 };
        let f = match ty {
            T_HELLO => {
                let version = r.u32()?;
                r.u32()?;
                Frame::Hello { version }
            }
            T_SUBMIT => {
                let req_id = r.u64()?;
                let session_id = r.u64()?;
                let base_session_id = r.u64()?;
                let seed = r.u64()?;
                let temperature = r.f32()?;
                let top_p = r.f32()?;
                let top_k = r.u32()?;
                let max_new_tokens = r.u32()?;
                let flags = r.u32()?;
                let n_top_logprobs = r.u32()?;
                let prefix_hint = r.u32()?;
                let n_stop = r.u32()? as usize;
                let n_prompt = r.u32()? as usize;
                let n_pred = r.u32()? as usize;
                let stop_ids = r.u32s(n_stop)?;
                let prompt = r.u32s(n_prompt)?;
                let prediction = if flags & FLAG_PREDICTION != 0 { r.u32s(n_pred)? } else { Vec::new() };
                if flags & FLAG_IMAGES_SPARSE != 0 && flags & FLAG_IMAGES == 0 {
                    return Err("SUBMIT with FLAG_IMAGES_SPARSE but not FLAG_IMAGES".into());
                }
                // vision: the image part, taken only when it is laid out as rank 0 requires it
                // (engine/server/serve.cpp): u32 n, n spans, then exactly the spans' rows
                let images = if flags & FLAG_IMAGES != 0 {
                    let part = &r.p[r.i..];
                    let n = r.u32()? as usize;
                    if !(1..=crate::vision::MAX_IMAGES).contains(&n) {
                        return Err(format!("SUBMIT with {n} images"));
                    }
                    let mut span_rows = Vec::with_capacity(n);
                    for _ in 0..n {
                        r.u32()?; // start
                        let span = r.u32()? as usize;
                        r.u64()?; // hash
                        if !(3..=crate::vision::MAX_IMAGE_ROWS).contains(&span) {
                            return Err(format!("SUBMIT with an image span of {span} rows"));
                        }
                        span_rows.push(span);
                    }
                    if flags & FLAG_IMAGES_SPARSE != 0 {
                        let mask_lo = r.u64()?;
                        let mask_hi = r.u64()?;
                        for i in n..128 {
                            let bit = if i < 64 { (mask_lo >> i) & 1 } else { (mask_hi >> (i - 64)) & 1 };
                            if bit != 0 {
                                return Err(format!("SUBMIT sparse image mask has bit {i} set for {n} images"));
                            }
                        }
                        let mut present_rows = 0usize;
                        for (i, &rows) in span_rows.iter().enumerate() {
                            let bit = if i < 64 { (mask_lo >> i) & 1 } else { (mask_hi >> (i - 64)) & 1 };
                            if bit != 0 {
                                present_rows += rows;
                            }
                        }
                        let want = present_rows * crate::vision::IMAGE_DIM * 2;
                        let remaining = r.p.len() - r.i;
                        if remaining != want {
                            return Err("SUBMIT: the sparse image rows do not match the present mask".into());
                        }
                        r.bytes(want)?;
                    } else {
                        let rows: usize = span_rows.iter().sum();
                        r.bytes(rows * crate::vision::IMAGE_DIM * 2).map_err(|_| "SUBMIT: the image rows do not match the spans".to_string())?;
                    }
                    Some(part[..part.len() - (r.p.len() - r.i)].to_vec())
                } else {
                    None
                };
                Frame::Submit(Submit {
                    req_id,
                    session_id,
                    base_session_id,
                    seed,
                    temperature,
                    top_p,
                    top_k,
                    max_new_tokens,
                    flags,
                    n_top_logprobs,
                    prefix_hint,
                    stop_ids,
                    prompt,
                    images,
                    prediction,
                })
            }
            T_CANCEL => Frame::Cancel { req_id: r.u64()? },
            T_RELEASE => Frame::Release { session_id: r.u64()? },
            T_HELLO_ENGINE => {
                let version = r.u32()?;
                let max_context = r.u32()?;
                let vocab_size = r.u32()?;
                let eos_id = r.u32()?;
                let max_sessions = r.u32()?;
                let n = r.u32()? as usize;
                let name = String::from_utf8_lossy(r.bytes(n)?).into_owned();
                Frame::HelloEngine(HelloEngine { version, max_context, vocab_size, eos_id, max_sessions, name })
            }
            T_TOKENS => {
                let req_id = r.u64()?;
                let n = r.u32()? as usize;
                let flags = r.u32()?;
                let ids = r.u32s(n)?;
                let logprobs = if flags & TOK_LOGPROBS != 0 { Some((0..n).map(|_| r.f32()).collect::<Result<Vec<_>, _>>()?) } else { None };
                let top = if flags & TOK_TOP != 0 {
                    let k = n_top(req_id) as usize;
                    let count = n.checked_mul(k).ok_or("bad length")?;
                    Some((0..count).map(|_| Ok((r.u32()?, r.f32()?))).collect::<Result<Vec<_>, String>>()?)
                } else {
                    None
                };
                Frame::Tokens(Tokens { req_id, ids, logprobs, top })
            }
            T_DONE => {
                let req_id = r.u64()?;
                let reason = DoneReason::from_u32(r.u32()?);
                let prompt_tokens = r.u32()?;
                let cached_tokens = r.u32()?;
                let completion_tokens = r.u32()?;
                let queue_us = r.u64()?;
                let prefill_us = r.u64()?;
                let decode_us = r.u64()?;
                let n = r.u32()? as usize;
                let prefilled_tokens = r.u32()?;
                let error = String::from_utf8_lossy(r.bytes(n)?).into_owned();
                Frame::Done(Done { req_id, reason, prompt_tokens, cached_tokens, completion_tokens, queue_us, prefill_us, decode_us, prefilled_tokens, error })
            }
            _ => return Err(format!("unknown frame type {ty:#x}")),
        };
        if r.i != p.len() {
            return Err(format!("frame type {ty:#x}: {} trailing bytes", p.len() - r.i));
        }
        Ok(f)
    }
}

struct R<'a> {
    p: &'a [u8],
    i: usize,
}

impl<'a> R<'a> {
    fn bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.p.len() - self.i < n {
            return Err("truncated frame".into());
        }
        let b = &self.p[self.i..self.i + n];
        self.i += n;
        Ok(b)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.bytes(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }
    fn u32s(&mut self, n: usize) -> Result<Vec<u32>, String> {
        let b = self.bytes(n.checked_mul(4).ok_or("bad length")?)?;
        Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    }
}

/// Read one frame: (type, payload). Ok(None) on a clean end of stream between frames.
pub async fn read_frame<Rd: AsyncRead + Unpin>(rd: &mut Rd) -> std::io::Result<Option<(u16, Vec<u8>)>> {
    read_frame_limited(rd, MAX_FRAME).await
}

/// Read one frame with an explicit payload cap.
pub async fn read_frame_limited<Rd: AsyncRead + Unpin>(rd: &mut Rd, max_frame: usize) -> std::io::Result<Option<(u16, Vec<u8>)>> {
    let mut h = [0u8; 8];
    loop {
        match rd.read(&mut h[..1]).await {
            Ok(0) => return Ok(None),
            Ok(_) => break,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    // Anything after the first byte must be there: a truncated 1..7 byte header is an error, not EOF.
    rd.read_exact(&mut h[1..]).await?;
    let size = u32::from_le_bytes(h[..4].try_into().unwrap()) as usize;
    let ty = u16::from_le_bytes(h[4..6].try_into().unwrap());
    if size > max_frame {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("frame of {size} bytes exceeds {max_frame}")));
    }
    let mut p = vec![0u8; size];
    rd.read_exact(&mut p).await?;
    Ok(Some((ty, p)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_submit_with_images_is_one_allocation() {
        let img = vec![7u8; 4 + 16 + 3 * crate::vision::IMAGE_DIM * 2];
        let s = Submit {
            req_id: 1,
            session_id: 2,
            base_session_id: 0,
            seed: 0,
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            max_new_tokens: 8,
            flags: FLAG_IMAGES,
            n_top_logprobs: 0,
            prefix_hint: 0,
            stop_ids: vec![1, 2],
            prompt: vec![5; 1000],
            images: Some(img.clone()),
            prediction: Vec::new(),
        };
        let b = Frame::Submit(s).encode();
        let want = 8 + SUBMIT_FIXED + 4 * 2 + 4 * 1000 + img.len();
        assert_eq!((b.len(), b.capacity()), (want, want), "sized once, not grown by doubling");
        assert_eq!(u32::from_le_bytes(b[..4].try_into().unwrap()) as usize, want - 8);
        assert!(b[want - img.len()..] == img[..], "the image part follows prompt[] unchanged");
    }

    /// The mock engine takes a SUBMIT's image part under the checks rank 0 applies (serve.cpp).
    #[test]
    fn image_part_roundtrip_and_checks() {
        use crate::vision::{Encoded, IMAGE_DIM, IMAGE_TOKEN_ID};
        let rows = vec![3u32, 4];
        let n = 7 * IMAGE_DIM * 2;
        let mut data = vec![0u8; 4 + 16 * 2 + n];
        data[4 + 16 * 2..].iter_mut().enumerate().for_each(|(i, b)| *b = (i % 251) as u8);
        let part = crate::vision::payload(&[1, 5], Encoded { rows, hashes: vec![11, 22], data, ms: 0.0 });
        let mut prompt = vec![0u32; 10];
        prompt[1..4].fill(IMAGE_TOKEN_ID);
        prompt[5..9].fill(IMAGE_TOKEN_ID);
        let s = Submit {
            req_id: 1,
            session_id: 2,
            base_session_id: 0,
            seed: 0,
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            max_new_tokens: 8,
            flags: FLAG_IMAGES,
            n_top_logprobs: 0,
            prefix_hint: 0,
            stop_ids: vec![1],
            prompt,
            images: Some(part.clone()),
            prediction: Vec::new(),
        };
        let b = Frame::Submit(s.clone()).encode();
        assert_eq!(Frame::decode(T_SUBMIT, &b[8..], |_| 0).unwrap(), Frame::Submit(s.clone()));
        assert_eq!(s.image_spans().unwrap(), vec![(1, 3, 11), (5, 4, 22)]);
        // what rank 0 refuses, the mock refuses: a row short, a row over, no images, a span out of range
        let with = |part: Vec<u8>| Frame::decode(T_SUBMIT, &Frame::Submit(Submit { images: Some(part), ..s.clone() }).encode()[8..], |_| 0);
        assert!(with(part[..part.len() - 2].to_vec()).is_err());
        assert!(with([part.clone(), vec![0, 0]].concat()).is_err());
        let mut none = part.clone();
        none[..4].copy_from_slice(&0u32.to_le_bytes());
        assert!(with(none).is_err());
        let mut short = part.clone();
        short[8..12].copy_from_slice(&2u32.to_le_bytes());
        assert!(with(short).is_err());
        // a text SUBMIT must not carry extra bytes, as before
        let mut text = Frame::Submit(Submit { flags: 0, images: None, ..s.clone() }).encode();
        text.extend_from_slice(&[0; 4]);
        assert!(Frame::decode(T_SUBMIT, &text[8..], |_| 0).is_err());
        // spans must sit on image placeholders of the prompt
        let mut off = s.clone();
        off.prompt[1] = 0;
        assert!(off.image_spans().is_err());
    }

    #[test]
    fn roundtrip_and_layout() {
        let s = Submit {
            req_id: 7,
            session_id: 9,
            base_session_id: 3,
            seed: 42,
            temperature: 0.5,
            top_p: 0.95,
            top_k: 20,
            max_new_tokens: 100,
            flags: FLAG_SEED | FLAG_KEEP,
            n_top_logprobs: 0,
            prefix_hint: 5,
            stop_ids: vec![1],
            prompt: vec![0, 10, 20],
            images: None,
            prediction: Vec::new(),
        };
        let b = Frame::Submit(s.clone()).encode();
        assert_eq!(b.len(), 8 + 72 + 4 + 12); // header, SubmitHeader, stop id, prompt
        assert_eq!(u32::from_le_bytes(b[8 + 64..8 + 68].try_into().unwrap()), 3); // n_prompt at offset 64
        assert_eq!(u32::from_le_bytes(b[8 + 68..8 + 72].try_into().unwrap()), 0); // reserved: no prediction
        assert_eq!(Frame::decode(T_SUBMIT, &b[8..], |_| 0).unwrap(), Frame::Submit(s.clone()));
        // copy drafts: a prediction rides after the prompt, its count in the reserved word; without the flag
        // the frame is the one of before, whatever the field holds
        let mut p = s.clone();
        p.prediction = vec![5, 6];
        assert_eq!(Frame::Submit(p.clone()).encode(), b);
        p.flags |= FLAG_PREDICTION;
        let bp = Frame::Submit(p.clone()).encode();
        assert_eq!(bp.len(), b.len() + 8);
        assert_eq!(u32::from_le_bytes(bp[8 + 68..8 + 72].try_into().unwrap()), 2);
        assert_eq!(Frame::decode(T_SUBMIT, &bp[8..], |_| 0).unwrap(), Frame::Submit(p));
        for prefilled_tokens in [0u32, 786432] {
            let d = Done {
                req_id: 1,
                reason: DoneReason::Length,
                prompt_tokens: 3,
                cached_tokens: 2,
                completion_tokens: 4,
                queue_us: 5,
                prefill_us: 6,
                decode_us: 7,
                prefilled_tokens,
                error: "x".into(),
            };
            let b = Frame::Done(d.clone()).encode();
            assert_eq!(b.len(), 8 + 56 + 1);
            assert_eq!(u32::from_le_bytes(b[8 + 52..8 + 56].try_into().unwrap()), prefilled_tokens);
            assert_eq!(Frame::decode(T_DONE, &b[8..], |_| 0).unwrap(), Frame::Done(d));
        }
        let t = Tokens { req_id: 2, ids: vec![5, 6], logprobs: Some(vec![-0.5, -1.0]), top: Some(vec![(5, -0.5), (6, -1.0)]) };
        let b = Frame::Tokens(t.clone()).encode();
        assert_eq!(Frame::decode(T_TOKENS, &b[8..], |_| 1).unwrap(), Frame::Tokens(t));
    }

    #[tokio::test]
    async fn read_frame_distinguishes_clean_eof_from_a_truncated_header() {
        let mut empty: &[u8] = &[];
        assert!(read_frame(&mut empty).await.unwrap().is_none(), "0 bytes is a clean EOF between frames");
        for n in 1..8usize {
            let bytes = vec![0u8; n];
            let mut s: &[u8] = &bytes;
            assert!(read_frame(&mut s).await.is_err(), "a {n}-byte header is truncated, not EOF");
        }
        let bytes = {
            let mut w = W::new(T_RELEASE);
            w.u64(7);
            w.try_finish().unwrap()
        };
        let mut s: &[u8] = &bytes;
        let (ty, p) = read_frame(&mut s).await.unwrap().unwrap();
        assert_eq!(Frame::decode(ty, &p, |_| 0).unwrap(), Frame::Release { session_id: 7 });
        assert!(read_frame(&mut s).await.unwrap().is_none());
    }

    #[test]
    fn images_are_encoded_only_with_flag_images() {
        let img = vec![9u8; 4 + 16 + 3 * crate::vision::IMAGE_DIM * 2];
        let s = Submit {
            req_id: 1,
            session_id: 2,
            base_session_id: 0,
            seed: 0,
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            max_new_tokens: 8,
            flags: 0,
            n_top_logprobs: 0,
            prefix_hint: 0,
            stop_ids: vec![1],
            prompt: vec![5; 4],
            images: Some(img),
            prediction: Vec::new(),
        };
        let without = Frame::Submit(s.clone()).encode();
        assert_eq!(without.len(), 8 + SUBMIT_FIXED + 4 + 16, "the image part is not written without FLAG_IMAGES");
        let decoded = Frame::decode(T_SUBMIT, &without[8..], |_| 0).unwrap();
        assert!(matches!(decoded, Frame::Submit(ref x) if x.images.is_none()));
        let with = Frame::Submit(Submit { flags: FLAG_IMAGES, ..s }).encode();
        assert!(with.len() > without.len());
    }

    #[test]
    fn done_reason_need_images_roundtrip() {
        assert_eq!(DoneReason::from_u32(5), DoneReason::NeedImages);
        let d = Done {
            req_id: 9,
            reason: DoneReason::NeedImages,
            prompt_tokens: 1,
            cached_tokens: 2,
            completion_tokens: 3,
            queue_us: 4,
            prefill_us: 5,
            decode_us: 6,
            prefilled_tokens: 7,
            error: String::new(),
        };
        let b = Frame::Done(d.clone()).encode();
        assert_eq!(u32::from_le_bytes(b[8 + 8..8 + 12].try_into().unwrap()), 5);
        assert_eq!(Frame::decode(T_DONE, &b[8..], |_| 0).unwrap(), Frame::Done(d));
    }

    fn sparse_submit(prompt: Vec<u32>, images: Vec<u8>, flags: u32) -> Submit {
        Submit {
            req_id: 1,
            session_id: 2,
            base_session_id: 0,
            seed: 0,
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            max_new_tokens: 8,
            flags,
            n_top_logprobs: 0,
            prefix_hint: 0,
            stop_ids: vec![1],
            prompt,
            images: Some(images),
            prediction: Vec::new(),
        }
    }

    #[test]
    fn sparse_image_part_roundtrip() {
        use crate::vision::{payload_sparse, IMAGE_DIM, IMAGE_TOKEN_ID};
        let starts = [1u32, 5];
        let rows = [3u32, 4];
        let hashes = [11u64, 22];
        let mut prompt = vec![0u32; 10];
        prompt[1..4].fill(IMAGE_TOKEN_ID);
        prompt[5..9].fill(IMAGE_TOKEN_ID);
        let flags = FLAG_IMAGES | FLAG_IMAGES_SPARSE;
        for (present, rb_len) in [
            (vec![false, false], 0usize),
            (vec![true, false], 3 * IMAGE_DIM * 2),
            (vec![true, true], 7 * IMAGE_DIM * 2),
        ] {
            let rb: Vec<u8> = (0..rb_len).map(|i| (i % 251) as u8).collect();
            let part = payload_sparse(&starts, &rows, &hashes, &present, &rb);
            let s = sparse_submit(prompt.clone(), part.clone(), flags);
            let b = Frame::Submit(s.clone()).encode();
            let got = Frame::decode(T_SUBMIT, &b[8..], |_| 0).unwrap();
            assert_eq!(got, Frame::Submit(s.clone()));
            assert_eq!(s.image_spans().unwrap(), vec![(1, 3, 11), (5, 4, 22)]);
            let Frame::Submit(decoded) = got else { unreachable!() };
            assert_eq!(decoded.images, Some(part));
        }
    }

    fn raw_sparse(n: usize, mask_lo: u64, mask_hi: u64, row_len: usize) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&(n as u32).to_le_bytes());
        for i in 0..n {
            v.extend_from_slice(&((i * 4) as u32).to_le_bytes());
            v.extend_from_slice(&3u32.to_le_bytes());
            v.extend_from_slice(&(i as u64).to_le_bytes());
        }
        v.extend_from_slice(&mask_lo.to_le_bytes());
        v.extend_from_slice(&mask_hi.to_le_bytes());
        v.extend_from_slice(&vec![0u8; row_len]);
        v
    }

    #[test]
    fn sparse_image_part_rejects_bad_masks_flags_and_lengths() {
        let flags = FLAG_IMAGES | FLAG_IMAGES_SPARSE;
        let dec = |s: Submit| Frame::decode(T_SUBMIT, &Frame::Submit(s).encode()[8..], |_| 0);
        // sparse without FLAG_IMAGES
        let mut s = sparse_submit(vec![0; 4], Vec::new(), FLAG_IMAGES_SPARSE);
        assert!(dec(s.clone()).unwrap_err().contains("FLAG_IMAGES_SPARSE"));
        // stray bits at n, 64 and 100
        s = sparse_submit(vec![0; 4], raw_sparse(1, 1 << 1, 0, 0), flags);
        assert!(dec(s).unwrap_err().contains("sparse image mask has bit 1"));
        s = sparse_submit(vec![0; 4], raw_sparse(64, 0, 1, 0), flags);
        assert!(dec(s).unwrap_err().contains("sparse image mask has bit 64"));
        s = sparse_submit(vec![0; 4], raw_sparse(100, 0, 1 << 36, 0), flags);
        assert!(dec(s).unwrap_err().contains("sparse image mask has bit 100"));
        // wrong row byte lengths for n=1, span 3 rows
        let want = 3 * crate::vision::IMAGE_DIM * 2;
        s = sparse_submit(vec![0; 4], raw_sparse(1, 1, 0, want - 2), flags);
        assert!(dec(s).unwrap_err().contains("sparse image rows do not match"));
        s = sparse_submit(vec![0; 4], raw_sparse(1, 1, 0, want + 2), flags);
        assert!(dec(s).unwrap_err().contains("sparse image rows do not match"));
        s = sparse_submit(vec![0; 4], raw_sparse(1, 0, 0, 2), flags);
        assert!(dec(s).unwrap_err().contains("sparse image rows do not match"));
        // valid 0-present and 1-present still decode
        assert!(dec(sparse_submit(vec![0; 4], raw_sparse(1, 0, 0, 0), flags)).is_ok());
        assert!(dec(sparse_submit(vec![0; 4], raw_sparse(1, 1, 0, want), flags)).is_ok());
    }
}
