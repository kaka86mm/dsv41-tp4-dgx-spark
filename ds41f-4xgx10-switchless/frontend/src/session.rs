//! Session matching for exact prefix reuse (docs/protocol.md, "Sessions and exact prefix reuse").
//!
//! Clients do not name their conversation, so a request is matched by text: the session whose text
//! (prompt plus generated output) shares the longest prefix with the new prompt. The shared part is
//! sent as that session's own token ids, which is what is in the engine's KV state; the rest is
//! tokenised on its own from a cut next to an added token, where tokenisation restarts anyway.
//!
//! The table outlives a stop (`save`, `load`; docs/engine.md, "Kept sessions"): the engine keeps its
//! sessions across a planned stop, and the table is what finds them again. It holds the conversations'
//! text, so its file is ours alone: mode 0600 in a directory of mode 0700, written whole or not at all.

use crate::tokenizer::Tokenizer;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Bytes of shared text below which a match is not worth a session (a BOS and a few tokens).
const MIN_SHARED: usize = 64;
/// A request continues a session in place when the shared text reaches this close to the end of
/// the session's prompt; the encoding may rewrite the tail of the prompt (`<think>` → `</think>`).
const PROMPT_SLACK: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageSpanKey {
    pub start: u32,
    pub rows: u32,
    pub hash: u64,
}

struct ImageSession {
    ids: Vec<u32>,
    spans: Vec<ImageSpanKey>,
    prompt_len: usize,
    busy: bool,
    last_used: u64,
    glp: bool,
}

const MAX_IMAGE_SESSIONS: usize = 64;

struct Session {
    text: String,
    ids: Vec<u32>,
    /// ends[i] = byte length of the text of ids[..=i]
    ends: Vec<usize>,
    prompt_len: usize,
    busy: bool,
    last_used: u64,
    /// Unix time of its last request: a saved table leaves out what is older than its limit.
    t_used: u64,
    /// Whether this session was computed with FLAG_GLP on: base and GLP sessions never share KV.
    glp: bool,
    /// V41_1214 template/control-token byte spans in `text`, when known.
    special_spans: Option<Vec<(usize, usize)>>,
}

pub struct Plan {
    pub session_id: u64,
    /// The session a new session may fork from (0 = none).
    pub base_session_id: u64,
    /// Leading ids taken from a session (the rest is tokenised).
    pub reused: usize,
    pub ids: Vec<u32>,
    /// For the log, counts only: the session whose text shares the most with the prompt (0: none
    /// shares any), the bytes it shares, and the ids its history has in common with `ids`.
    pub matched: u64,
    pub shared: usize,
    pub common: usize,
}

impl Plan {
    /// Where the request starts, for the log (no text, no ids): a continuation of a session, a
    /// fork of one (the engine starts from it if it holds it), or a new session that names none.
    pub fn describe(&self, prompt_bytes: usize) -> String {
        let of = format!("{} of {prompt_bytes} bytes, {} ids in common", self.shared, self.common);
        if self.base_session_id != 0 {
            format!("session {}, a fork of {}: it shares {of}", self.session_id, self.base_session_id)
        } else if self.matched == self.session_id {
            format!("session {} in place: it shares {of}", self.session_id)
        } else if self.matched != 0 {
            format!("session {}, new: the best match, session {}, shares {} bytes (under {MIN_SHARED})", self.session_id, self.matched, self.shared)
        } else {
            format!("session {}, new: no session shares a byte", self.session_id)
        }
    }
}

/// First phase of lock-free planning: the session slot is reserved, the caller encodes only the
/// suffix outside the table lock, then builds the final `Plan` with `encode_pending_suffix`.
pub struct PendingPlan {
    pub session_id: u64,
    pub base_session_id: u64,
    pub reused: usize,
    pub prefix_ids: Vec<u32>,
    pub suffix_byte: usize,
    pub matched: u64,
    pub shared: usize,
    pub common: usize,
    pub released: Vec<u64>,
}

/// Work done outside the table lock before committing a finished request.
pub struct PreparedFinish {
    pub text: String,
    pub ids: Vec<u32>,
    pub ends: Vec<usize>,
    pub prompt_len: usize,
    pub special_spans: Option<Vec<(usize, usize)>>,
}

impl PreparedFinish {
    fn shrink_to_fit(mut self) -> Self {
        self.text.shrink_to_fit();
        self.ids.shrink_to_fit();
        self.ends.shrink_to_fit();
        if let Some(sp) = &mut self.special_spans {
            sp.shrink_to_fit();
        }
        self
    }
}

pub struct SessionTable {
    sessions: HashMap<u64, Session>,
    img_sessions: HashMap<u64, ImageSession>,
    next_id: u64,
    clock: u64,
    max_sessions: usize,
    max_tokens: usize,
    /// Sum of `s.ids.len()` over `sessions`, maintained incrementally for eviction.
    total_tokens: usize,
}

fn common_image_prefix(a_ids: &[u32], a_spans: &[ImageSpanKey], b_ids: &[u32], b_spans: &[ImageSpanKey]) -> usize {
    let mut lim = a_ids.iter().zip(b_ids).take_while(|(x, y)| x == y).count();
    let (mut ia, mut ib) = (0usize, 0usize);
    while ia < a_spans.len() || ib < b_spans.len() {
        let sa = a_spans.get(ia);
        let sb = b_spans.get(ib);
        let next_start = match (sa, sb) {
            (Some(x), Some(y)) => x.start.min(y.start) as usize,
            (Some(x), None) => x.start as usize,
            (None, Some(y)) => y.start as usize,
            (None, None) => break,
        };
        if next_start >= lim {
            break;
        }
        match (sa, sb) {
            (Some(x), Some(y)) if x == y && (x.start as usize + x.rows as usize) <= lim => {
                ia += 1;
                ib += 1;
            }
            _ => {
                lim = lim.min(next_start);
                break;
            }
        }
    }
    lim
}

fn common_prefix(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0;
    while i + 64 <= n && a[i..i + 64] == b[i..i + 64] {
        i += 64;
    }
    while i < n && a[i] == b[i] {
        i += 1;
    }
    i
}

/// Whether spans are sorted by start and mutually disjoint (zero-length spans allowed).
fn is_sorted_disjoint(spans: &[(usize, usize)]) -> bool {
    spans.windows(2).all(|w| w[0].1 <= w[1].0 && w[0].0 <= w[0].1)
        && spans.last().map_or(true, |&(a, b)| a <= b)
}

/// `(inside, edge)` for a token-end byte offset `e`: whether `e` lies strictly inside a span,
/// or coincides with a span boundary. Exact equivalent of the linear scan for sorted disjoint
/// spans, in O(log n) via `partition_point`.
fn span_flags(spans: &[(usize, usize)], sorted_disjoint: bool, e: usize) -> (bool, bool) {
    if sorted_disjoint {
        let idx = spans.partition_point(|&(a, _)| a <= e);
        let mut inside = false;
        let mut edge = false;
        if idx > 0 {
            let (a, b) = spans[idx - 1];
            inside |= a < e && e < b;
            edge |= a == e || b == e;
        }
        if idx < spans.len() {
            let (a, b) = spans[idx];
            edge |= a == e || b == e;
        }
        (inside, edge)
    } else {
        (
            spans.iter().any(|&(a, b)| a < e && e < b),
            spans.iter().any(|&(a, b)| a == e || b == e),
        )
    }
}

/// Common byte prefix of two prompts, clamped so it never splits a UTF-8 character or a marked
/// control-token span, and stops at the first differing span start (so control tokens and literal
/// text of the same spelling can never be spliced together).
fn span_aware_common_prefix_from(mut n: usize, a: &str, a_spans: &[(usize, usize)], b: &str, b_spans: &[(usize, usize)]) -> usize {
    if n == 0 {
        return 0;
    }
    while n > 0 && !(a.is_char_boundary(n) && b.is_char_boundary(n)) {
        n -= 1;
    }
    for &(s, e) in a_spans.iter().chain(b_spans.iter()) {
        if s < n && n < e {
            n = s;
        }
    }
    let mut i = 0;
    while i < a_spans.len() || i < b_spans.len() {
        match (a_spans.get(i), b_spans.get(i)) {
            (Some(x), Some(y)) if x == y => i += 1,
            (Some(x), Some(y)) => {
                n = n.min(x.0.min(y.0));
                break;
            }
            (Some(x), None) => {
                n = n.min(x.0);
                break;
            }
            (None, Some(y)) => {
                n = n.min(y.0);
                break;
            }
            (None, None) => break,
        }
    }
    n
}

#[cfg(test)]
fn span_aware_common_prefix(a: &str, a_spans: &[(usize, usize)], b: &str, b_spans: &[(usize, usize)]) -> usize {
    span_aware_common_prefix_from(common_prefix(a.as_bytes(), b.as_bytes()), a, a_spans, b, b_spans)
}

/// Borrowed equivalent of `Tokenizer::encode_prompt` for a suffix starting at `offset` in the
/// original prompt, so a multi-MB suffix is not cloned into an owned `EncodedPrompt` first.
fn encode_prompt_borrowed(suffix: &str, spans: &[(usize, usize)], offset: usize, tok: &Tokenizer, threads: usize) -> Vec<u32> {
    const CHUNK: usize = 1 << 16;
    let mut out = Vec::with_capacity(suffix.len() / 3 + 16);
    let mut cache = crate::tokenizer::Cache::default();
    let mut cursor = 0usize;
    let start_idx = spans.partition_point(|&(start, _)| start < offset);
    for &(start, end) in &spans[start_idx..] {
        let (start, end) = (start - offset, end - offset);
        if start > cursor {
            let slice = &suffix[cursor..start];
            if slice.len() >= 2 * CHUNK && threads > 1 {
                out.extend(tok.encode_plain_parallel(slice, threads));
            } else {
                tok.encode_plain_with(slice, &mut cache, &mut out);
            }
        }
        let part = &suffix[start..end];
        if let Some(id) = tok.token_id(part) {
            out.push(id);
        } else {
            tok.encode_plain_with(part, &mut cache, &mut out);
        }
        cursor = end;
    }
    if cursor < suffix.len() {
        let slice = &suffix[cursor..];
        if slice.len() >= 2 * CHUNK && threads > 1 {
            out.extend(tok.encode_plain_parallel(slice, threads));
        } else {
            tok.encode_plain_with(slice, &mut cache, &mut out);
        }
    }
    out
}

fn unix_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

const TABLE_MAGIC: &[u8; 8] = b"DSFT0002";
/// Earlier table version without the per-session `glp` flag: its sessions load as base (glp = false).
const TABLE_MAGIC_V1: &[u8; 8] = b"DSFT0001";

fn fnv(b: &[u8]) -> u64 {
    b.iter().fold(1469598103934665603u64, |h, &x| (h ^ x as u64).wrapping_mul(1099511628211))
}

/// The directory is ours and nobody else's (made 0700 if it was ours but open to others).
fn private_dir(dir: &Path) -> Result<(), String> {
    let me = std::fs::metadata("/proc/self").map_err(|e| format!("/proc/self: {e}"))?.uid();
    let m = std::fs::symlink_metadata(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    if !m.is_dir() || m.uid() != me {
        return Err(format!("{} is not a directory of ours", dir.display()));
    }
    let abs = std::fs::canonicalize(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    if abs.ancestors().any(|a| a.join(".git").exists()) {
        return Err(format!("{} is in a git tree, where no conversation goes", dir.display()));
    }
    if m.mode() & 0o077 != 0 {
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700)).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    Ok(())
}

struct Bytes<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Bytes<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.b.len() - self.at < n {
            return Err("cut short".into());
        }
        self.at += n;
        Ok(&self.b[self.at - n..self.at])
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

impl SessionTable {
    /// Holds up to `max_sessions` sessions and `max_tokens` ids in total. Ids start from the clock,
    /// so that a table begun afresh never reuses an earlier one's ids, whose sessions the engine may
    /// still keep.
    pub fn new(max_sessions: usize, max_tokens: usize) -> Self {
        SessionTable {
            sessions: HashMap::new(),
            img_sessions: HashMap::new(),
            next_id: (unix_now() << 20).max(1),
            clock: 0,
            max_sessions,
            max_tokens,
            total_tokens: 0,
        }
    }

    /// The table for the next start: the sessions not in a request and used within `max_age_s`,
    /// written to `path` under a temporary name (mode 0600), synced and renamed into place. The
    /// directory must be ours alone. Returns how many sessions it holds.
    pub fn save(&self, path: &Path, max_age_s: u64) -> Result<usize, String> {
        let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
        private_dir(dir)?;
        let now = unix_now();
        let (mut body, mut n) = (Vec::new(), 0u64);
        for (&id, s) in &self.sessions {
            if s.busy || now.saturating_sub(s.t_used) > max_age_s {
                continue;
            }
            n += 1;
            for v in [id, s.last_used, s.t_used, s.prompt_len as u64, s.text.len() as u64, s.glp as u64] {
                body.extend(v.to_le_bytes());
            }
            body.extend(s.text.as_bytes());
            body.extend((s.ids.len() as u64).to_le_bytes());
            for &x in &s.ids {
                body.extend(x.to_le_bytes());
            }
        }
        let mut f = TABLE_MAGIC.to_vec();
        for v in [now, self.next_id, self.clock, n, body.len() as u64, fnv(&body)] {
            f.extend(v.to_le_bytes());
        }
        f.extend(body);
        let tmp = PathBuf::from(format!("{}.new", path.display()));
        let _ = std::fs::remove_file(&tmp);
        let write = || -> std::io::Result<()> {
            let mut o = std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&tmp)?;
            o.write_all(&f)?;
            o.sync_all()?;
            drop(o);
            std::fs::rename(&tmp, path)?;
            std::fs::File::open(dir)?.sync_all()?;
            Ok(())
        };
        write().map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            format!("{}: {e}", path.display())
        })?;
        Ok(n as usize)
    }

    /// The table an earlier run saved at `path`, when the file is whole, ours alone (mode 0600, in a
    /// directory of ours) and at most `max_age_s` old. The file goes once read: a crash from then on
    /// starts afresh. Sessions not used within `max_age_s`, or whose ids do not spell their text with
    /// this tokenizer, are left out. Err holds the reason ("" when there is no file).
    pub fn load(&mut self, path: &Path, tok: &Tokenizer, max_age_s: u64) -> Result<usize, String> {
        if let Err(e) = std::fs::symlink_metadata(path) {
            return Err(if e.kind() == std::io::ErrorKind::NotFound { String::new() } else { format!("{}: {e}", path.display()) });
        }
        let r = self.load_file(path, tok, max_age_s);
        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_file(format!("{}.new", path.display()));
        r
    }

    fn load_file(&mut self, path: &Path, tok: &Tokenizer, max_age_s: u64) -> Result<usize, String> {
        const MAX_TABLE_BYTES: u64 = 512 * 1024 * 1024;
        let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
        private_dir(dir)?;
        let me = std::fs::metadata("/proc/self").map_err(|e| e.to_string())?.uid();
        let sm = std::fs::symlink_metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if !sm.file_type().is_file() || sm.len() > MAX_TABLE_BYTES {
            return Err(format!("{} is not a regular file within the table size limit", path.display()));
        }
        let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let m = file.metadata().map_err(|e| e.to_string())?;
        if !m.is_file() || m.uid() != me || m.mode() & 0o777 != 0o600 {
            return Err(format!("{} is not a file of ours of mode 0600", path.display()));
        }
        let mut f = Vec::new();
        file.take(MAX_TABLE_BYTES + 1).read_to_end(&mut f).map_err(|e| e.to_string())?;
        if f.len() as u64 > MAX_TABLE_BYTES {
            return Err("saved table is too large".into());
        }
        if f.len() < 56 {
            return Err("not a saved table".into());
        }
        let old_format = if &f[..8] == TABLE_MAGIC {
            false
        } else if &f[..8] == TABLE_MAGIC_V1 {
            true
        } else {
            return Err("not a saved table".into());
        };
        let mut h = Bytes { b: &f[8..56], at: 0 };
        let (written, next_id, clock, n, body_len, hash) = (h.u64()?, h.u64()?, h.u64()?, h.u64()?, h.u64()?, h.u64()?);
        let now = unix_now();
        if now.saturating_sub(written) > max_age_s {
            return Err(format!("saved {} s ago", now.saturating_sub(written)));
        }
        let body = &f[56..];
        if body.len() as u64 != body_len || fnv(body) != hash {
            return Err("incomplete or damaged".into());
        }
        let mut r = Bytes { b: body, at: 0 };
        let mut got = HashMap::new();
        for _ in 0..n {
            let (id, last_used, t_used, prompt_len, text_len) = (r.u64()?, r.u64()?, r.u64()?, r.u64()? as usize, r.u64()? as usize);
            let glp = if old_format { false } else { r.u64()? != 0 };
            let text = r.take(text_len)?;
            let n_ids = r.u64()? as usize;
            let raw = r.take(n_ids.checked_mul(4).ok_or("a bad count")?)?;
            let ids: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let Ok(text) = std::str::from_utf8(text) else { continue };
            let vocab = tok.vocab_size() as u32;
            if id == 0 || now.saturating_sub(t_used) > max_age_s || prompt_len > text.len() || ids.iter().any(|&x| x >= vocab) {
                continue;
            }
            let mut ends = Vec::with_capacity(ids.len());
            let mut special_spans = Vec::new();
            let mut at = 0;
            for &x in &ids {
                let len = tok.token_bytes(x).len();
                if tok.is_added(x) && len > 0 {
                    special_spans.push((at, at + len));
                }
                at += len;
                ends.push(at);
            }
            if at != text.len() || tok.decode_bytes(&ids) != text.as_bytes() {
                continue; // another tokenizer's ids
            }
            got.insert(id, Session {
                text: text.to_string(),
                ids,
                ends,
                prompt_len,
                busy: false,
                last_used,
                t_used,
                glp,
                special_spans: Some(special_spans),
            });
        }
        if r.at != body.len() {
            return Err("a bad body".into());
        }
        self.next_id = self.next_id.max(next_id).max(got.keys().max().map_or(0, |m| m.saturating_add(1)));
        self.clock = self.clock.max(clock);
        self.sessions = got;
        self.total_tokens = self.sessions.values().map(|s| s.ids.len()).sum();
        let _ = self.evict(0, 0);
        Ok(self.sessions.len())
    }

    fn new_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    /// Choose the session and the token ids for a prompt. The chosen session is busy until
    /// `finish` or `abandon`. Returns the plan and the sessions to RELEASE on the engine.
    pub fn plan(&mut self, text: &str, tok: &Tokenizer, threads: usize, glp: bool) -> (Plan, Vec<u64>) {
        self.clock += 1;
        let tb = text.as_bytes();
        let mut top: Option<(u64, usize, bool, u64)> = None;
        for (&id, s) in &self.sessions {
            if s.glp != glp {
                continue;
            }
            let sb = s.text.as_bytes();
            if sb.is_empty() || tb.is_empty() || sb[0] != tb[0] {
                continue;
            }
            if let Some((bid, bn, bip, blu)) = top {
                if sb.len() < bn || tb.len() < bn {
                    continue;
                }
                if sb[bn - 1] != tb[bn - 1] {
                    continue;
                }
                let can_exceed_bn = sb.len() > bn && tb.len() > bn && sb[bn] == tb[bn];
                if !can_exceed_bn {
                    let ip_at_bn = !s.busy && bn + PROMPT_SLACK >= s.prompt_len;
                    if (bn, ip_at_bn, s.last_used, id) <= (bn, bip, blu, bid) {
                        continue;
                    }
                }
            }
            let n = common_prefix(tb, sb);
            if n == 0 {
                continue;
            }
            if let Some((_, bn, _, _)) = top {
                if n < bn {
                    continue;
                }
            }
            let in_place = !s.busy && n + PROMPT_SLACK >= s.prompt_len;
            if top.map_or(true, |(bid, bn, bip, blu)| (n, in_place, s.last_used, id) > (bn, bip, blu, bid)) {
                top = Some((id, n, in_place, s.last_used));
            }
        }
        let best = top.filter(|&(_, n, _, _)| n >= MIN_SHARED);
        let (mut plan, cut) = match best {
            None => (Plan { session_id: self.new_id(), base_session_id: 0, reused: 0, ids: Vec::new(), matched: 0, shared: 0, common: 0 }, 0),
            Some((sid, mut shared, _, _)) => {
                while !text.is_char_boundary(shared) {
                    shared -= 1;
                }
                let s = &self.sessions[&sid];
                // The last cut point within the shared text that is a token boundary of the session
                // and an edge of an added token in the new text.
                let mut cut = (0, 0); // (byte position, ids before it)
                for (a, e) in tok.added_spans(text) {
                    if a > shared {
                        break;
                    }
                    for p in [a, e] {
                        if p <= shared && p > cut.0 {
                            if let Ok(k) = s.ends.binary_search(&p) {
                                cut = (p, k + 1);
                            }
                        }
                    }
                }
                let ids = s.ids[..cut.1].to_vec();
                let in_place = !s.busy && shared + PROMPT_SLACK >= s.prompt_len;
                let plan = if in_place {
                    Plan { session_id: sid, base_session_id: 0, reused: cut.1, ids, matched: 0, shared: 0, common: 0 }
                } else {
                    Plan { session_id: self.new_id(), base_session_id: sid, reused: cut.1, ids, matched: 0, shared: 0, common: 0 }
                };
                (plan, cut.0)
            }
        };
        plan.ids.extend(tok.encode_parallel(&text[cut..], threads));
        if let Some((sid, n, _, _)) = top {
            plan.matched = sid;
            plan.shared = n;
            let s = &self.sessions[&sid].ids;
            plan.common = s.iter().zip(&plan.ids).take_while(|(a, b)| a == b).count();
        }
        let clock = self.clock;
        if plan.base_session_id != 0 {
            if let Some(base) = self.sessions.get_mut(&plan.base_session_id) {
                base.last_used = clock;
            }
        }
        let s = self.sessions.entry(plan.session_id).or_insert_with(|| Session {
            text: String::new(),
            ids: Vec::new(),
            ends: Vec::new(),
            prompt_len: 0,
            busy: false,
            last_used: clock,
            t_used: 0,
            glp,
            special_spans: None,
        });
        s.busy = true;
        s.last_used = clock;
        s.t_used = unix_now();
        let released = self.evict(plan.session_id, plan.base_session_id);
        (plan, released)
    }

    /// Choose the session for already-tokenized prompt IDs (used by `Encoding::V41_1214`, where
    /// template control tokens and literal text of the same spelling have different token IDs).
    /// Matches sessions by longest shared token-ID prefix so control vs. plain tokens never collide.
    pub fn plan_ids(&mut self, ids: Vec<u32>, glp: bool) -> (Plan, Vec<u64>) {
        self.clock += 1;
        let mut top: Option<(u64, usize, usize, bool, u64)> = None;
        for (&id, s) in &self.sessions {
            if s.glp != glp {
                continue;
            }
            let common = s.ids.iter().zip(&ids).take_while(|(a, b)| a == b).count();
            if common == 0 {
                continue;
            }
            let shared_bytes = s.ends.get(common - 1).copied().unwrap_or(0);
            let in_place = !s.busy && shared_bytes + PROMPT_SLACK >= s.prompt_len;
            let key = (common, in_place, s.last_used, id);
            if top.map_or(true, |(bid, bcommon, _, bip, blu)| key > (bcommon, bip, blu, bid)) {
                top = Some((id, common, shared_bytes, in_place, s.last_used));
            }
        }
        let best = top.filter(|&(_, _, shared_bytes, _, _)| shared_bytes >= MIN_SHARED);
        let mut plan = match best {
            None => Plan { session_id: self.new_id(), base_session_id: 0, reused: 0, ids, matched: 0, shared: 0, common: 0 },
            Some((sid, common, _, in_place, _)) => {
                if in_place {
                    Plan { session_id: sid, base_session_id: 0, reused: common, ids, matched: 0, shared: 0, common: 0 }
                } else {
                    Plan { session_id: self.new_id(), base_session_id: sid, reused: common, ids, matched: 0, shared: 0, common: 0 }
                }
            }
        };
        if let Some((sid, common, shared_bytes, _, _)) = top {
            plan.matched = sid;
            plan.shared = shared_bytes;
            plan.common = common;
        }
        let clock = self.clock;
        if plan.base_session_id != 0 {
            if let Some(base) = self.sessions.get_mut(&plan.base_session_id) {
                base.last_used = clock;
            }
        }
        let s = self.sessions.entry(plan.session_id).or_insert_with(|| Session {
            text: String::new(),
            ids: Vec::new(),
            ends: Vec::new(),
            prompt_len: 0,
            busy: false,
            last_used: clock,
            t_used: 0,
            glp,
            special_spans: None,
        });
        s.busy = true;
        s.last_used = clock;
        s.t_used = unix_now();
        let released = self.evict(plan.session_id, plan.base_session_id);
        (plan, released)
    }

    /// First phase of lock-free planning: choose and reserve the session under the lock, returning
    /// only the prefix already in the engine's KV state. The caller tokenises the suffix outside the
    /// lock and runs `encode_pending_suffix`.
    pub fn plan_begin(
        &mut self,
        text: &str,
        special_spans: Option<&[(usize, usize)]>,
        tok: &Tokenizer,
        glp: bool,
    ) -> PendingPlan {
        self.clock += 1;
        let tb = text.as_bytes();
        let mut top: Option<(u64, usize, bool, u64)> = None;
        let mut incoming_added: Option<Vec<(usize, usize)>> = None;
        for (&id, s) in &self.sessions {
            if s.glp != glp {
                continue;
            }
            let sb = s.text.as_bytes();
            if sb.is_empty() || tb.is_empty() || sb[0] != tb[0] {
                continue;
            }
            if let Some((bid, bn, bip, blu)) = top {
                if sb.len() < bn || tb.len() < bn {
                    continue;
                }
                if sb[bn - 1] != tb[bn - 1] {
                    continue;
                }
                let can_exceed_bn = sb.len() > bn && tb.len() > bn && sb[bn] == tb[bn];
                if !can_exceed_bn {
                    let ip_at_bn = !s.busy && bn + PROMPT_SLACK >= s.prompt_len;
                    if (bn, ip_at_bn, s.last_used, id) <= (bn, bip, blu, bid) {
                        continue;
                    }
                }
            }
            let raw_cp = common_prefix(tb, sb);
            if raw_cp == 0 {
                continue;
            }
            if let Some((_, bn, _, _)) = top {
                if raw_cp < bn {
                    continue;
                }
            }
            let n = if special_spans.is_none() && s.special_spans.is_none() {
                raw_cp
            } else {
                let inc_sp: &[(usize, usize)] = match special_spans {
                    Some(sp) => sp,
                    None => incoming_added.get_or_insert_with(|| tok.added_spans(text)).as_slice(),
                };
                let owned_sess;
                let sess_sp: &[(usize, usize)] = match s.special_spans.as_deref() {
                    Some(sp) => sp,
                    None => {
                        owned_sess = tok.added_spans(&s.text);
                        &owned_sess
                    }
                };
                span_aware_common_prefix_from(raw_cp, text, inc_sp, &s.text, sess_sp)
            };
            if n == 0 {
                continue;
            }
            let in_place = !s.busy && n + PROMPT_SLACK >= s.prompt_len;
            if top.map_or(true, |(bid, bn, bip, blu)| (n, in_place, s.last_used, id) > (bn, bip, blu, bid)) {
                top = Some((id, n, in_place, s.last_used));
            }
        }
        let best = top.filter(|&(_, n, _, _)| n >= MIN_SHARED);
        let (session_id, base_session_id, reused, prefix_ids, suffix_byte, matched, shared, common) = match best {
            None => {
                let (matched, shared) = top.map_or((0, 0), |(sid, n, _, _)| (sid, n));
                (self.new_id(), 0, 0, Vec::new(), 0, matched, shared, 0)
            }
            Some((sid, n, _, _)) => {
                let s = &self.sessions[&sid];
                let (k, suffix_byte, shared_eff) = if let Some(spans) = special_spans {
                    let owned_sess;
                    let sess_spans: &[(usize, usize)] = match s.special_spans.as_deref() {
                        Some(sp) => sp,
                        None => {
                            owned_sess = tok.added_spans(&s.text);
                            &owned_sess
                        }
                    };
                    let inc_sorted = is_sorted_disjoint(spans);
                    let sess_sorted = is_sorted_disjoint(sess_spans);
                    let mut k = s.ends.partition_point(|&e| e <= n);
                    while k > 0 {
                        let e = s.ends[k - 1];
                        let (in_inc, edge_inc) = span_flags(spans, inc_sorted, e);
                        let (in_sess, edge_sess) = span_flags(sess_spans, sess_sorted, e);
                        let inside = in_inc || in_sess;
                        let span_edge = edge_inc || edge_sess;
                        let newline_boundary = e > 0
                            && e < text.len()
                            && text.as_bytes()[e - 1] == b'\n'
                            && text.as_bytes()[e].is_ascii()
                            && !text.as_bytes()[e].is_ascii_whitespace();
                        let safe = !inside
                            && s.text.is_char_boundary(e)
                            && text.is_char_boundary(e)
                            && (e == text.len() || span_edge || newline_boundary);
                        if safe {
                            break;
                        }
                        k -= 1;
                    }
                    let suffix_byte = if k == 0 { 0 } else { s.ends[k - 1] };
                    (k, suffix_byte, n)
                } else {
                    let mut shared = n;
                    while shared > 0 && !text.is_char_boundary(shared) {
                        shared -= 1;
                    }
                    let mut cut = (0usize, 0usize);
                    let sess_spans = s.special_spans.as_deref().unwrap_or(&[]);
                    let sess_sorted = is_sorted_disjoint(sess_spans);
                    for (a, e) in tok.added_spans(text) {
                        if a > shared {
                            break;
                        }
                        for p in [a, e] {
                            if p <= shared
                                && p > cut.0
                                && !span_flags(sess_spans, sess_sorted, p).0
                            {
                                if let Ok(k) = s.ends.binary_search(&p) {
                                    cut = (p, k + 1);
                                }
                            }
                        }
                    }
                    (cut.1, cut.0, shared)
                };
                let in_place = !s.busy && shared_eff + PROMPT_SLACK >= s.prompt_len;
                let prefix_ids = s.ids[..k].to_vec();
                let (session_id, base_session_id) = if in_place { (sid, 0) } else { (self.new_id(), sid) };
                (session_id, base_session_id, k, prefix_ids, suffix_byte, sid, n, k)
            }
        };
        let clock = self.clock;
        if base_session_id != 0 {
            if let Some(base) = self.sessions.get_mut(&base_session_id) {
                base.last_used = clock;
            }
        }
        let s = self.sessions.entry(session_id).or_insert_with(|| Session {
            text: String::new(),
            ids: Vec::new(),
            ends: Vec::new(),
            prompt_len: 0,
            busy: false,
            last_used: clock,
            t_used: 0,
            glp,
            special_spans: None,
        });
        s.busy = true;
        s.last_used = clock;
        s.t_used = unix_now();
        let released = self.evict(session_id, base_session_id);
        PendingPlan {
            session_id,
            base_session_id,
            reused,
            prefix_ids,
            suffix_byte,
            matched,
            shared,
            common,
            released,
        }
    }

    /// The request failed before producing anything. Remove a brand-new empty placeholder; keep an
    /// existing session reused in place (its KV state is still valid). Returns true if removed.
    pub fn cancel_plan(&mut self, session_id: u64) -> bool {
        let placeholder = self.sessions.get(&session_id).map_or(false, |s| s.ids.is_empty() && s.text.is_empty());
        if placeholder {
            if let Some(s) = self.sessions.remove(&session_id) {
                self.total_tokens = self.total_tokens.saturating_sub(s.ids.len());
            }
            return true;
        }
        if let Some(s) = self.sessions.get_mut(&session_id) {
            s.busy = false;
        }
        false
    }

    /// Drop every image session: on an engine restart rank 0 discards all of them, so their ids no
    /// longer name any KV state and a fork or reuse would be refused.
    pub fn clear_images(&mut self) {
        self.img_sessions.clear();
    }

    pub fn cancel_plan_images(&mut self, session_id: u64) -> bool {
        let placeholder = self
            .img_sessions
            .get(&session_id)
            .map_or(false, |s| s.ids.is_empty() && s.spans.is_empty());
        if placeholder {
            self.img_sessions.remove(&session_id);
            return true;
        }
        if let Some(s) = self.img_sessions.get_mut(&session_id) {
            s.busy = false;
        }
        false
    }

    /// Whether the session already holds prompt state (not a brand-new placeholder).
    pub(crate) fn is_existing(&self, session_id: u64, is_images: bool) -> bool {
        if is_images {
            self.img_sessions.get(&session_id).is_some_and(|s| !s.ids.is_empty() || !s.spans.is_empty())
        } else {
            self.sessions.get(&session_id).is_some_and(|s| !s.ids.is_empty() || !s.text.is_empty())
        }
    }

    /// Record what the session holds after a request: the prompt and the generated ids.
    /// Returns any idle sessions evicted to stay within `max_sessions` / `max_tokens`.
    pub fn finish(&mut self, session_id: u64, prompt_text: &str, prompt_ids: &[u32], generated: &[u32], tok: &Tokenizer) -> Vec<u64> {
        let pf = Self::prepare_finish(prompt_text, prompt_ids, generated, None, tok);
        self.commit_finish(session_id, pf)
    }

    /// Build what the session will hold outside the table lock.
    pub fn prepare_finish(
        prompt_text: &str,
        prompt_ids: &[u32],
        generated: &[u32],
        mut special_spans: Option<Vec<(usize, usize)>>,
        tok: &Tokenizer,
    ) -> PreparedFinish {
        let gen_bytes = tok.decode_bytes(generated);
        let mut text = prompt_text.to_string();
        let mut ids = prompt_ids.to_vec();
        // Generated text that is not valid UTF-8 cannot come back verbatim; keep the prompt only.
        if let Ok(g) = std::str::from_utf8(&gen_bytes) {
            if let Some(spans) = special_spans.as_mut() {
                let mut at = text.len();
                for &id in generated {
                    let len = tok.token_bytes(id).len();
                    if tok.is_added(id) && len > 0 {
                        spans.push((at, at + len));
                    }
                    at += len;
                }
            }
            text.push_str(g);
            ids.extend_from_slice(generated);
        }
        let mut ends = Vec::with_capacity(ids.len());
        let mut at = 0;
        for &id in &ids {
            at += tok.token_bytes(id).len();
            ends.push(at);
        }
        if at != text.len() {
            // Lossy raw token-id prompts (e.g. non-UTF-8 completions input): keep the ids only, so
            // text-based matching skips it safely instead of panicking.
            return PreparedFinish { text: String::new(), ids, ends: Vec::new(), prompt_len: 0, special_spans: None }
                .shrink_to_fit();
        }
        PreparedFinish { text, ids, ends, prompt_len: prompt_text.len(), special_spans }.shrink_to_fit()
    }

    /// Build a partial prefix finish for a request cancelled mid-prefill: keep the longest
    /// whole-token prefix of `prompt_ids[..prefilled]` that spells an exact UTF-8 prefix of
    /// `prompt_text` and does not cut through a special span. Returns None when no safe prefix exists.
    pub fn prepare_partial_finish(
        prompt_text: &str,
        prompt_ids: &[u32],
        prefilled: usize,
        special_spans: Option<Vec<(usize, usize)>>,
        tok: &Tokenizer,
    ) -> Option<PreparedFinish> {
        let k_orig = prefilled.min(prompt_ids.len());
        if k_orig == 0 {
            return None;
        }
        let mut full_ends = Vec::with_capacity(k_orig);
        let mut at = 0usize;
        for &id in &prompt_ids[..k_orig] {
            at += tok.token_bytes(id).len();
            full_ends.push(at);
        }
        if prompt_text.is_empty() {
            return Some(
                PreparedFinish {
                    text: String::new(),
                    ids: prompt_ids[..k_orig].to_vec(),
                    ends: full_ends,
                    prompt_len: 0,
                    special_spans: None,
                }
                .shrink_to_fit(),
            );
        }
        let mut k = k_orig;
        let mut ends = full_ends.clone();
        let mut byte_end = ends[k - 1];
        while k > 0 {
            byte_end = ends[k - 1];
            if byte_end <= prompt_text.len()
                && prompt_text.is_char_boundary(byte_end)
                && !special_spans.as_deref().unwrap_or(&[]).iter().any(|&(s, e)| s < byte_end && byte_end < e)
            {
                break;
            }
            k -= 1;
        }
        if k > 0
            && byte_end > 0
            && tok.decode_bytes(&prompt_ids[..k]).as_slice() == &prompt_text.as_bytes()[..byte_end]
        {
            ends.truncate(k);
            let text = prompt_text[..byte_end].to_string();
            let special_spans = special_spans.map(|v| v.into_iter().filter(|&(_, e)| e <= byte_end).collect());
            return Some(
                PreparedFinish { text, ids: prompt_ids[..k].to_vec(), ends, prompt_len: byte_end, special_spans }
                    .shrink_to_fit(),
            );
        }
        // Lossy raw token-id prompt (e.g. non-UTF-8 bytes in /v1/completions): the decoded bytes
        // never equal `prompt_text` verbatim, but keeping the ids with non-zero `ends` lets
        // `plan_ids` reuse the partial session safely (text-based matching skips it).
        if String::from_utf8_lossy(&tok.decode_bytes(prompt_ids)) == prompt_text {
            return Some(
                PreparedFinish {
                    text: String::new(),
                    ids: prompt_ids[..k_orig].to_vec(),
                    ends: full_ends,
                    prompt_len: 0,
                    special_spans: None,
                }
                .shrink_to_fit(),
            );
        }
        None
    }

    /// Commit a prepared finish and return any idle sessions evicted to respect `max_tokens` /
    /// `max_sessions`.
    pub fn commit_finish(&mut self, session_id: u64, pf: PreparedFinish) -> Vec<u64> {
        let Some(s) = self.sessions.get_mut(&session_id) else { return Vec::new() };
        let old = s.ids.len();
        let new = pf.ids.len();
        s.text = pf.text;
        s.ids = pf.ids;
        s.ends = pf.ends;
        s.prompt_len = pf.prompt_len;
        s.special_spans = pf.special_spans;
        s.busy = false;
        self.total_tokens = self.total_tokens.saturating_sub(old).saturating_add(new);
        self.evict(session_id, 0)
    }

    /// Encode only the suffix outside the table lock and assemble the final `Plan`.
    pub fn encode_pending_suffix(
        pending: PendingPlan,
        text: &str,
        special_spans: Option<&[(usize, usize)]>,
        tok: &Tokenizer,
        threads: usize,
    ) -> (Plan, Vec<u64>) {
        let suffix = &text[pending.suffix_byte..];
        let suffix_ids = match special_spans {
            Some(spans) => encode_prompt_borrowed(suffix, spans, pending.suffix_byte, tok, threads),
            None => tok.encode_parallel(suffix, threads),
        };
        let mut ids = pending.prefix_ids;
        ids.extend(suffix_ids);
        let plan = Plan {
            session_id: pending.session_id,
            base_session_id: pending.base_session_id,
            reused: pending.reused,
            ids,
            matched: pending.matched,
            shared: pending.shared,
            common: pending.common,
        };
        (plan, pending.released)
    }

    /// Match a multimodal request against prior image sessions by exact token-id AND image-span
    /// (start, rows, sha256) prefix so multi-turn conversations with images reuse the engine's KV
    /// cache instead of cold-prefilling every turn.
    pub fn plan_images(&mut self, ids: Vec<u32>, spans: &[ImageSpanKey], glp: bool) -> (Plan, Vec<u64>) {
        self.clock += 1;
        let mut best: Option<(u64, usize, bool, u64)> = None;
        for (&id, s) in &self.img_sessions {
            if s.glp != glp {
                continue;
            }
            let n = common_image_prefix(&s.ids, &s.spans, &ids, spans);
            if n == 0 {
                continue;
            }
            let in_place = !s.busy && n + PROMPT_SLACK >= s.prompt_len;
            if best.map_or(true, |(bid, bn, bip, blu)| (n, in_place, s.last_used, id) > (bn, bip, blu, bid)) {
                best = Some((id, n, in_place, s.last_used));
            }
        }
        let matched = best.filter(|&(_, n, _, _)| n >= MIN_SHARED);
        let plan = match matched {
            None => {
                let (matched_id, shared) = best.map_or((0, 0), |(id, n, _, _)| (id, n));
                Plan {
                    session_id: self.new_id(),
                    base_session_id: 0,
                    reused: 0,
                    ids,
                    matched: matched_id,
                    shared,
                    common: shared,
                }
            }
            Some((sid, common, _, _)) => {
                let s = &self.img_sessions[&sid];
                let in_place = !s.busy && common + PROMPT_SLACK >= s.prompt_len;
                let (session_id, base_session_id) = if in_place { (sid, 0) } else { (self.new_id(), sid) };
                Plan { session_id, base_session_id, reused: common, ids, matched: sid, shared: common, common }
            }
        };
        let clock = self.clock;
        if plan.base_session_id != 0 {
            if let Some(base) = self.img_sessions.get_mut(&plan.base_session_id) {
                base.last_used = clock;
            }
        }
        let entry = self.img_sessions.entry(plan.session_id).or_insert_with(|| ImageSession {
            ids: Vec::new(),
            spans: Vec::new(),
            prompt_len: 0,
            busy: false,
            last_used: clock,
            glp,
        });
        entry.busy = true;
        entry.last_used = clock;
        let released = self.evict_images(plan.session_id, plan.base_session_id);
        (plan, released)
    }

    pub fn finish_images(&mut self, session_id: u64, prompt_ids: &[u32], spans: &[ImageSpanKey], generated: &[u32]) {
        let Some(s) = self.img_sessions.get_mut(&session_id) else { return };
        let mut ids = Vec::with_capacity(prompt_ids.len() + generated.len());
        ids.extend_from_slice(prompt_ids);
        ids.extend_from_slice(generated);
        s.ids = ids;
        s.spans = spans.to_vec();
        s.prompt_len = prompt_ids.len();
        s.busy = false;
    }

    /// Keep the longest whole-image prefix of a request cancelled mid-prefill: a split image span
    /// is never retained. Returns the number of prompt ids kept (0 when nothing can be kept).
    /// Returning 0 leaves `s.busy == true`; callers must follow with `cancel_plan_images`.
    pub fn finish_images_partial(
        &mut self,
        session_id: u64,
        prompt_ids: &[u32],
        spans: &[ImageSpanKey],
        prefilled: usize,
    ) -> usize {
        if !self.img_sessions.contains_key(&session_id) {
            return 0;
        }
        let mut k = prefilled.min(prompt_ids.len());
        loop {
            let mut changed = false;
            for sp in spans {
                let start = sp.start as usize;
                let end = start.saturating_add(sp.rows as usize);
                if start < k && k < end {
                    k = start;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        if k == 0 {
            return 0;
        }
        let kept_spans: Vec<ImageSpanKey> = spans
            .iter()
            .copied()
            .filter(|sp| (sp.start as usize).saturating_add(sp.rows as usize) <= k)
            .collect();
        self.finish_images(session_id, &prompt_ids[..k], &kept_spans, &[]);
        k
    }

    fn evict_images(&mut self, keep: u64, keep_base: u64) -> Vec<u64> {
        let mut out = Vec::new();
        while self.img_sessions.len() > MAX_IMAGE_SESSIONS {
            let victim = self
                .img_sessions
                .iter()
                .filter(|(&id, s)| id != keep && (keep_base == 0 || id != keep_base) && !s.busy)
                .min_by_key(|(_, s)| s.last_used)
                .map(|(&id, _)| id);
            match victim {
                Some(id) => {
                    self.img_sessions.remove(&id);
                    out.push(id);
                }
                None => break,
            }
        }
        out
    }

    /// The request failed: forget the session (the engine's copy is in an unknown state; the
    /// caller releases it).
    pub fn abandon(&mut self, session_id: u64) {
        if let Some(s) = self.sessions.remove(&session_id) {
            self.total_tokens = self.total_tokens.saturating_sub(s.ids.len());
        }
        self.img_sessions.remove(&session_id);
    }

    /// Drop least recently used idle sessions over the limits; returns their ids.
    fn evict(&mut self, keep: u64, keep_base: u64) -> Vec<u64> {
        let mut out = Vec::new();
        loop {
            if self.sessions.len() <= self.max_sessions && self.total_tokens <= self.max_tokens {
                return out;
            }
            let victim = self
                .sessions
                .iter()
                .filter(|(&id, s)| id != keep && (keep_base == 0 || id != keep_base) && !s.busy)
                .min_by_key(|(_, s)| s.last_used)
                .map(|(&id, _)| id);
            match victim {
                Some(id) => {
                    if let Some(s) = self.sessions.remove(&id) {
                        self.total_tokens = self.total_tokens.saturating_sub(s.ids.len());
                    }
                    out.push(id);
                }
                None => return out,
            }
        }
    }

    pub fn len(&self) -> usize {
        self.sessions.len()
    }

    #[cfg(test)]
    pub(crate) fn test_session(&self, id: u64) -> Option<(String, Vec<u32>, usize, bool)> {
        self.sessions.get(&id).map(|s| (s.text.clone(), s.ids.clone(), s.prompt_len, s.busy))
    }

    #[cfg(test)]
    pub(crate) fn test_image_busy(&self, id: u64) -> Option<bool> {
        self.img_sessions.get(&id).map(|s| s.busy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoding::{BOS, EOS, THINK_END};
    use serde_json::{json, Map};

    const TOKENIZER: &str = "/data/models/DeepSeek-V4.1-Flash-UNCENSORED-FP8/tokenizer.json";

    /// Small deterministic BPE tokenizer with template control tokens and one merge (for
    /// non-canonical generated output): bytes 0..256 plus special tokens 0..5 and merged "ab"=300.
    fn toy_tokenizer() -> Tokenizer {
        let b2u = crate::tokenizer::bytes_to_unicode();
        let mut vocab = Map::new();
        for b in 0..256usize {
            vocab.insert(b2u[b].to_string(), json!(b as u32 + 10));
        }
        vocab.insert("ab".to_string(), json!(300u32));
        let added = vec![
            json!({"id":0,"content":"<｜begin▁of▁sentence｜>","special":true,"normalized":false}),
            json!({"id":1,"content":"<｜end▁of▁sentence｜>","special":true,"normalized":false}),
            json!({"id":2,"content":"<｜User｜>","special":true,"normalized":false}),
            json!({"id":3,"content":"<｜Assistant｜>","special":true,"normalized":false}),
            json!({"id":4,"content":"</think>","special":true,"normalized":false}),
            json!({"id":5,"content":"<｜System｜>","special":true,"normalized":false}),
        ];
        let j = json!({"added_tokens": added, "model":{"type":"BPE","vocab":vocab,"merges":["a b"]}});
        Tokenizer::from_json(&j.to_string()).unwrap()
    }

    fn build_prompt(parts: &[(&str, bool)]) -> (String, Vec<(usize, usize)>) {
        let (mut text, mut spans) = (String::new(), Vec::new());
        for &(s, special) in parts {
            let start = text.len();
            text.push_str(s);
            if special {
                spans.push((start, text.len()));
            }
        }
        (text, spans)
    }

    #[test]
    fn reuses_the_models_own_ids() {
        let Ok(tok) = Tokenizer::from_file(TOKENIZER) else { return };
        let mut t = SessionTable::new(8, 1 << 20);
        let sys = "<｜begin▁of▁sentence｜><｜System｜>You are a careful assistant who answers briefly and well.";
        let p1 = format!("{sys}<｜User｜>hello<｜Assistant｜></think>");
        let (plan, _) = t.plan(&p1, &tok, 1, false);
        assert_eq!(plan.ids, tok.encode(&p1));
        // the model spelled "Hi there" in single letters, which BPE would never produce
        let mut gen: Vec<u32> = "Hi there".chars().map(|c| tok.encode(&c.to_string())[0]).collect();
        gen.push(tok.token_id("<｜end▁of▁sentence｜>").unwrap());
        t.finish(plan.session_id, &p1, &plan.ids, &gen, &tok);
        let p2 = format!("{p1}Hi there<｜end▁of▁sentence｜><｜User｜>next<｜Assistant｜></think>");
        let (plan2, _) = t.plan(&p2, &tok, 1, false);
        assert_eq!(plan2.session_id, plan.session_id);
        let mut want = plan.ids.clone();
        want.extend(&gen);
        want.extend(tok.encode("<｜User｜>next<｜Assistant｜></think>"));
        assert_eq!(plan2.ids, want);
        assert_eq!(plan2.reused, plan.ids.len() + gen.len());
        assert_eq!(tok.decode(&plan2.ids), p2);
        // the same system prompt in another conversation forks instead of taking over the session
        let p3 = format!("{sys}<｜User｜>something else entirely<｜Assistant｜></think>");
        let (plan3, _) = t.plan(&p3, &tok, 1, false);
        assert_ne!(plan3.session_id, plan.session_id);
        assert_eq!(plan3.base_session_id, plan.session_id);
        assert_eq!(tok.decode(&plan3.ids), p3);
    }

    #[test]
    fn the_plan_says_where_it_starts() {
        let Ok(tok) = Tokenizer::from_file(TOKENIZER) else { return };
        let mut t = SessionTable::new(8, 1 << 20);
        // pi-like: a long system text that ends with the time, then the tools and the first message
        let body = "You are an expert coding assistant. Read files, run commands and edit code.\n".repeat(40);
        let conv = |time: &str, msg: &str| {
            format!("<｜begin▁of▁sentence｜><｜System｜>{body}Current date and time: Monday, October 12, 2026 at {time}\n\n## Tools\n\nnone<｜User｜>{msg}<｜Assistant｜></think>")
        };
        let a = conv("09:14:08 AM", "fix the build");
        let (pa, _) = t.plan(&a, &tok, 1, false);
        assert_eq!(pa.describe(a.len()), format!("session {}, new: no session shares a byte", pa.session_id));
        t.finish(pa.session_id, &a, &pa.ids, &tok.encode("Done."), &tok);
        // another conversation, a minute later: a fork of the first, which has every id before the time
        let b = conv("09:15:31 AM", "write the tests");
        let (pb, _) = t.plan(&b, &tok, 1, false);
        assert_eq!(pb.base_session_id, pa.session_id);
        assert_eq!(pb.ids, tok.encode(&b), "the ids are a cold run's");
        let head = tok.encode(&b[..b.find("09:15").unwrap()]).len();
        assert!(pb.common + 2 >= head && pb.common <= head + 2, "{} ids in common, {head} before the time", pb.common);
        let d = pb.describe(b.len());
        assert!(d.starts_with(&format!("session {}, a fork of {}: it shares ", pb.session_id, pa.session_id)), "{d}");
        assert!(d.ends_with(&format!("of {} bytes, {} ids in common", b.len(), pb.common)), "{d}");
        // the next turn of the first: in place
        let a2 = format!("{a}Done.<｜end▁of▁sentence｜><｜User｜>thanks<｜Assistant｜></think>");
        let (pa2, _) = t.plan(&a2, &tok, 1, false);
        assert_eq!(pa2.session_id, pa.session_id);
        assert!(pa2.describe(a2.len()).starts_with(&format!("session {} in place: it shares ", pa.session_id)));
        t.finish(pa2.session_id, &a2, &pa2.ids, &tok.encode("Sure."), &tok);
        // a prompt that shares only the BOS and a few bytes: a new session, which names no base
        let c = "<｜begin▁of▁sentence｜><｜User｜>hi<｜Assistant｜></think>";
        let (pc, _) = t.plan(c, &tok, 1, false);
        assert_eq!(pc.base_session_id, 0);
        let n = common_prefix(c.as_bytes(), a.as_bytes());
        assert!(n > 0 && n < MIN_SHARED);
        let d = pc.describe(c.len());
        assert!(d.starts_with(&format!("session {}, new: the best match, session ", pc.session_id)), "{d}");
        assert!(d.ends_with(&format!(", shares {n} bytes (under 64)")), "{d}");
    }

    #[test]
    fn a_saved_table_finds_its_sessions_again() {
        let Ok(tok) = Tokenizer::from_file(TOKENIZER) else { return };
        let dir = std::env::temp_dir().join(format!("dsfront-table-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("front.table");
        let mut t = SessionTable::new(8, 1 << 20);
        let p1 = "<｜begin▁of▁sentence｜><｜System｜>You are a careful assistant who answers briefly and well.<｜User｜>hello<｜Assistant｜></think>";
        let (plan, _) = t.plan(p1, &tok, 1, false);
        let gen = tok.encode("Hi there.");
        t.finish(plan.session_id, p1, &plan.ids, &gen, &tok);
        let (busy, _) = t.plan("<｜begin▁of▁sentence｜><｜System｜>Another conversation, still in its request, which is not saved.", &tok, 1, false);
        let repo = dir.join("repo");
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        std::fs::create_dir(repo.join("run")).unwrap();
        let e = t.save(&repo.join("run/front.table"), 3600).unwrap_err();
        assert!(e.contains("git tree"), "{e}");
        assert!(!repo.join("run/front.table").exists() && !repo.join("run/front.table.new").exists());
        std::fs::remove_dir_all(&repo).unwrap();
        assert_eq!(t.save(&path, 3600), Ok(1));
        let m = std::fs::metadata(&path).unwrap();
        assert_eq!(m.mode() & 0o777, 0o600);
        assert_eq!(std::fs::metadata(&dir).unwrap().mode() & 0o777, 0o700);
        let mut u = SessionTable::new(8, 1 << 20);
        assert_eq!(u.load(&path, &tok, 3600), Ok(1));
        assert!(!path.exists(), "the file goes once read");
        assert!(u.next_id > busy.session_id, "ids go on after the saved table's");
        let p2 = format!("{p1}Hi there.<｜User｜>next<｜Assistant｜></think>");
        let (plan2, _) = u.plan(&p2, &tok, 1, false);
        assert_eq!(plan2.session_id, plan.session_id);
        assert_eq!(plan2.reused, plan.ids.len() + gen.len());
        assert_eq!(tok.decode(&plan2.ids), p2);
        // nothing there, a damaged file, a file open to others: nothing taken, the file gone
        assert_eq!(u.load(&path, &tok, 3600), Err(String::new()));
        t.save(&path, 3600).unwrap();
        let mut b = std::fs::read(&path).unwrap();
        let k = b.len() - 3;
        b[k] ^= 1;
        std::fs::write(&path, &b).unwrap();
        assert_eq!(SessionTable::new(8, 1 << 20).load(&path, &tok, 3600), Err("incomplete or damaged".into()));
        assert!(!path.exists());
        t.save(&path, 3600).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(SessionTable::new(8, 1 << 20).load(&path, &tok, 3600).is_err());
        // a table saved long ago, a session not used within the limit: left out
        t.save(&path, 3600).unwrap();
        let mut b = std::fs::read(&path).unwrap();
        b[8..16].copy_from_slice(&1u64.to_le_bytes());
        std::fs::write(&path, &b).unwrap();
        assert!(SessionTable::new(8, 1 << 20).load(&path, &tok, 3600).unwrap_err().starts_with("saved"));
        t.sessions.get_mut(&plan.session_id).unwrap().t_used = 1;
        assert_eq!(t.save(&path, 3600), Ok(0));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn image_sessions_reuse_matching_hashes_and_isolate_different_images() {
        let mut t = SessionTable::new(8, 1 << 20);
        let mut ids1: Vec<u32> = (1..=100).collect();
        for x in &mut ids1[20..40] {
            *x = 129264;
        }
        let spans1 = vec![ImageSpanKey { start: 20, rows: 20, hash: 0xAAAA }];
        let (p1, _) = t.plan_images(ids1.clone(), &spans1, false);
        assert_eq!(p1.reused, 0);
        assert_eq!(p1.base_session_id, 0);
        t.finish_images(p1.session_id, &ids1, &spans1, &[200, 201, 202]);

        // Same image + follow-up turn reuses session in place
        let mut ids2 = ids1.clone();
        ids2.extend_from_slice(&[200, 201, 202, 300, 301]);
        let (p2, _) = t.plan_images(ids2.clone(), &spans1, false);
        assert_eq!(p2.session_id, p1.session_id);
        assert_eq!(p2.base_session_id, 0);
        assert_eq!(p2.reused, 103);
        t.finish_images(p2.session_id, &ids2, &spans1, &[400]);

        // Different image hash at position 20 must NOT reuse past position 20 (< MIN_SHARED -> cold)
        let spans_diff = vec![ImageSpanKey { start: 20, rows: 20, hash: 0xBBBB }];
        let (p3, _) = t.plan_images(ids2, &spans_diff, false);
        assert_ne!(p3.session_id, p1.session_id);
        assert_eq!(p3.base_session_id, 0);
        assert_eq!(p3.reused, 0);
    }

    #[test]
    fn glp_sessions_never_share_prefix_cache() {
        let tok = crate::server::tests::synthetic_tokenizer();
        let mut t = SessionTable::new(8, 1 << 20);
        let p = "<｜begin▁of▁sentence｜><｜System｜>You are a careful assistant who answers briefly and well, and keeps every prefix cache isolated across model variants.<｜User｜>hello<｜Assistant｜></think>";
        assert!(p.len() > MIN_SHARED);

        // A base request creates S1.
        let (s1, _) = t.plan(p, &tok, 1, false);
        assert_eq!(s1.base_session_id, 0);
        assert_eq!(s1.reused, 0);
        t.finish(s1.session_id, p, &s1.ids, &[], &tok);

        // The same prompt with glp = true must not reuse or fork S1: a brand-new session.
        let (s2, _) = t.plan(p, &tok, 1, true);
        assert_ne!(s2.session_id, s1.session_id);
        assert_eq!(s2.base_session_id, 0);
        assert_eq!(s2.reused, 0);
        t.finish(s2.session_id, p, &s2.ids, &[], &tok);

        // A follow-up with glp = true reuses S2.
        let (s2b, _) = t.plan(p, &tok, 1, true);
        assert_eq!(s2b.session_id, s2.session_id);
        assert_eq!(s2b.base_session_id, 0);
        assert!(s2b.reused > 0, "glp session must reuse its own cached prefix");
        t.finish(s2b.session_id, p, &s2b.ids, &[], &tok);

        // A follow-up with glp = false reuses S1.
        let (s1b, _) = t.plan(p, &tok, 1, false);
        assert_eq!(s1b.session_id, s1.session_id);
        assert_eq!(s1b.base_session_id, 0);
        assert!(s1b.reused > 0, "base session must reuse its own cached prefix");
        t.finish(s1b.session_id, p, &s1b.ids, &[], &tok);

        // plan_ids (token-id planning) has the same isolation.
        let ids = tok.encode(p);
        let mut u = SessionTable::new(8, 1 << 20);
        let (b1, _) = u.plan_ids(ids.clone(), false);
        assert_eq!(b1.base_session_id, 0);
        assert_eq!(b1.reused, 0);
        u.finish(b1.session_id, p, &b1.ids, &[], &tok);
        let (g1, _) = u.plan_ids(ids.clone(), true);
        assert_ne!(g1.session_id, b1.session_id);
        assert_eq!(g1.base_session_id, 0);
        assert_eq!(g1.reused, 0);
        u.finish(g1.session_id, p, &g1.ids, &[], &tok);
        let (g2, _) = u.plan_ids(ids.clone(), true);
        assert_eq!(g2.session_id, g1.session_id);
        assert!(g2.reused > 0);
        u.finish(g2.session_id, p, &g2.ids, &[], &tok);
        let (b2, _) = u.plan_ids(ids.clone(), false);
        assert_eq!(b2.session_id, b1.session_id);
        assert!(b2.reused > 0);

        // Image sessions are isolated the same way.
        let mut v = SessionTable::new(8, 1 << 20);
        let img_ids: Vec<u32> = (1..=100).collect();
        let spans = vec![ImageSpanKey { start: 20, rows: 20, hash: 0x5555 }];
        let (ib, _) = v.plan_images(img_ids.clone(), &spans, false);
        v.finish_images(ib.session_id, &img_ids, &spans, &[]);
        let (ig, _) = v.plan_images(img_ids.clone(), &spans, true);
        assert_ne!(ig.session_id, ib.session_id);
        assert_eq!(ig.base_session_id, 0);
        assert_eq!(ig.reused, 0);
        v.finish_images(ig.session_id, &img_ids, &spans, &[]);
        let (ig2, _) = v.plan_images(img_ids.clone(), &spans, true);
        assert_eq!(ig2.session_id, ig.session_id);
        assert!(ig2.reused > 0);
        v.finish_images(ig2.session_id, &img_ids, &spans, &[]);
        let (ib2, _) = v.plan_images(img_ids, &spans, false);
        assert_eq!(ib2.session_id, ib.session_id);
        assert!(ib2.reused > 0);

        // save/load keeps the glp flag: a loaded GLP session is reused only by GLP requests.
        // save/load checks /proc/self and is exercised on Linux (the production host).
        if std::path::Path::new("/proc/self").exists() {
            let dir = std::env::temp_dir().join(format!("dsfront-glp-table-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir(&dir).unwrap();
            let path = dir.join("front.table");
            let mut w = SessionTable::new(8, 1 << 20);
            let (wp, _) = w.plan(p, &tok, 1, true);
            w.finish(wp.session_id, p, &wp.ids, &[], &tok);
            assert_eq!(w.save(&path, 3600), Ok(1));
            let mut r = SessionTable::new(8, 1 << 20);
            assert_eq!(r.load(&path, &tok, 3600), Ok(1));
            let (rg, _) = r.plan(p, &tok, 1, true);
            assert_eq!(rg.session_id, wp.session_id);
            assert!(rg.reused > 0);
            let (rb, _) = r.plan(p, &tok, 1, false);
            assert_ne!(rb.session_id, wp.session_id);
            assert_eq!(rb.base_session_id, 0);
            assert_eq!(rb.reused, 0);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn v41_1214_multi_turn_splice_reuses_noncanonical_generated_tokens() {
        let tok = toy_tokenizer();
        let mut t = SessionTable::new(8, 1 << 20);
        let pieces = [
            (BOS, true),
            ("<｜System｜>", true),
            ("You are a careful assistant who answers briefly and well in tests.", false),
            ("<｜User｜>", true),
            ("hello", false),
            ("<｜Assistant｜>", true),
            (THINK_END, true),
        ];
        let (p1, spans1) = build_prompt(&pieces);
        let pending = t.plan_begin(&p1, Some(&spans1), &tok, false);
        assert_eq!(pending.session_id, pending.session_id.max(1));
        assert_eq!((pending.reused, pending.suffix_byte, pending.base_session_id), (0, 0, 0));
        let (plan1, released) = SessionTable::encode_pending_suffix(pending, &p1, Some(&spans1), &tok, 1);
        assert!(released.is_empty());
        let canonical1 = tok.encode_prompt(&crate::encoding::EncodedPrompt { text: p1.clone(), special_spans: Some(spans1.clone()) }, 1);
        assert_eq!(plan1.ids, canonical1);
        // Generated "ab" as two byte tokens: the canonical encode of "ab" is the merged token 300.
        let id_a = tok.encode_plain("a")[0];
        let id_b = tok.encode_plain("b")[0];
        let merged = tok.encode_plain("ab");
        assert_eq!(merged.len(), 1);
        assert_ne!(merged[0], id_a);
        let gen = vec![id_a, id_b];
        let pf = SessionTable::prepare_finish(&p1, &plan1.ids, &gen, Some(spans1.clone()), &tok);
        assert_eq!(pf.text, format!("{p1}ab"));
        assert_eq!(pf.prompt_len, p1.len());
        assert_eq!(pf.ids.len(), plan1.ids.len() + 2);
        assert_eq!(pf.ends.last().copied(), Some(pf.text.len()));
        assert_eq!(pf.special_spans.as_ref().unwrap().len(), spans1.len());
        t.commit_finish(plan1.session_id, pf);

        let suffix = format!("ab{EOS}<｜User｜>next<｜Assistant｜>{THINK_END}");
        let p2 = format!("{p1}{suffix}");
        let mut spans2 = spans1.clone();
        let mut at = p1.len();
        for (piece, special) in [
            ("ab", false),
            (EOS, true),
            ("<｜User｜>", true),
            ("next", false),
            ("<｜Assistant｜>", true),
            (THINK_END, true),
        ] {
            let start = at;
            at += piece.len();
            if special {
                spans2.push((start, at));
            }
        }
        assert_eq!(at, p2.len());
        let pending2 = t.plan_begin(&p2, Some(&spans2), &tok, false);
        assert_eq!(pending2.session_id, plan1.session_id, "continuation reuses session in place");
        assert_eq!(pending2.base_session_id, 0);
        assert_eq!(pending2.reused, plan1.ids.len() + 2);
        assert_eq!(pending2.suffix_byte, p1.len() + 2);
        let mut want_prefix = plan1.ids.clone();
        want_prefix.extend_from_slice(&gen);
        assert_eq!(pending2.prefix_ids, want_prefix);
        let (plan2, _) = SessionTable::encode_pending_suffix(pending2, &p2, Some(&spans2), &tok, 1);
        assert_eq!(plan2.reused, want_prefix.len());
        assert_eq!(&plan2.ids[..want_prefix.len()], &want_prefix[..]);
        assert_eq!(tok.decode(&plan2.ids), p2);
        let canonical2 = tok.encode_prompt(&crate::encoding::EncodedPrompt { text: p2.clone(), special_spans: Some(spans2) }, 1);
        assert_ne!(plan2.ids, canonical2, "non-canonical generated tokens are kept in the reused prefix");
        // Suffix starts at EOS and its shifted control spans encoded as special token ids.
        assert_eq!(plan2.ids[want_prefix.len()], tok.token_id(EOS).unwrap());
        assert_eq!(plan2.ids[want_prefix.len() + 1], tok.token_id("<｜User｜>").unwrap());
        assert_eq!(plan2.ids.last().copied(), tok.token_id(THINK_END));
    }

    #[test]
    fn v41_1214_span_mismatch_stops_reuse_at_span_start() {
        let tok = toy_tokenizer();
        let mut t = SessionTable::new(8, 1 << 20);
        let prefix = "x".repeat(120);
        let (p1, spans1) = build_prompt(&[(BOS, true), (prefix.as_str(), false), ("<｜User｜>", true), ("tail one", false)]);
        let pending = t.plan_begin(&p1, Some(&spans1), &tok, false);
        let (plan1, _) = SessionTable::encode_pending_suffix(pending, &p1, Some(&spans1), &tok, 1);
        let pf = SessionTable::prepare_finish(&p1, &plan1.ids, &[], Some(spans1.clone()), &tok);
        t.commit_finish(plan1.session_id, pf);
        // Same bytes, but now <｜User｜> is literal text (not a special span).
        let p2 = format!("{p1} more");
        let spans2 = vec![spans1[0]];
        let pending2 = t.plan_begin(&p2, Some(&spans2), &tok, false);
        assert!(pending2.reused > 0);
        assert!(pending2.suffix_byte <= spans1[1].0);
        assert!(!pending2.prefix_ids.contains(&tok.token_id("<｜User｜>").unwrap()));
    }

    #[test]
    fn evict_protects_base_session_and_bumps_base_last_used() {
        let tok = toy_tokenizer();
        let mut t = SessionTable::new(1, 1 << 20);
        let prefix = format!("{BOS}{}", "a".repeat(200));
        let p = format!("{prefix}-prompt-tail-one-xxxxxxxx");
        let (plan, _) = t.plan(&p, &tok, 1, false);
        t.finish(plan.session_id, &p, &plan.ids, &[], &tok);
        let q = format!("{prefix}-different-tail-two-yyyyyyyy");
        let (fork, released) = t.plan(&q, &tok, 1, false);
        assert_eq!(fork.base_session_id, plan.session_id);
        assert_ne!(fork.session_id, plan.session_id);
        assert!(released.is_empty(), "the base and busy fork are both protected from eviction");
        assert_eq!(t.len(), 2);
        assert_eq!(t.sessions[&plan.session_id].last_used, t.clock);
        t.abandon(fork.session_id);
        assert_eq!(t.len(), 1);
    }

    #[test]
    fn cancel_plan_removes_new_placeholders_and_keeps_in_place_sessions() {
        let tok = toy_tokenizer();
        let mut t = SessionTable::new(8, 1 << 20);
        let p = format!("{BOS}{}hello", "h".repeat(120));
        let (p_new, _) = t.plan(&p, &tok, 1, false);
        assert_eq!(t.len(), 1);
        assert!(t.cancel_plan(p_new.session_id));
        assert_eq!(t.len(), 0, "new empty placeholder is removed");
        let pending = t.plan_begin(&p, None, &tok, false);
        assert!(t.cancel_plan(pending.session_id));
        assert_eq!(t.len(), 0);

        let (p1, _) = t.plan(&p, &tok, 1, false);
        t.finish(p1.session_id, &p, &p1.ids, &[], &tok);
        let (p2, _) = t.plan(&p, &tok, 1, false);
        assert_eq!(p2.session_id, p1.session_id);
        assert!(!t.cancel_plan(p2.session_id), "in-place session is kept");
        assert_eq!(t.len(), 1);
        let s = &t.sessions[&p1.session_id];
        assert!(!s.busy && s.text == p && !s.ids.is_empty());
        let (p3, _) = t.plan(&p, &tok, 1, false);
        assert_eq!(p3.session_id, p1.session_id);
        assert!(p3.reused > 0);
    }

    #[test]
    fn cancel_plan_images_has_the_same_semantics() {
        let mut t = SessionTable::new(8, 1 << 20);
        let ids: Vec<u32> = (1..=100).collect();
        let spans = vec![ImageSpanKey { start: 20, rows: 20, hash: 0xABCD }];
        let (p0, _) = t.plan_images(ids.clone(), &spans, false);
        assert!(t.cancel_plan_images(p0.session_id));
        assert_eq!(t.img_sessions.len(), 0);
        let (p1, _) = t.plan_images(ids.clone(), &spans, false);
        t.finish_images(p1.session_id, &ids, &spans, &[200, 201]);
        let mut ids2 = ids.clone();
        ids2.extend_from_slice(&[200, 201, 300]);
        let (p2, _) = t.plan_images(ids2, &spans, false);
        assert_eq!(p2.session_id, p1.session_id);
        assert!(!t.cancel_plan_images(p2.session_id));
        assert_eq!(t.img_sessions.len(), 1);
        let s = &t.img_sessions[&p1.session_id];
        assert!(!s.busy && !s.ids.is_empty());
    }

    #[test]
    fn plan_tie_break_prefers_idle_in_place_then_older() {
        let tok = toy_tokenizer();
        let mut t = SessionTable::new(8, 1 << 20);
        let p = format!("{BOS}{}tail", "z".repeat(120));
        let ids = tok.encode(&p);
        let mut ends = Vec::new();
        let mut at = 0;
        for &id in &ids {
            at += tok.token_bytes(id).len();
            ends.push(at);
        }
        let mk = |busy, last_used| Session {
            text: p.clone(),
            ids: ids.clone(),
            ends: ends.clone(),
            prompt_len: p.len(),
            busy,
            last_used,
            t_used: 0,
            glp: false,
            special_spans: None,
        };
        t.sessions.insert(900, mk(true, 9999)); // busy, newer
        t.sessions.insert(100, mk(false, 7)); // idle in place, older
        let (plan, _) = t.plan(&p, &tok, 1, false);
        assert_eq!(plan.session_id, 100, "idle in-place wins over busy on a prefix tie");
        assert_eq!(plan.base_session_id, 0);
        assert!(t.sessions[&900].busy);
        // Among two idle in-place sessions, the same tuple order as plan_ids picks the newer
        // last_used (the more recently active conversation).
        let mut t2 = SessionTable::new(8, 1 << 20);
        t2.sessions.insert(500, mk(false, 50));
        t2.sessions.insert(50, mk(false, 10));
        let (plan, _) = t2.plan(&p, &tok, 1, false);
        assert_eq!(plan.session_id, 500);
    }

    #[test]
    fn plan_images_tie_break_prefers_idle_in_place() {
        let mut t = SessionTable::new(8, 1 << 20);
        let ids: Vec<u32> = (1..=100).collect();
        let spans = vec![ImageSpanKey { start: 20, rows: 20, hash: 0x1234 }];
        let mk = |busy, last_used| ImageSession {
            ids: ids.clone(),
            spans: spans.clone(),
            prompt_len: ids.len(),
            busy,
            last_used,
            glp: false,
        };
        t.img_sessions.insert(900, mk(true, 9999));
        t.img_sessions.insert(100, mk(false, 3));
        let (plan, _) = t.plan_images(ids, &spans, false);
        assert_eq!(plan.session_id, 100);
        assert_eq!(plan.base_session_id, 0);
    }

    #[test]
    fn finish_non_utf8_token_ids_does_not_panic_and_stores_ids_only() {
        let tok = toy_tokenizer();
        let b2u = crate::tokenizer::bytes_to_unicode();
        let id_ff = tok.token_id(&b2u[0xFF].to_string()).unwrap();
        let prompt_ids = vec![id_ff];
        let prompt_text = tok.decode(&prompt_ids);
        assert_ne!(tok.token_bytes(id_ff).len(), prompt_text.len());
        let mut t = SessionTable::new(8, 1 << 20);
        let (plan, _) = t.plan_ids(prompt_ids.clone(), false);
        t.finish(plan.session_id, &prompt_text, &prompt_ids, &[], &tok);
        let s = &t.sessions[&plan.session_id];
        assert!(s.text.is_empty());
        assert!(s.ends.is_empty());
        assert_eq!(s.ids, prompt_ids);
        assert_eq!(s.prompt_len, 0);
        assert!(!s.busy);
        // Text-based planning safely skips it.
        let (p2, _) = t.plan(&prompt_text, &tok, 1, false);
        assert_ne!(p2.session_id, plan.session_id);
    }

    #[test]
    fn v41_1214_loaded_table_reconstructs_special_spans_and_reuses_prefix() {
        let tok = toy_tokenizer();
        if !std::path::Path::new("/proc/self").exists() {
            return; // save/load checks /proc/self (Linux production host)
        }
        let dir = std::env::temp_dir().join(format!("dsfront-1214-table-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        let path = dir.join("front.table");
        let (p, spans) = build_prompt(&[
            (BOS, true),
            ("<｜System｜>", true),
            ("You are a careful assistant who answers briefly and well in tests.", false),
            ("<｜User｜>", true),
            ("hello", false),
            ("<｜Assistant｜>", true),
            (THINK_END, true),
        ]);
        let mut t = SessionTable::new(8, 1 << 20);
        let mut sids = [0u64; 2];
        let mut lens = [0usize; 2];
        for (i, glp) in [false, true].into_iter().enumerate() {
            let pending = t.plan_begin(&p, Some(&spans), &tok, glp);
            let (plan, _) = SessionTable::encode_pending_suffix(pending, &p, Some(&spans), &tok, 1);
            let pf = SessionTable::prepare_finish(&p, &plan.ids, &[], Some(spans.clone()), &tok);
            t.commit_finish(plan.session_id, pf);
            sids[i] = plan.session_id;
            lens[i] = plan.ids.len();
        }
        assert_eq!(t.save(&path, 3600), Ok(2));

        let mut u = SessionTable::new(8, 1 << 20);
        assert_eq!(u.load(&path, &tok, 3600), Ok(2));
        for (i, glp) in [false, true].into_iter().enumerate() {
            let s = u.sessions.get(&sids[i]).expect("loaded session");
            assert_eq!(s.special_spans.as_deref(), Some(spans.as_slice()), "reconstructed spans match the prompt");
            let pending = u.plan_begin(&p, Some(&spans), &tok, glp);
            assert_eq!(pending.session_id, sids[i], "exact in-place session after load");
            assert_eq!(pending.base_session_id, 0);
            assert_eq!(pending.reused, lens[i], "full prefix ids reused after reload");
            assert!(pending.reused > 0);
            assert_eq!(pending.suffix_byte, p.len(), "nothing needs re-tokenising");
            assert_eq!(pending.prefix_ids, tok.encode_prompt(&crate::encoding::EncodedPrompt { text: p.clone(), special_spans: Some(spans.clone()) }, 1));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prepare_finish_and_commit_finish_roundtrip() {
        let tok = toy_tokenizer();
        let mut t = SessionTable::new(8, 1 << 20);
        let p = format!("{BOS}{}prompt", "q".repeat(100));
        let (plan, _) = t.plan(&p, &tok, 1, false);
        let gen = tok.encode_plain("output");
        let pf = SessionTable::prepare_finish(&p, &plan.ids, &gen, None, &tok);
        assert_eq!(pf.text, format!("{p}output"));
        assert_eq!(pf.ids.len(), plan.ids.len() + gen.len());
        assert_eq!(pf.prompt_len, p.len());
        assert_eq!(pf.special_spans, None);
        assert_eq!(pf.ends.last().copied(), Some(pf.text.len()));
        t.commit_finish(plan.session_id, pf);
        let s = &t.sessions[&plan.session_id];
        assert!(!s.busy);
        assert_eq!(s.text, format!("{p}output"));
        let p2 = format!("{p}output more");
        let (plan2, _) = t.plan(&p2, &tok, 1, false);
        assert_eq!(plan2.session_id, plan.session_id);
        assert!(plan2.reused > 0);
        assert_eq!(tok.decode(&plan2.ids), p2);
    }

    #[test]
    fn added_non_special_1214_spans_and_asymmetric_plan_begin_are_safe() {
        // Real DeepSeek-V4.1-Flash-1214 marks <｜User｜>/<｜Assistant｜>/</think> as added_tokens with special=false.
        let b2u = crate::tokenizer::bytes_to_unicode();
        let mut vocab = Map::new();
        for b in 0..256usize {
            vocab.insert(b2u[b].to_string(), json!(b as u32 + 10));
        }
        let added = vec![
            json!({"id":0,"content":"<｜begin▁of▁sentence｜>","special":true,"normalized":false}),
            json!({"id":1,"content":"<｜end▁of▁sentence｜>","special":true,"normalized":false}),
            json!({"id":2,"content":"<｜User｜>","special":false,"normalized":false}),
            json!({"id":3,"content":"<｜Assistant｜>","special":false,"normalized":false}),
            json!({"id":4,"content":"</think>","special":false,"normalized":false}),
            json!({"id":5,"content":"<｜System｜>","special":false,"normalized":false}),
        ];
        let j = json!({"added_tokens": added, "model":{"type":"BPE","vocab":vocab,"merges":[]}});
        let tok = Tokenizer::from_json(&j.to_string()).unwrap();

        let (p_literal, spans_literal) = build_prompt(&[
            (BOS, true),
            ("<｜System｜>", true),
            ("You are a careful assistant who answers briefly and well in tests.", false),
            ("<｜User｜>", true),
            ("quote <｜User｜> literally here", false),
            ("<｜Assistant｜>", true),
            (THINK_END, true),
        ]);
        let mut t = SessionTable::new(8, 1 << 20);
        let pending = t.plan_begin(&p_literal, Some(&spans_literal), &tok, false);
        let (plan, _) = SessionTable::encode_pending_suffix(pending, &p_literal, Some(&spans_literal), &tok, 1);
        let pf = SessionTable::prepare_finish(&p_literal, &plan.ids, &[], Some(spans_literal.clone()), &tok);
        t.commit_finish(plan.session_id, pf);

        // Verify literal <｜User｜> was BPE-encoded, NOT token id 2
        let lit_pos = p_literal.find("quote <｜User｜>").unwrap() + "quote ".len();
        assert!(!spans_literal.iter().any(|&(a, _)| a == lit_pos));
        assert_eq!(plan.ids.iter().filter(|&&id| id == 2).count(), 1, "only structural <｜User｜> uses added id 2");

        // Asymmetric Case 1: incoming None (e.g. /v1/completions or v4.1) against stored Some (1214)
        // Must stop before the literal <｜User｜> where incoming would use id 2 but stored used BPE!
        let pend_none = t.plan_begin(&p_literal, None, &tok, false);
        assert!(pend_none.suffix_byte <= lit_pos, "incoming None must not reuse past literal <｜User｜> (suffix_byte={} lit_pos={})", pend_none.suffix_byte, lit_pos);
        let (plan_none, _) = SessionTable::encode_pending_suffix(pend_none, &p_literal, None, &tok, 1);
        assert_eq!(plan_none.ids, tok.encode(&p_literal), "reconstructed ids must match canonical encode");

        // Asymmetric Case 2: incoming Some (1214) against stored None (live /v1/completions)
        let mut t2 = SessionTable::new(8, 1 << 20);
        let (p_comp, _) = t2.plan(&p_literal, &tok, 1, false);
        let pf_comp = SessionTable::prepare_finish(&p_literal, &p_comp.ids, &[], None, &tok);
        t2.commit_finish(p_comp.session_id, pf_comp);
        let pend_some = t2.plan_begin(&p_literal, Some(&spans_literal), &tok, false);
        assert!(pend_some.suffix_byte <= lit_pos, "incoming Some must not reuse past literal <｜User｜> stored as added id (suffix_byte={} lit_pos={})", pend_some.suffix_byte, lit_pos);
        let (plan_some, _) = SessionTable::encode_pending_suffix(pend_some, &p_literal, Some(&spans_literal), &tok, 1);
        assert_eq!(
            plan_some.ids,
            tok.encode_prompt(&crate::encoding::EncodedPrompt { text: p_literal.clone(), special_spans: Some(spans_literal.clone()) }, 1),
            "incoming 1214 ids must stay exact when matching a live completions session"
        );
    }

    #[test]
    fn v41_1214_mid_word_cut_falls_back_to_a_safe_boundary() {
        let tok = toy_tokenizer();
        let mut t = SessionTable::new(8, 1 << 20);
        let system = "You are a careful assistant who answers briefly and well in tests.";
        let (p1, spans1) = build_prompt(&[(BOS, true), (system, false), ("xa", false)]);
        let pending = t.plan_begin(&p1, Some(&spans1), &tok, false);
        let (plan1, _) = SessionTable::encode_pending_suffix(pending, &p1, Some(&spans1), &tok, 1);
        let pf = SessionTable::prepare_finish(&p1, &plan1.ids, &[], Some(spans1), &tok);
        t.commit_finish(plan1.session_id, pf);
        // Extending "xa" to "xab" lets BPE merge "a b": a cut after the "a" would split the merge.
        let (p2, spans2) = build_prompt(&[(BOS, true), (system, false), ("xab", false)]);
        assert_eq!(common_prefix(p1.as_bytes(), p2.as_bytes()), p1.len());
        let pending2 = t.plan_begin(&p2, Some(&spans2), &tok, false);
        assert_eq!(pending2.reused, 1, "only the BOS special token is reused before the BPE merge");
        let (plan2, _) = SessionTable::encode_pending_suffix(pending2, &p2, Some(&spans2), &tok, 1);
        let canonical = tok.encode_prompt(&crate::encoding::EncodedPrompt { text: p2.clone(), special_spans: Some(spans2) }, 1);
        assert_eq!(plan2.ids, canonical, "the cut must not split a merged token");
    }

    #[test]
    fn span_aware_common_prefix_from_equivalence() {
        let cases: &[(&str, &[(usize, usize)], &str, &[(usize, usize)])] = &[
            ("", &[], "", &[]),
            ("abc", &[], "abd", &[]),
            ("same", &[], "same", &[]),
            ("héllo", &[], "hèllo", &[]),
            ("αβγ", &[], "αβδ", &[]),
            ("hello WORLD end", &[(6, 11)], "hello WORLd end", &[(6, 11)]),
            ("hello WORLD end", &[(6, 11)], "hello WORLD end", &[(6, 11)]),
            ("abcXYZdef", &[(3, 6)], "abcXYZdEf", &[(3, 6)]),
            ("abcXYZdef", &[(3, 6)], "abcXYZdef", &[(3, 7)]),
            ("abcXYZdef", &[(0, 2), (3, 6)], "abcXYZdef", &[(0, 2)]),
            ("a｜b", &[(1, 4)], "a｜c", &[(1, 4)]),
            ("prefix only", &[(0, 6)], "prefix only", &[]),
            ("prefix only", &[], "prefix only", &[(0, 6)]),
            ("different", &[(0, 4)], "diffErent", &[(0, 4)]),
            ("", &[(0, 0)], "", &[(0, 0)]),
        ];
        for &(a, asp, b, bsp) in cases {
            let raw = common_prefix(a.as_bytes(), b.as_bytes());
            assert_eq!(
                span_aware_common_prefix_from(raw, a, asp, b, bsp),
                span_aware_common_prefix(a, asp, b, bsp),
                "a={a:?} asp={asp:?} b={b:?} bsp={bsp:?}"
            );
        }
    }

    fn pruning_body(group: usize) -> String {
        format!("group-{group}-tail-{group}-payload")
    }

    fn pruning_spans(text: &str, vary_end: bool) -> Vec<(usize, usize)> {
        let marker_start = BOS.len() + "PrefixMarker: ".len();
        let marker_end = marker_start + if vary_end { 34 } else { 36 };
        let mut spans = vec![(0, BOS.len()), (marker_start, marker_end)];
        if let Some(pos) = text.find("<｜User｜>") {
            spans.push((pos, pos + "<｜User｜>".len()));
        }
        spans
    }

    fn pruning_table(prefix: &str) -> SessionTable {
        let mut t = SessionTable::new(64, 1 << 30);
        t.next_id = 10_000;
        t.clock = 0;
        for i in 0..64u64 {
            let group = (i % 8) as usize;
            let suffix = pruning_body(group);
            let text = format!("{BOS}{prefix}<｜User｜>{suffix}");
            let mut ends = Vec::new();
            let mut at = 0usize;
            while at < text.len() {
                at = (at + 64).min(text.len());
                ends.push(at);
            }
            let ids = vec![(i as u32) + 1; ends.len()];
            let prompt_len = match i % 5 {
                0 => text.len(),
                1 => text.len() + 10,
                2 => text.len().saturating_sub(10),
                3 => text.len() + 30,
                _ => text.len().saturating_sub(30),
            };
            t.sessions.insert(
                1000 + i,
                Session {
                    text: text.clone(),
                    ids,
                    ends,
                    prompt_len,
                    busy: i % 4 == 1 || i % 7 == 3,
                    last_used: 100 + ((i * 37) % 19),
                    t_used: 0,
                    glp: i % 3 == 2,
                    special_spans: if i % 3 == 0 { None } else { Some(pruning_spans(&text, i % 6 == 1)) },
                },
            );
        }
        t
    }

    type BruteOutcome = (u64, usize, usize, u64, bool, u64, usize, usize);

    /// Direct copy of the original, unpruned scan: the oracle for plan_begin pruning.
    fn brute_plan_begin(
        t: &mut SessionTable,
        text: &str,
        special_spans: Option<&[(usize, usize)]>,
        tok: &Tokenizer,
        glp: bool,
    ) -> BruteOutcome {
        t.clock += 1;
        let mut top: Option<(u64, usize, bool, u64)> = None;
        let mut incoming_added: Option<Vec<(usize, usize)>> = None;
        for (&id, s) in &t.sessions {
            if s.glp != glp {
                continue;
            }
            let raw_cp = common_prefix(text.as_bytes(), s.text.as_bytes());
            if raw_cp == 0 {
                continue;
            }
            let n = if special_spans.is_none() && s.special_spans.is_none() {
                raw_cp
            } else {
                let inc_sp: &[(usize, usize)] = match special_spans {
                    Some(sp) => sp,
                    None => incoming_added.get_or_insert_with(|| tok.added_spans(text)).as_slice(),
                };
                let owned_sess;
                let sess_sp: &[(usize, usize)] = match s.special_spans.as_deref() {
                    Some(sp) => sp,
                    None => {
                        owned_sess = tok.added_spans(&s.text);
                        &owned_sess
                    }
                };
                span_aware_common_prefix(text, inc_sp, &s.text, sess_sp)
            };
            if n == 0 {
                continue;
            }
            let in_place = !s.busy && n + PROMPT_SLACK >= s.prompt_len;
            if top.map_or(true, |(bid, bn, bip, blu)| (n, in_place, s.last_used, id) > (bn, bip, blu, bid)) {
                top = Some((id, n, in_place, s.last_used));
            }
        }
        let best = top.filter(|&(_, n, _, _)| n >= MIN_SHARED);
        match best {
            None => {
                let (matched, shared) = top.map_or((0, 0), |(sid, n, _, _)| (sid, n));
                let session_id = t.new_id();
                (matched, shared, 0, 0, false, session_id, 0, 0)
            }
            Some((sid, n, _, _)) => {
                let s = &t.sessions[&sid];
                let (k, suffix_byte) = if let Some(spans) = special_spans {
                    let owned_sess;
                    let sess_spans: &[(usize, usize)] = match s.special_spans.as_deref() {
                        Some(sp) => sp,
                        None => {
                            owned_sess = tok.added_spans(&s.text);
                            &owned_sess
                        }
                    };
                    let mut k = s.ends.partition_point(|&e| e <= n);
                    while k > 0 {
                        let e = s.ends[k - 1];
                        let inside = spans.iter().chain(sess_spans.iter()).any(|&(a, b)| a < e && e < b);
                        let span_edge = spans.iter().chain(sess_spans.iter()).any(|&(a, b)| a == e || b == e);
                        let newline_boundary = e > 0
                            && e < text.len()
                            && text.as_bytes()[e - 1] == b'\n'
                            && text.as_bytes()[e].is_ascii()
                            && !text.as_bytes()[e].is_ascii_whitespace();
                        let safe = !inside
                            && s.text.is_char_boundary(e)
                            && text.is_char_boundary(e)
                            && (e == text.len() || span_edge || newline_boundary);
                        if safe {
                            break;
                        }
                        k -= 1;
                    }
                    let suffix_byte = if k == 0 { 0 } else { s.ends[k - 1] };
                    (k, suffix_byte)
                } else {
                    let mut shared = n;
                    while shared > 0 && !text.is_char_boundary(shared) {
                        shared -= 1;
                    }
                    let mut cut = (0usize, 0usize);
                    let sess_spans = s.special_spans.as_deref().unwrap_or(&[]);
                    for (a, e) in tok.added_spans(text) {
                        if a > shared {
                            break;
                        }
                        for p in [a, e] {
                            if p <= shared
                                && p > cut.0
                                && !sess_spans.iter().any(|&(x, y)| x < p && p < y)
                            {
                                if let Ok(k) = s.ends.binary_search(&p) {
                                    cut = (p, k + 1);
                                }
                            }
                        }
                    }
                    (cut.1, cut.0)
                };
                let in_place = !s.busy && n + PROMPT_SLACK >= s.prompt_len;
                let (session_id, base_session_id) = if in_place { (sid, 0) } else { (t.new_id(), sid) };
                let common = k;
                let reused = k;
                (sid, n, common, base_session_id, in_place, session_id, reused, suffix_byte)
            }
        }
    }

    #[test]
    fn plan_begin_pruning_matches_bruteforce_oracle() {
        let tok = toy_tokenizer();
        let mut prefix = String::new();
        let first = "PrefixMarker: 0123456789abcdefghijklmnopqrstuvwxyz\n";
        prefix.push_str(first);
        while prefix.len() < 24 * 1024 {
            prefix.push_str("System guidance line: keep the conversation exact and careful.\n");
        }
        let shared = format!("{BOS}{prefix}<｜User｜>");
        let user_len = "<｜User｜>".len();
        let user_start = shared.len() - user_len;

        let spans_for_text = |text: &str| -> Vec<(usize, usize)> {
            let mut sp = pruning_spans(text, false);
            let u = text.find("<｜User｜>").unwrap_or(user_start);
            if !sp.contains(&(u, u + user_len)) {
                sp.push((u, u + user_len));
            }
            sp.sort_unstable();
            sp
        };

        let mut prompts: Vec<(String, Option<Vec<(usize, usize)>>, bool)> = Vec::new();
        for g in 0..8usize {
            let mut text = format!("{shared}{}", pruning_body(g));
            if g % 3 == 0 {
                text.push_str(" turn-continuation");
            }
            let spans = if g % 2 == 0 { Some(spans_for_text(&text)) } else { None };
            prompts.push((text, spans, g % 3 == 1));
        }
        // shorter prompts, exact ties, longer matches, and suffix variants
        prompts.push(("<｜begin▁of▁sentence｜>short".into(), None, false));
        prompts.push((shared.clone(), None, false));
        prompts.push((shared.clone(), Some(spans_for_text(&shared)), false));
        prompts.push((format!("{shared}{}", pruning_body(0)), None, false));
        prompts.push((format!("{shared}{}", pruning_body(7)), Some(spans_for_text(&format!("{shared}{}", pruning_body(7)))), true));
        prompts.push((format!("{shared}{}X", pruning_body(2)), None, false));
        prompts.push((format!("{shared}{}", pruning_body(4)), Some(spans_for_text(&format!("{shared}{}", pruning_body(4)))), true));
        prompts.push((format!("{shared}different-suffix-here"), None, false));

        // mismatch inside the marked span in the prefix
        let marker_at = BOS.len() + "PrefixMarker: ".len() + 10;
        let mut bytes = shared.as_bytes().to_vec();
        bytes[marker_at] = if bytes[marker_at] == b'0' { b'1' } else { b'0' };
        let mid_span = String::from_utf8(bytes).unwrap();
        prompts.push((mid_span.clone(), Some(spans_for_text(&shared)), false));
        prompts.push((mid_span, None, false));

        // mismatch in the filler and a prompt shorter than the shared prefix
        let filler_at = BOS.len() + prefix.len() - 20;
        let mut bytes = shared.as_bytes().to_vec();
        bytes[filler_at] ^= 1;
        prompts.push((String::from_utf8(bytes).unwrap(), None, false));
        prompts.push((format!("{BOS}{}", &prefix[..prefix.len() - 100]), None, false));
        assert_eq!(prompts.len(), 20);

        for (pi, (text, spans, glp)) in prompts.iter().enumerate() {
            let sp = spans.as_deref();
            let mut got_table = pruning_table(&prefix);
            let pending = got_table.plan_begin(text, sp, &tok, *glp);
            let in_place = pending.matched == pending.session_id;
            let got = (
                pending.matched,
                pending.shared,
                pending.common,
                pending.base_session_id,
                in_place,
                pending.session_id,
                pending.reused,
                pending.suffix_byte,
            );
            let mut want_table = pruning_table(&prefix);
            let want = brute_plan_begin(&mut want_table, text, sp, &tok, *glp);
            assert_eq!(got, want, "prompt {pi} glp={glp} len={}", text.len());
        }
    }

    #[test]
    fn prepare_partial_finish_exact_prefix_and_utf8_clamping() {
        let tok = toy_tokenizer();
        let text = format!("{BOS}<｜User｜>hello é world<｜Assistant｜></think>");
        let ids = tok.encode(&text);
        let spans = tok.added_spans(&text);
        let ends: Vec<usize> = ids.iter().scan(0usize, |at, &id| {
            *at += tok.token_bytes(id).len();
            Some(*at)
        }).collect();
        let e_pos = text.find('é').unwrap();
        // exact prefix at a token boundary (before the multi-byte character)
        let k = ends.iter().position(|&e| e == e_pos).unwrap() + 1;
        let pf = SessionTable::prepare_partial_finish(&text, &ids, k, Some(spans.clone()), &tok).unwrap();
        assert_eq!(pf.ids, &ids[..k]);
        assert_eq!(pf.text, tok.decode(&ids[..k]));
        assert_eq!(pf.prompt_len, pf.text.len());
        assert_eq!(pf.ends.len(), k);
        assert_eq!(*pf.ends.last().unwrap(), pf.text.len());
        assert!(pf.special_spans.as_ref().unwrap().iter().all(|&(_, e)| e <= pf.prompt_len));

        // cut inside the two-byte UTF-8 character 'é': clamp back to the char boundary
        let k_mid = ends.iter().position(|&e| e == e_pos + 1).unwrap() + 1;
        let pf2 = SessionTable::prepare_partial_finish(&text, &ids, k_mid, Some(spans), &tok).unwrap();
        assert_eq!(pf2.text, &text[..e_pos]);
        assert_eq!(pf2.ids.len(), k_mid - 1);
        assert_eq!(pf2.prompt_len, e_pos);
        assert_eq!(pf2.ends.len(), pf2.ids.len());

        // zero prefilled, or a lossy prompt whose ids do not spell its text: no prefix
        assert!(SessionTable::prepare_partial_finish(&text, &ids, 0, None, &tok).is_none());
        assert!(SessionTable::prepare_partial_finish("different text", &ids, k, None, &tok).is_none());
    }

    #[test]
    fn prepare_partial_finish_never_splits_a_special_span() {
        let tok = toy_tokenizer();
        let (text, spans) = build_prompt(&[
            ("<｜begin▁of▁sentence｜>", true),
            ("<｜System｜>", true),
            ("a long system prompt with enough text to be reusable across turns. ", false),
            ("<｜User｜>", true),
            ("hello", false),
            ("<｜Assistant｜>", true),
        ]);
        let ids = tok.encode(&text);
        let ends: Vec<usize> = ids.iter().scan(0usize, |at, &id| {
            *at += tok.token_bytes(id).len();
            Some(*at)
        }).collect();
        let (us, ue) = spans[3];
        // Widen the special span past <｜User｜> so token boundaries after it fall strictly inside.
        let mut spans = spans;
        spans[3] = (us, ue + 20);
        let k = ends.iter().position(|&e| e > us && e < ue + 20).unwrap() + 1;
        let pf = SessionTable::prepare_partial_finish(&text, &ids, k, Some(spans), &tok).unwrap();
        assert_eq!(pf.prompt_len, us, "clamped to the start of the special span");
        assert_eq!(pf.text, &text[..us]);
        assert!(pf.special_spans.as_ref().unwrap().iter().all(|&(_, e)| e <= us));
    }

    #[test]
    fn prepare_partial_finish_raw_token_ids_and_partial_save_load_reuse() {
        let tok = toy_tokenizer();
        // Raw token-id prompt (empty text): keep the ids only.
        let raw_ids: Vec<u32> = (100..120).collect();
        let pf = SessionTable::prepare_partial_finish("", &raw_ids, 11, None, &tok).unwrap();
        assert!(pf.text.is_empty());
        assert_eq!(pf.ids, &raw_ids[..11]);
        assert_eq!(pf.prompt_len, 0);
        assert_eq!(pf.ends.len(), 11, "raw-token partial keeps ends for plan_ids reuse");

        let (text, spans) = build_prompt(&[
            ("<｜begin▁of▁sentence｜>", true),
            ("<｜System｜>", true),
            ("Line one of the system prompt.\n", false),
            ("Line two of the system prompt.\n", false),
            ("<｜User｜>", true),
            ("hello world", false),
            ("<｜Assistant｜>", true),
        ]);
        let ids = tok.encode(&text);
        let ends: Vec<usize> = ids.iter().scan(0usize, |at, &id| {
            *at += tok.token_bytes(id).len();
            Some(*at)
        }).collect();
        let cut = text.find("Line two").unwrap();
        let k = ends.iter().position(|&e| e == cut).unwrap() + 1;
        let pf = SessionTable::prepare_partial_finish(&text, &ids, k, Some(spans.clone()), &tok).unwrap();
        assert_eq!(pf.prompt_len, cut);
        let mut t = SessionTable::new(8, 1 << 20);
        let plan = t.plan_begin(&text, Some(&spans), &tok, false);
        let sid = plan.session_id;
        t.commit_finish(sid, pf);
        assert!(!t.sessions[&sid].busy);

        // In-place reuse of the partial prefix and GLP isolation work on every host.
        let pending = t.plan_begin(&text, Some(&spans), &tok, false);
        assert_eq!(pending.session_id, sid, "in-place reuse of the partial prefix");
        assert_eq!(pending.base_session_id, 0);
        assert_eq!(pending.reused, k);
        assert!(pending.reused > 0);
        let glp = t.plan_begin(&text, Some(&spans), &tok, true);
        assert_ne!(glp.session_id, sid);
        assert_eq!(glp.reused, 0);

        if !std::path::Path::new("/proc/self").exists() {
            return; // save/load checks /proc/self (Linux production host)
        }
        assert!(t.cancel_plan(sid) == false, "existing session stays");
        assert!(t.cancel_plan(glp.session_id), "empty GLP placeholder removed");
        let dir = std::env::temp_dir().join(format!("dsfront-partial-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("front.table");
        assert_eq!(t.save(&path, 3600), Ok(1));
        let mut u = SessionTable::new(8, 1 << 20);
        assert_eq!(u.load(&path, &tok, 3600), Ok(1));
        let pending = u.plan_begin(&text, Some(&spans), &tok, false);
        assert_eq!(pending.session_id, sid, "in-place reuse after save/load");
        assert_eq!(pending.base_session_id, 0);
        assert_eq!(pending.reused, k);
        let glp = u.plan_begin(&text, Some(&spans), &tok, true);
        assert_ne!(glp.session_id, sid);
        assert_eq!(glp.reused, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn finish_images_partial_clamps_mid_image_span() {
        let ids: Vec<u32> = (0..40).map(|i| 10 + i).collect();
        let spans = vec![
            ImageSpanKey { start: 5, rows: 4, hash: 1 },  // 5..9
            ImageSpanKey { start: 15, rows: 6, hash: 2 }, // 15..21
        ];
        let mut t = SessionTable::new(8, 1 << 20);
        let (plan, _) = t.plan_images(ids.clone(), &spans, false);
        let sid = plan.session_id;
        // cut inside the second image span: clamp to its start, keep only the first image
        assert_eq!(t.finish_images_partial(sid, &ids, &spans, 18), 15);
        let s = &t.img_sessions[&sid];
        assert_eq!(s.ids, &ids[..15]);
        assert_eq!(s.spans, vec![spans[0]]);
        assert_eq!(s.prompt_len, 15);
        assert!(!s.busy);

        // cut inside the first image span: clamp to its start (5), keeping no image spans
        let mut t2 = SessionTable::new(8, 1 << 20);
        let (plan2, _) = t2.plan_images(ids.clone(), &spans, false);
        assert_eq!(t2.finish_images_partial(plan2.session_id, &ids, &spans, 7), 5);
        assert!(t2.img_sessions[&plan2.session_id].spans.is_empty());

        // first image starts at 0: clamping to 0 means nothing can be kept
        let spans0 = vec![ImageSpanKey { start: 0, rows: 9, hash: 3 }];
        let mut t3 = SessionTable::new(8, 1 << 20);
        let (plan3, _) = t3.plan_images(ids.clone(), &spans0, false);
        assert_eq!(t3.finish_images_partial(plan3.session_id, &ids, &spans0, 7), 0);
        assert!(t3.img_sessions[&plan3.session_id].ids.is_empty());
    }

    #[test]
    fn span_flags_matches_linear_scan() {
        let cases: Vec<Vec<(usize, usize)>> = vec![
            vec![],
            vec![(0, 10), (10, 20), (20, 30)],
            vec![(0, 10), (10, 10), (10, 20)], // zero-length span at an edge
            vec![(5, 5), (5, 12)],
            vec![(3, 9)],
            vec![(10, 20), (0, 8)], // unsorted fallback
            vec![(0, 12), (4, 9)],  // overlapping fallback
        ];
        for spans in cases {
            let sorted = is_sorted_disjoint(&spans);
            for e in 0..=32 {
                let expected = (
                    spans.iter().any(|&(a, b)| a < e && e < b),
                    spans.iter().any(|&(a, b)| a == e || b == e),
                );
                assert_eq!(span_flags(&spans, sorted, e), expected, "spans={spans:?} e={e}");
                assert_eq!(span_flags(&spans, false, e), expected, "linear spans={spans:?} e={e}");
            }
        }
    }

    #[test]
    fn prepare_partial_finish_lossy_raw_ids_reuse() {
        let tok = toy_tokenizer();
        // Non-UTF-8 raw token IDs as /v1/completions can send: byte b -> id b + 10.
        let raw_bytes: Vec<u8> = (0..100).map(|i| if i % 7 == 0 { 0xff } else { b'a' + (i % 26) as u8 }).collect();
        let prompt_ids: Vec<u32> = raw_bytes.iter().map(|&b| b as u32 + 10).collect();
        let prompt_text = String::from_utf8_lossy(&raw_bytes).into_owned();
        let prefilled = 80;
        let pf = SessionTable::prepare_partial_finish(&prompt_text, &prompt_ids, prefilled, None, &tok).unwrap();
        assert!(pf.text.is_empty(), "lossy raw-token session keeps ids only");
        assert_eq!(pf.ids, &prompt_ids[..prefilled]);
        assert_eq!(pf.ends.len(), prefilled);
        assert_eq!(pf.prompt_len, 0);

        let mut t = SessionTable::new(8, 1 << 20);
        let (plan, _) = t.plan_ids(prompt_ids.clone(), false);
        let sid = plan.session_id;
        t.commit_finish(sid, pf);
        assert!(!t.sessions[&sid].busy);
        let (plan2, _) = t.plan_ids(prompt_ids, false);
        assert_eq!(plan2.session_id, sid, "partial raw-token session reused in place");
        assert_eq!(plan2.reused, prefilled);
        assert!(plan2.reused > 0);
        assert!(plan2.shared >= MIN_SHARED, "non-zero ends give shared_bytes >= MIN_SHARED");
    }

    #[test]
    fn finish_images_partial_missing_session_and_unsorted_overlapping_spans() {
        let ids: Vec<u32> = (0..40).map(|i| 10 + i).collect();
        let mut t = SessionTable::new(8, 1 << 20);
        assert_eq!(t.finish_images_partial(999, &ids, &[], 20), 0, "missing session is a no-op");

        // Unsorted and overlapping spans: a single pass could leave k inside an earlier span.
        let spans = vec![
            ImageSpanKey { start: 15, rows: 6, hash: 2 }, // 15..21
            ImageSpanKey { start: 5, rows: 4, hash: 1 },  // 5..9
            ImageSpanKey { start: 7, rows: 12, hash: 3 }, // 7..19 (overlaps 5..9 and 15..21)
        ];
        let (plan, _) = t.plan_images(ids.clone(), &spans, false);
        let sid = plan.session_id;
        assert_eq!(t.finish_images_partial(sid, &ids, &spans, 18), 5);
        let s = &t.img_sessions[&sid];
        assert_eq!(s.ids, &ids[..5]);
        assert!(s.spans.is_empty());
        assert!(!s.busy);
    }

}
