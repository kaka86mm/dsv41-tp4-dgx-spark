//! Client side of the rank-0 socket: one connection, many requests multiplexed by req_id.
//! Reconnects with backoff; requests in flight when the connection drops end with an error.

use crate::protocol::{read_frame_limited, Done, DoneReason, Frame, HelloEngine, Submit, Tokens, VERSION, MAX_ENGINE_FRAME};
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncWrite, AsyncWriteExt};
use tokio::net::UnixStream;
use tokio::sync::mpsc::error::TrySendError;
use tokio::sync::{mpsc, watch};

#[derive(Debug)]
pub enum Event {
    Tokens(Tokens),
    Done(Done),
}

const EVENT_QUEUE: usize = 1024;
const MAX_PENDING_RELEASES: usize = 4096;

struct Pending {
    tx: Option<mpsc::Sender<Event>>,
    n_top: u32,
    cancelled: bool,
}

/// A writer queue of frames waiting for the engine socket. Bounded so that an engine that stops
/// reading cannot make the front-end buffer frames without end.
const WRITE_QUEUE: usize = 4096;

#[derive(Default)]
struct Conn {
    tx: Option<mpsc::Sender<Vec<u8>>>,
    pending: HashMap<u64, Pending>,
    pending_releases: VecDeque<u64>,
}

impl Conn {
    /// Retry the Release frames that did not fit the writer queue earlier.
    fn flush_releases(&mut self) {
        let Some(tx) = self.tx.clone() else {
            self.pending_releases.clear();
            return;
        };
        while let Some(&sid) = self.pending_releases.front() {
            let Ok(bytes) = (Frame::Release { session_id: sid }).try_encode() else {
                self.pending_releases.pop_front();
                continue;
            };
            match tx.try_send(bytes) {
                Ok(()) => {
                    self.pending_releases.pop_front();
                }
                Err(TrySendError::Full(_)) => break,
                Err(TrySendError::Closed(_)) => {
                    self.pending_releases.clear();
                    self.tx = None;
                    break;
                }
            }
        }
    }

    fn send(&mut self, f: Frame) {
        let release_sid = match &f {
            Frame::Release { session_id } => Some(*session_id),
            _ => None,
        };
        self.flush_releases();
        let Ok(bytes) = f.try_encode() else { return };
        let Some(tx) = self.tx.clone() else {
            self.pending_releases.clear();
            return;
        };
        match tx.try_send(bytes) {
            Ok(()) => self.flush_releases(),
            Err(TrySendError::Full(_)) => {
                if let Some(sid) = release_sid {
                    if self.pending_releases.len() >= MAX_PENDING_RELEASES {
                        self.pending_releases.pop_front();
                    }
                    self.pending_releases.push_back(sid);
                }
            }
            Err(TrySendError::Closed(_)) => {
                self.tx = None;
                self.pending_releases.clear();
            }
        }
    }
}

struct Inner {
    path: PathBuf,
    conn: Mutex<Conn>,
    next_req: AtomicU64,
    info: watch::Sender<Option<HelloEngine>>,
    /// Incremented each time a new connection completes the HELLO handshake.
    epoch: AtomicU64,
}

#[derive(Clone)]
pub struct EngineClient {
    inner: Arc<Inner>,
}

impl EngineClient {
    /// Start connecting to the engine socket (in the background, forever).
    pub fn start(path: PathBuf) -> EngineClient {
        let (info, _) = watch::channel(None);
        let inner = Arc::new(Inner {
            path,
            conn: Mutex::new(Conn::default()),
            next_req: AtomicU64::new(1),
            info,
            epoch: AtomicU64::new(0),
        });
        tokio::spawn(run(inner.clone()));
        EngineClient { inner }
    }

    /// The engine's HELLO while connected.
    pub fn info(&self) -> Option<HelloEngine> {
        self.inner.info.borrow().clone()
    }

    /// Counts completed engine connections (HELLO handshakes): a new value means the engine was
    /// restarted and any session ids it held are stale.
    pub fn epoch(&self) -> u64 {
        self.inner.epoch.load(Ordering::Acquire)
    }

    pub async fn wait_connected(&self, timeout: Duration) -> Option<HelloEngine> {
        let mut rx = self.inner.info.subscribe();
        let _ = tokio::time::timeout(timeout, rx.wait_for(|i| i.is_some())).await;
        self.info()
    }

    /// Send a request (its req_id is assigned here). Events arrive on the receiver; the last one is
    /// always Done.
    pub fn submit(&self, s: Submit) -> Result<(u64, mpsc::Receiver<Event>), String> {
        self.submit_for_epoch(s, None)
    }

    /// Submit only if the engine is still in `expected_epoch` when the request is handed off.
    pub fn submit_for_epoch(&self, mut s: Submit, expected_epoch: Option<u64>) -> Result<(u64, mpsc::Receiver<Event>), String> {
        s.req_id = self.inner.next_req.fetch_add(1, Ordering::Relaxed);
        let req_id = s.req_id;
        let n_top = if s.flags & crate::protocol::FLAG_LOGPROBS != 0 { s.n_top_logprobs.min(20) } else { 0 };
        s.n_top_logprobs = n_top;
        // Encode before taking the connection lock: a request with images carries megabytes of rows
        // here, and the lock must cover only the pending slot and the hand-off to the writer queue.
        let bytes = Frame::Submit(s).try_encode()?;
        let (tx, rx) = mpsc::channel(EVENT_QUEUE);
        let mut c = self.inner.conn.lock().unwrap_or_else(|e| e.into_inner());
        if expected_epoch.is_some_and(|e| self.inner.epoch.load(Ordering::Acquire) != e) {
            return Err("engine restarted during request preparation".into());
        }
        c.flush_releases();
        let wtx = c.tx.clone().ok_or("engine not connected")?;
        c.pending.insert(req_id, Pending { tx: Some(tx), n_top, cancelled: false });
        match wtx.try_send(bytes) {
            Ok(()) => {
                c.flush_releases();
                Ok((req_id, rx))
            }
            Err(TrySendError::Full(_)) => {
                c.pending.remove(&req_id);
                Err("engine send queue is full".into())
            }
            Err(TrySendError::Closed(_)) => {
                c.pending.remove(&req_id);
                c.tx = None;
                c.pending_releases.clear();
                Err("engine not connected".into())
            }
        }
    }

    pub fn cancel(&self, req_id: u64) {
        self.send(Frame::Cancel { req_id });
    }

    pub fn release(&self, session_id: u64) {
        self.send(Frame::Release { session_id });
    }

    fn send(&self, f: Frame) {
        self.inner.conn.lock().unwrap_or_else(|e| e.into_inner()).send(f);
    }
}

fn fail_pending(inner: &Arc<Inner>) {
    inner.info.send_replace(None);
    let pending = {
        let mut c = inner.conn.lock().unwrap_or_else(|e| e.into_inner());
        c.tx = None;
        c.pending_releases.clear();
        std::mem::take(&mut c.pending)
    };
    for (req_id, p) in pending {
        if let Some(tx) = p.tx {
            let _ = tx.try_send(Event::Done(Done {
                req_id,
                reason: DoneReason::Error,
                prompt_tokens: 0,
                cached_tokens: 0,
                completion_tokens: 0,
                queue_us: 0,
                prefill_us: 0,
                decode_us: 0,
                prefilled_tokens: 0,
                error: "engine connection lost".into(),
            }));
        }
    }
}

async fn run(inner: Arc<Inner>) {
    let mut backoff = Duration::from_millis(100);
    let mut logged_down = false;
    loop {
        match UnixStream::connect(&inner.path).await {
            Ok(stream) => {
                backoff = Duration::from_millis(100);
                logged_down = false;
                match connection(&inner, stream).await {
                    Ok(()) => eprintln!("engine: connection closed"),
                    Err(e) => eprintln!("engine: connection lost: {e}"),
                }
                fail_pending(&inner);
            }
            Err(e) => {
                if !logged_down {
                    eprintln!("engine: cannot connect to {}: {e}; retrying", inner.path.display());
                    logged_down = true;
                }
            }
        }
        tokio::time::sleep(backoff).await;
        backoff = (backoff * 2).min(Duration::from_secs(2));
    }
}

async fn connection(inner: &Arc<Inner>, stream: UnixStream) -> Result<(), String> {
    let (rd, wr) = stream.into_split();
    connection_io(inner, rd, wr).await
}

async fn connection_io<Rd, Wr>(inner: &Arc<Inner>, mut rd: Rd, mut wr: Wr) -> Result<(), String>
where
    Rd: AsyncRead + Unpin,
    Wr: AsyncWrite + Unpin + Send + 'static,
{
    let hello = tokio::time::timeout(Duration::from_secs(10), async {
        wr.write_all(&Frame::Hello { version: VERSION }.encode()).await.map_err(|e| e.to_string())?;
        let (ty, p) = read_frame_limited(&mut rd, MAX_ENGINE_FRAME).await.map_err(|e| e.to_string())?.ok_or("closed before HELLO")?;
        Frame::decode(ty, &p, |_| 0)
    })
    .await
    .map_err(|_| "handshake timed out".to_string())??;
    let hello = match hello {
        Frame::HelloEngine(h) => h,
        f => return Err(format!("expected HELLO, got {f:?}")),
    };
    if hello.version != VERSION {
        return Err(format!("engine speaks protocol version {}, we speak {VERSION}", hello.version));
    }
    eprintln!(
        "engine: connected to {} ({}; context {}, vocab {}, eos {}, {} sessions)",
        inner.path.display(),
        hello.name,
        hello.max_context,
        hello.vocab_size,
        hello.eos_id,
        hello.max_sessions
    );
    let (tx, mut rx) = mpsc::channel::<Vec<u8>>(WRITE_QUEUE);
    inner.epoch.fetch_add(1, Ordering::Release);
    inner.conn.lock().unwrap_or_else(|e| e.into_inner()).tx = Some(tx);
    inner.info.send_replace(Some(hello));
    let mut writer = tokio::spawn(async move {
        while let Some(b) = rx.recv().await {
            wr.write_all(&b).await.map_err(|e| e.to_string())?;
        }
        Ok::<(), String>(())
    });
    let result = loop {
        tokio::select! {
            // A write failure ends the connection at once; otherwise the reader would stay blocked
            // on a peer that never answers and the client would keep a dead connection (and its
            // pending requests) forever.
            w = &mut writer => {
                break match w {
                    Ok(Ok(())) => Ok(()),
                    Ok(Err(e)) => Err(format!("engine write failed: {e}")),
                    Err(e) => Err(format!("engine writer task failed: {e}")),
                };
            }
            r = read_frame_limited(&mut rd, MAX_ENGINE_FRAME) => {
                let (ty, p) = match r {
                    Ok(Some(f)) => f,
                    Ok(None) => break Ok(()),
                    Err(e) => break Err(e.to_string()),
                };
                let frame = {
                    let c = inner.conn.lock().unwrap_or_else(|e| e.into_inner());
                    Frame::decode(ty, &p, |id| c.pending.get(&id).map_or(0, |p| p.n_top))
                };
                match frame {
                    Ok(Frame::Tokens(t)) => {
                        let mut c = inner.conn.lock().unwrap_or_else(|e| e.into_inner());
                        let wtx = c.tx.clone();
                        let cancel_bytes = Frame::Cancel { req_id: t.req_id }.try_encode().ok();
                        if let Some(p) = c.pending.get_mut(&t.req_id) {
                            let mut overflow = false;
                            if let Some(tx) = p.tx.as_ref() {
                                match tx.try_send(Event::Tokens(t)) {
                                    Ok(()) => {}
                                    Err(TrySendError::Full(_)) | Err(TrySendError::Closed(_)) => overflow = true,
                                }
                            } else {
                                overflow = true;
                            }
                            if overflow {
                                // Keep the lightweight pending entry (with n_top) until Done so the
                                // engine's frames still decode cleanly, and ask it to stop generating.
                                p.tx = None;
                                if !p.cancelled {
                                    p.cancelled = true;
                                    match (&wtx, &cancel_bytes) {
                                        (Some(wtx), Some(bytes)) => {
                                            if matches!(wtx.try_send(bytes.clone()), Err(TrySendError::Full(_))) {
                                                // Writer queue full: retry Cancel on the next Tokens frame.
                                                p.cancelled = false;
                                            }
                                        }
                                        _ => p.cancelled = false,
                                    }
                                }
                            }
                        }
                    }
                    Ok(Frame::Done(d)) => {
                        let p = inner.conn.lock().unwrap_or_else(|e| e.into_inner()).pending.remove(&d.req_id);
                        if let Some(p) = p {
                            if let Some(tx) = p.tx {
                                let _ = tx.try_send(Event::Done(d));
                            }
                        }
                    }
                    Ok(f) => break Err(format!("unexpected frame from engine: {f:?}")),
                    Err(e) => break Err(e),
                }
            }
        }
    };
    writer.abort();
    // A write failure or a closed socket ends the connection: clear the HELLO and fail every
    // pending request at once, so no caller waits on a dead half-closed connection.
    fail_pending(inner);
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{read_frame, FLAG_LOGPROBS, T_HELLO};
    use std::pin::Pin;
    use std::task::{Context, Poll};
    use tokio::io::{ReadHalf, WriteHalf};

    struct FailAfterFirstWrite {
        inner: Wr,
        fail: bool,
    }

    impl AsyncWrite for FailAfterFirstWrite {
        fn poll_write(mut self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &[u8]) -> Poll<std::io::Result<usize>> {
            if self.fail {
                return Poll::Ready(Err(std::io::Error::new(std::io::ErrorKind::BrokenPipe, "writer failed")));
            }
            let this = &mut *self;
            match Pin::new(&mut this.inner).poll_write(cx, buf) {
                Poll::Ready(Ok(n)) => {
                    this.fail = true;
                    Poll::Ready(Ok(n))
                }
                other => other,
            }
        }
        fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
            if self.fail {
                return Poll::Ready(Ok(()));
            }
            Pin::new(&mut self.inner).poll_flush(cx)
        }
        fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
            Pin::new(&mut self.inner).poll_shutdown(cx)
        }
    }

    type Wr = WriteHalf<tokio::io::DuplexStream>;
    type Rd = ReadHalf<tokio::io::DuplexStream>;

    fn submit_req(prompt: Vec<u32>, flags: u32, n_top_logprobs: u32) -> Submit {
        Submit {
            req_id: 0,
            session_id: 1,
            base_session_id: 0,
            seed: 0,
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            max_new_tokens: 4,
            flags,
            n_top_logprobs,
            prefix_hint: 0,
            stop_ids: Vec::new(),
            prompt,
            images: None,
            prediction: Vec::new(),
        }
    }

    #[tokio::test]
    async fn write_failure_exits_the_connection_clears_info_and_fails_pending() {
        let (info, _) = watch::channel(None);
        let inner = Arc::new(Inner {
            path: PathBuf::new(),
            conn: Mutex::new(Conn::default()),
            next_req: AtomicU64::new(1),
            info,
            epoch: AtomicU64::new(0),
        });
        let client = EngineClient { inner: inner.clone() };
        let (client_io, mut server_io) = tokio::io::duplex(4096);
        let (rd, wr): (Rd, Wr) = tokio::io::split(client_io);
        let hello = HelloEngine {
            version: VERSION,
            max_context: 128,
            vocab_size: 32,
            eos_id: 1,
            max_sessions: 4,
            name: "fake".into(),
        };
        let server = tokio::spawn(async move {
            server_io.write_all(&Frame::HelloEngine(hello).encode()).await.unwrap();
            let (ty, p) = read_frame(&mut server_io).await.unwrap().unwrap();
            assert_eq!(ty, T_HELLO);
            assert!(matches!(Frame::decode(ty, &p, |_| 0).unwrap(), Frame::Hello { .. }));
            // Never answer and never close: the reader is blocked, so only a writer failure can
            // end connection_io.
            tokio::time::sleep(Duration::from_secs(10)).await;
        });
        let conn = tokio::spawn({
            let inner = inner.clone();
            async move {
                let wr = FailAfterFirstWrite { inner: wr, fail: false };
                connection_io(&inner, rd, wr).await
            }
        });
        assert!(client.wait_connected(Duration::from_millis(500)).await.is_some(), "handshake completed");
        assert_eq!(client.epoch(), 1);
        let submit = submit_req(vec![1], 0, 0);
        let (_req_id, mut rx) = client.submit(submit).unwrap();
        let ev = tokio::time::timeout(Duration::from_secs(2), rx.recv()).await.expect("write failure ends pending").unwrap();
        match ev {
            Event::Done(d) => assert_eq!(d.reason, DoneReason::Error),
            Event::Tokens(_) => panic!("unexpected tokens"),
        }
        let res = tokio::time::timeout(Duration::from_secs(2), conn).await.expect("connection exits despite blocked reader").unwrap();
        assert!(res.is_err(), "writer failure is reported");
        assert!(client.info().is_none(), "info cleared");
        assert!(client.submit(submit_req(vec![1], 0, 0)).is_err(), "not connected after loss");
        server.abort();
    }

    #[tokio::test]
    async fn slow_receiver_overflows_cancels_and_preserves_n_top_and_connection() {
        let (info, _) = watch::channel(None);
        let inner = Arc::new(Inner {
            path: PathBuf::new(),
            conn: Mutex::new(Conn::default()),
            next_req: AtomicU64::new(1),
            info,
            epoch: AtomicU64::new(0),
        });
        let client = EngineClient { inner: inner.clone() };
        let (client_io, mut server_io) = tokio::io::duplex(1 << 20);
        let (rd, wr): (Rd, Wr) = tokio::io::split(client_io);
        let hello = HelloEngine {
            version: VERSION,
            max_context: 128,
            vocab_size: 32,
            eos_id: 1,
            max_sessions: 4,
            name: "fake".into(),
        };
        let (cancel_seen_tx, cancel_seen_rx) = tokio::sync::oneshot::channel::<()>();
        let server = tokio::spawn(async move {
            server_io.write_all(&Frame::HelloEngine(hello).encode()).await.unwrap();
            let (ty, _p) = read_frame(&mut server_io).await.unwrap().unwrap();
            assert_eq!(ty, T_HELLO);
            let (ty, p) = read_frame(&mut server_io).await.unwrap().unwrap();
            assert_eq!(ty, crate::protocol::T_SUBMIT);
            let Frame::Submit(s) = Frame::decode(ty, &p, |_| 0).unwrap() else { panic!("expected SUBMIT") };
            let req_id = s.req_id;
            for i in 0..(EVENT_QUEUE as u32 + 76) {
                let t = Tokens { req_id, ids: vec![i], logprobs: Some(vec![-0.1]), top: Some(vec![(1, -0.1), (2, -0.2)]) };
                server_io.write_all(&Frame::Tokens(t).encode()).await.unwrap();
            }
            let mut got_cancel = false;
            for _ in 0..10 {
                let (ty, p) = read_frame(&mut server_io).await.unwrap().unwrap();
                if let Frame::Cancel { req_id: rid } = Frame::decode(ty, &p, |_| 0).unwrap() {
                    assert_eq!(rid, req_id);
                    got_cancel = true;
                    break;
                }
            }
            assert!(got_cancel, "client sends Cancel after the receiver overflows");
            let _ = cancel_seen_tx.send(());
            // More top-bearing tokens after the overflow: decoding them requires the pending
            // request's n_top to be preserved until Done.
            for _ in 0..3 {
                let t = Tokens { req_id, ids: vec![7], logprobs: Some(vec![-0.1]), top: Some(vec![(1, -0.1), (2, -0.2)]) };
                server_io.write_all(&Frame::Tokens(t).encode()).await.unwrap();
            }
            let done = Done {
                req_id,
                reason: DoneReason::Length,
                prompt_tokens: 1,
                cached_tokens: 0,
                completion_tokens: 3,
                queue_us: 0,
                prefill_us: 0,
                decode_us: 0,
                prefilled_tokens: 0,
                error: String::new(),
            };
            server_io.write_all(&Frame::Done(done).encode()).await.unwrap();
            // A second request succeeds on the same connection.
            let (ty, p) = read_frame(&mut server_io).await.unwrap().unwrap();
            assert_eq!(ty, crate::protocol::T_SUBMIT);
            let Frame::Submit(s2) = Frame::decode(ty, &p, |_| 0).unwrap() else { panic!("expected SUBMIT") };
            let t = Tokens { req_id: s2.req_id, ids: vec![9], logprobs: None, top: None };
            server_io.write_all(&Frame::Tokens(t).encode()).await.unwrap();
            let done2 = Done {
                req_id: s2.req_id,
                reason: DoneReason::Stop,
                prompt_tokens: 1,
                cached_tokens: 0,
                completion_tokens: 1,
                queue_us: 0,
                prefill_us: 0,
                decode_us: 0,
                prefilled_tokens: 0,
                error: String::new(),
            };
            server_io.write_all(&Frame::Done(done2).encode()).await.unwrap();
            server_io
        });
        let conn = tokio::spawn({
            let inner = inner.clone();
            async move { connection_io(&inner, rd, wr).await }
        });
        assert!(client.wait_connected(Duration::from_millis(500)).await.is_some(), "handshake completed");
        let (req_id, mut rx) = client.submit(submit_req(vec![1], FLAG_LOGPROBS, 2)).unwrap();
        assert_eq!(req_id, 1);
        tokio::time::timeout(Duration::from_secs(5), cancel_seen_rx).await.expect("cancel observed").unwrap();
        assert!(client.info().is_some(), "connection stays alive after receiver overflow");
        let mut tokens = 0usize;
        while let Ok(ev) = rx.try_recv() {
            if let Event::Tokens(_) = ev {
                tokens += 1;
            }
        }
        assert_eq!(tokens, EVENT_QUEUE, "the bounded receiver held exactly EVENT_QUEUE events");
        let (req_id2, mut rx2) = client.submit(submit_req(vec![2], 0, 0)).unwrap();
        assert_eq!(req_id2, 2);
        let mut got_tokens = false;
        let mut got_done = false;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while tokio::time::Instant::now() < deadline && !got_done {
            match tokio::time::timeout(Duration::from_millis(200), rx2.recv()).await {
                Ok(Some(Event::Tokens(t))) => {
                    assert_eq!(t.ids, vec![9]);
                    got_tokens = true;
                }
                Ok(Some(Event::Done(d))) => {
                    assert_eq!(d.reason, DoneReason::Stop);
                    got_done = true;
                }
                Ok(None) => panic!("second stream closed early"),
                Err(_) => {}
            }
        }
        assert!(got_tokens && got_done, "second request completed on the same connection");
        drop(server.await.unwrap());
        let res = tokio::time::timeout(Duration::from_secs(2), conn).await.expect("connection exits").unwrap();
        assert!(res.is_ok(), "connection still healthy: {res:?}");
    }

    #[tokio::test]
    async fn submit_for_epoch_rejects_stale_epoch() {
        let (tx, _rx) = mpsc::channel(16);
        let mut conn = Conn::default();
        conn.tx = Some(tx);
        let (info, _) = watch::channel(None);
        let inner = Arc::new(Inner {
            path: PathBuf::new(),
            conn: Mutex::new(conn),
            next_req: AtomicU64::new(1),
            info,
            epoch: AtomicU64::new(5),
        });
        let client = EngineClient { inner };
        assert_eq!(client.epoch(), 5);
        let err = client.submit_for_epoch(submit_req(vec![1], 0, 0), Some(4)).unwrap_err();
        assert!(err.contains("restarted"), "{err}");
        assert!(client.submit_for_epoch(submit_req(vec![1], 0, 0), Some(5)).is_ok());
    }
}
