//! Video content parts become timestamped image parts before the normal chat encoding.
use crate::vision::{exchange, MAX_IMAGES};
use serde_json::{json, Map, Value};
use std::time::Duration;

fn is_video(p: &Value) -> bool {
    matches!(p.get("type").and_then(Value::as_str), Some("video_url" | "video" | "input_video"))
}

fn invalid(msg: &str) -> String {
    format!("cannot read the video: {msg}")
}

fn url_host(url: &str) -> Option<&str> {
    let after = url.strip_prefix("http://").or_else(|| url.strip_prefix("https://"))?;
    let auth = after.split(['/', '?', '#']).next().unwrap_or("");
    let hostport = auth.rsplit_once('@').map_or(auth, |(_, h)| h);
    if let Some(rest) = hostport.strip_prefix('[') {
        return rest.find(']').map(|end| &rest[..end]);
    }
    Some(hostport.split(':').next().unwrap_or(""))
}

fn is_non_public_ip(ip: std::net::IpAddr) -> bool {
    use std::net::{IpAddr, Ipv4Addr};
    match ip {
        IpAddr::V4(v) => {
            let o = v.octets();
            v.is_loopback()
                || v.is_private()
                || v.is_link_local()
                || v.is_unspecified()
                || v.is_multicast()
                || v.is_broadcast()
                || (o[0] == 100 && (64..=127).contains(&o[1]))
                || o[0] >= 240
                || (o[0] == 192 && o[1] == 0 && o[2] == 0)
                || (o[0] == 198 && (o[1] == 18 || o[1] == 19))
                || (o[0] == 192 && o[1] == 0 && o[2] == 2)
        }
        IpAddr::V6(v) => {
            v.is_loopback()
                || v.is_unspecified()
                || v.is_multicast()
                || v.is_unicast_link_local()
                || (v.segments()[0] & 0xfe00) == 0xfc00
                || v.to_ipv4_mapped().map_or(false, |m| is_non_public_ip(IpAddr::V4(Ipv4Addr::from(m))))
        }
    }
}

/// Refuse literal private/loopback/link-local/CGNAT/etc. hosts before any fetch can happen.
fn reject_non_public_host(url: &str) -> Result<(), String> {
    let Some(host) = url_host(url) else { return Ok(()) };
    let Ok(ip) = host.parse::<std::net::IpAddr>() else { return Ok(()) };
    if is_non_public_ip(ip) {
        return Err(invalid(&format!("video URL host {host} is not a public address")));
    }
    Ok(())
}

/// The most videos one request may forward to the encoder.
const MAX_VIDEOS: usize = 8;

/// A video part sanitised to the four keys the encoder understands. Everything else a client sends
/// (paths, headers, local filenames, ...) is dropped here, before it can reach the fetch path.
fn record(p: &Value) -> Result<Value, String> {
    let source = p.get("video_url").or_else(|| p.get("video")).unwrap_or(p);
    let obj = match source {
        Value::String(s) => return sanitized(None, Some(s.clone()), None, p),
        Value::Object(o) => o,
        _ => return Err(invalid("video_url must contain a URL or a source object")),
    };
    let nested = obj.get("source").and_then(Value::as_object);
    let pick = |key: &str| obj.get(key).or_else(|| nested.and_then(|n| n.get(key)));
    let mut url = None;
    let mut data = None;
    if let Some(v) = pick("url").filter(|v| !v.is_null()) {
        let Some(s) = v.as_str() else { return Err(invalid("video URL must be a string")) };
        url = Some(s.to_string());
    }
    if let Some(v) = pick("data").filter(|v| !v.is_null()) {
        let Some(s) = v.as_str() else { return Err(invalid("video data must be base64 text")) };
        data = Some(s.to_string());
    }
    sanitized(Some(obj), url, data, p)
}

fn sanitized(obj: Option<&Map<String, Value>>, url: Option<String>, data: Option<String>, p: &Value) -> Result<Value, String> {
    let url = match url {
        Some(s) if s.is_empty() => return Err(invalid("video URL must not be empty")),
        Some(s) if !(s.starts_with("data:") || s.starts_with("http://") || s.starts_with("https://")) => {
            return Err(invalid("video URL must be a data: URL or http(s)"));
        }
        Some(s) if s.starts_with("http://") || s.starts_with("https://") => {
            reject_non_public_host(&s)?;
            Some(s)
        }
        other => other,
    };
    let data = match data {
        Some(s) if s.is_empty() => return Err(invalid("video data must not be empty")),
        other => other,
    };
    if url.is_none() && data.is_none() {
        return Err(invalid("video part needs a URL or base64 data"));
    }
    let mut r = Map::new();
    if let Some(u) = url {
        r.insert("url".into(), json!(u));
    }
    if let Some(d) = data {
        r.insert("data".into(), json!(d));
    }
    if let Some(n) = obj.and_then(|o| o.get("max_frames")).or_else(|| p.get("max_frames")).filter(|v| !v.is_null()) {
        if !n.as_u64().map_or(false, |n| (1..=MAX_IMAGES as u64).contains(&n)) {
            return Err(invalid("max_frames must be an integer between 1 and 100"));
        }
        r.insert("max_frames".into(), n.clone());
    }
    if let Some(d) = obj.and_then(|o| o.get("detail")).or_else(|| p.get("detail")).filter(|v| !v.is_null()) {
        let Some(s) = d.as_str() else { return Err(invalid("detail must be a string")) };
        r.insert("detail".into(), json!(s));
    }
    Ok(Value::Object(r))
}

fn collect(content: &Value, videos: &mut Vec<Value>, images: &mut usize) -> Result<(), String> {
    if let Some(parts) = content.as_array() {
        for p in parts {
            if is_video(p) {
                if videos.len() >= MAX_VIDEOS {
                    return Err(invalid("at most 8 videos per request"));
                }
                videos.push(record(p)?);
            } else if matches!(p.get("type").and_then(Value::as_str), Some("image" | "image_url")) {
                *images += 1;
            } else if p.get("type").and_then(Value::as_str) == Some("tool_result") {
                collect(&p["content"], videos, images)?;
            }
        }
    }
    Ok(())
}

fn replacements(reply: &Value, count: usize, budget: usize) -> Result<Vec<Vec<Value>>, String> {
    if reply.get("ok").and_then(Value::as_bool) != Some(true) {
        return Err(invalid(reply.get("error").and_then(Value::as_str).unwrap_or("decoder failed")));
    }
    let clips = reply.get("videos").and_then(Value::as_array).ok_or("video encoder: missing videos")?;
    if clips.len() != count {
        return Err("video encoder: wrong number of videos".into());
    }
    let mut total = 0;
    let mut out = Vec::new();
    for (i, clip) in clips.iter().enumerate() {
        let duration = clip["duration"].as_f64().filter(|v| v.is_finite() && *v > 0.0).ok_or("video encoder: invalid duration")?;
        let frames = clip["frames"].as_array().filter(|f| !f.is_empty()).ok_or("video encoder: no frames")?;
        total += frames.len();
        if total > budget {
            return Err("video encoder: too many frames".into());
        }
        let mut parts = vec![json!({"type": "text", "text": format!("[Video {}: duration {duration:.3} seconds]", i + 1)})];
        let mut previous = -1.0;
        for (j, f) in frames.iter().enumerate() {
            let timestamp = f["timestamp"].as_f64().filter(|v| v.is_finite() && *v >= 0.0 && *v >= previous && *v <= duration).ok_or("video encoder: invalid timestamp")?;
            previous = timestamp;
            let url = f["url"].as_str().filter(|u| u.starts_with("data:image/")).ok_or("video encoder: invalid frame")?;
            parts.push(json!({"type": "text", "text": format!("[Video {}, frame {} at {timestamp:.3} seconds]", i + 1, j + 1)}));
            parts.push(json!({"type": "image_url", "image_url": {"url": url}}));
        }
        parts.push(json!({"type": "text", "text": format!("[End of video {}]", i + 1)}));
        out.push(parts);
    }
    Ok(out)
}

fn replace(content: &mut Value, parts: &mut std::vec::IntoIter<Vec<Value>>) {
    if let Some(blocks) = content.as_array_mut() {
        let old = std::mem::take(blocks);
        for mut p in old {
            if is_video(&p) {
                blocks.extend(parts.next().expect("one replacement per collected video"));
            } else {
                if p.get("type").and_then(Value::as_str) == Some("tool_result") {
                    replace(&mut p["content"], parts);
                }
                blocks.push(p);
            }
        }
    }
}

pub async fn expand(req: &mut Value, addr: Option<&str>) -> Result<(), String> {
    let Some(messages) = req.get("messages").and_then(Value::as_array) else { return Ok(()) };
    let (mut videos, mut images) = (Vec::new(), 0);
    for m in messages {
        if !m.is_object() {
            return Err(invalid("messages must be objects"));
        }
        collect(&m["content"], &mut videos, &mut images)?;
    }
    if videos.is_empty() {
        return Ok(());
    }
    let addr = addr.ok_or_else(|| invalid("video input requires a configured vision encoder (--vision-addr)"))?;
    let budget = MAX_IMAGES.saturating_sub(images);
    if videos.len() > budget {
        return Err(invalid("at most 100 images and video frames combined per request"));
    }
    let timeout = Duration::from_secs((90 + 80 * videos.len() as u64).min(300));
    let (reply, _) = exchange(addr, &json!({"videos": videos, "frame_budget": budget}), timeout, 0).await?;
    let mut parts = replacements(&reply, videos.len(), budget)?.into_iter();
    for m in req["messages"].as_array_mut().unwrap() {
        replace(&mut m["content"], &mut parts);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sources_and_limits() {
        assert_eq!(record(&json!({"type":"video_url","video_url":"https://example.com/a.mp4"})).unwrap()["url"], "https://example.com/a.mp4");
        assert_eq!(record(&json!({"type":"video_url","video_url":{"url":"data:video/mp4;base64,AAAA","max_frames":3}})).unwrap()["max_frames"], 3);
        for n in [json!(0), json!(101), json!(true), json!(1.5)] {
            assert!(record(&json!({"type":"video_url","video_url":{"url":"x","max_frames":n}})).is_err());
        }
        assert!(record(&json!({"type":"video_url"})).is_err());
        // only the encoder's safe keys survive; arbitrary client keys are dropped
        let r = record(&json!({"type":"video_url","video_url":{
            "url":"https://example.com/a.mp4","path":"/etc/passwd","headers":{"Authorization":"x"},
            "source":{"url":"http://evil","path":"/etc/shadow"},"max_frames":2,"detail":"low"
        }}))
        .unwrap();
        let o = r.as_object().unwrap();
        assert!(o.keys().all(|k| ["url", "data", "max_frames", "detail"].contains(&k.as_str())), "{r}");
        assert_eq!(r["url"], "https://example.com/a.mp4");
        assert_eq!(r["max_frames"], 2);
        assert_eq!(r["detail"], "low");
        assert!(r.get("path").is_none() && r.get("headers").is_none() && r.get("source").is_none());
        // an empty or unsupported URL is refused, not forwarded
        assert!(record(&json!({"type":"video_url","video_url":{"url":""}})).is_err());
        assert!(record(&json!({"type":"video_url","video_url":{"url":"file:///etc/passwd"}})).is_err());
        // literal private/loopback/link-local/CGNAT hosts are refused before fetch (SSRF guard)
        for host in ["127.0.0.1", "10.220.0.2", "192.168.1.10", "169.254.169.254", "[::1]", "0.0.0.0", "100.64.0.1"] {
            let url = format!("http://{host}/clip.mp4");
            let err = record(&json!({"type":"video_url","video_url":{"url":url}})).unwrap_err();
            assert!(err.contains("not a public address"), "{host}: {err}");
        }
        assert!(record(&json!({"type":"video_url","video_url":{"url":"https://8.8.8.8/a.mp4"}})).is_ok());
    }

    #[test]
    fn timestamped_frames_keep_content_order() {
        let reply = json!({"ok":true,"videos":[{"duration":2.0,"frames":[{"timestamp":0.0,"url":"data:image/jpeg;base64,AA"},{"timestamp":1.0,"url":"data:image/jpeg;base64,BB"}]}]});
        let mut parts = replacements(&reply, 1, 2).unwrap().into_iter();
        let mut content = json!([{"type":"text","text":"before"},{"type":"video_url","video_url":"x"},{"type":"text","text":"after"}]);
        replace(&mut content, &mut parts);
        assert_eq!(content[0]["text"], "before");
        assert!(content[2]["text"].as_str().unwrap().contains("0.000 seconds"));
        assert!(content[4]["text"].as_str().unwrap().contains("1.000 seconds"));
        assert_eq!(content.as_array().unwrap().last().unwrap()["text"], "after");
        assert!(replacements(&reply, 1, 1).is_err());
    }

    /// A clip's frames are held against the rows in flight (--max-image-rows-in-flight) like still
    /// images, 1100 rows a frame until the encoder has said what they take; text is not counted.
    #[test]
    fn video_frames_count_against_the_rows_in_flight() {
        use crate::server::{hold_image_rows, prepare};
        let frames: Vec<Value> = (0..8).map(|i| json!({"timestamp": i as f64, "url": "data:image/jpeg;base64,AA"})).collect();
        let reply = json!({"ok": true, "videos": [{"duration": 8.0, "frames": frames}]});
        let mut parts = replacements(&reply, 1, 100).unwrap().into_iter();
        let still = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}});
        let mut content = json!([{"type": "video_url", "video_url": "x"}, still, {"type": "text", "text": "what happens?"}]);
        replace(&mut content, &mut parts);
        let mut cfg = crate::server::tests::cfg();
        cfg.vision_addr = Some("127.0.0.1:18950".into());
        let budget = crate::vision::RowsInFlight::new(2 * 9 * 1100);
        let request = json!({"messages": [{"role": "user", "content": content}]});
        let mut a = prepare(&cfg, &request).unwrap();
        assert_eq!(a.images.len(), 9, "8 frames and the still");
        assert!(hold_image_rows(&cfg, &budget, &mut a).is_ok());
        assert_eq!(budget.in_flight(), 9 * 1100);
        let mut b = prepare(&cfg, &request).unwrap();
        assert!(hold_image_rows(&cfg, &budget, &mut b).is_ok());
        // a third clip does not fit while the two are in flight: 429 with the frames named
        let mut c = prepare(&cfg, &request).unwrap();
        let refusal = hold_image_rows(&cfg, &budget, &mut c).unwrap_err();
        assert_eq!(refusal.status(), 429);
        assert_eq!(refusal.headers()["retry-after"], "5");
        drop(a);
        assert!(hold_image_rows(&cfg, &budget, &mut c).is_ok());
    }

    /// A clip's frames become image parts, so they count against the cap on a request's image rows
    /// (--max-image-rows) exactly as still images do, together with them.
    #[tokio::test]
    async fn video_frames_count_against_the_row_cap() {
        use crate::vision::tests::{fake_encoder, reply_with_rows};
        use crate::vision::{encode, is_request_error, DEFAULT_MAX_IMAGE_ROWS};
        let t = Duration::from_secs(20);
        // a clip of 32 frames next to 30 still images
        let frames: Vec<Value> = (0..32).map(|i| json!({"timestamp": i as f64, "url": "data:image/jpeg;base64,AA"})).collect();
        let (addr, enc) = fake_encoder(json!({"ok": true, "videos": [{"duration": 32.0, "frames": frames}]}), true).await;
        let still = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}});
        let mut content = vec![json!({"type": "video_url", "video_url": "https://example.com/a.mp4"})];
        content.extend(vec![still; 30]);
        content.push(json!({"type": "text", "text": "what happens?"}));
        let mut r = json!({"messages": [{"role": "user", "content": content}]});
        expand(&mut r, Some(&addr)).await.unwrap();
        assert_eq!(enc.await.unwrap()["frame_budget"], 70, "the clip may use the images the request has not used");
        // every frame is an image part now, in the request's order: 32 frames, then the 30 images
        let records: Vec<Value> = r["messages"][0]["content"].as_array().unwrap().iter().filter(|p| p["type"] == "image_url").map(|p| p["image_url"].clone()).collect();
        assert_eq!(records.len(), 62);
        assert!(records[0]["url"].as_str().unwrap().starts_with("data:image/jpeg") && records[61]["url"].as_str().unwrap().starts_with("data:image/png"));
        // 32 frames of 383 rows and 30 full-size images of 994 are 42,076 rows: refused, with no row read
        let rows: Vec<u32> = [vec![383u32; 32], vec![994; 30]].concat();
        let (addr, _enc) = fake_encoder(reply_with_rows(&rows), false).await;
        let e = encode(&addr, &records, t, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert_eq!(e, "at most 40000 image tokens per request (--max-image-rows); the images and video frames of this request take 42076");
        assert!(is_request_error(&e), "answered 400");
        // the frames alone count too: under a cap of 100 rows, 32 frames of 3 rows pass and 34 do not
        let (addr, _enc) = fake_encoder(reply_with_rows(&[3; 32]), true).await;
        assert_eq!(encode(&addr, &records[..32], t, 100).await.unwrap().rows.len(), 32);
        let (addr, _enc) = fake_encoder(reply_with_rows(&[3; 34]), false).await;
        let e = encode(&addr, &records[..34], t, 100).await.unwrap_err();
        assert!(e.starts_with("at most 100 image tokens per request") && e.ends_with("take 102"), "{e}");
    }

    #[tokio::test]
    async fn text_unchanged_and_video_requires_encoder() {
        let mut r = json!({"messages":[{"role":"user","content":"hello"}]});
        let old = r.clone();
        expand(&mut r, None).await.unwrap();
        assert_eq!(r, old);
        r["messages"][0]["content"] = json!([{"type":"video_url","video_url":"https://example.com/a.mp4"}]);
        assert!(expand(&mut r, None).await.unwrap_err().contains("--vision-addr"));
    }
}
