// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! A server on this machine that answers as a test tells it to and keeps
//! what it was asked, and a way to run one test in a process of its own.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// One request as the server read it.
#[derive(Clone, Debug)]
pub(crate) struct Asked {
    pub method: String,
    /// The path and the query, as they stood in the request line.
    pub target: String,
    /// Names in lower case.
    pub headers: Vec<(String, String)>,
}

impl Asked {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(n, _)| n == name).map(|(_, v)| v.as_str())
    }

    /// The query of the target, empty when it has none.
    pub fn query(&self) -> &str {
        self.target.split_once('?').map_or("", |(_, query)| query)
    }
}

/// What the server sends back.
pub(crate) struct Answer {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    /// Send nothing, and hold the connection until the client lets go of it.
    pub silent: bool,
}

impl Answer {
    pub fn status(status: u16) -> Self {
        Answer { status, headers: Vec::new(), body: Vec::new(), silent: false }
    }

    pub fn with(mut self, name: &str, value: impl Into<String>) -> Self {
        self.headers.push((name.to_string(), value.into()));
        self
    }

    pub fn silent() -> Self {
        Answer { silent: true, ..Answer::status(200) }
    }

    /// `object` as a server of files answers for it, with its size to a
    /// request for that and with the bytes of the range a request names.
    pub fn of(object: &[u8], asked: &Asked) -> Self {
        let size = object.len();
        if asked.method == "HEAD" {
            return Answer::status(200).with("content-length", size.to_string());
        }
        let range = asked.header("range").and_then(|r| r.strip_prefix("bytes=")).and_then(|r| r.split_once('-'));
        match range.and_then(|(from, to)| Some((from.parse::<usize>().ok()?, to.parse::<usize>().ok()?))) {
            Some((from, to)) if from <= to && to < size => Answer {
                body: object[from..=to].to_vec(),
                ..Answer::status(206).with("content-range", format!("bytes {from}-{to}/{size}"))
            },
            _ => Answer { body: object.to_vec(), ..Answer::status(200) },
        }
    }
}

/// A server on a port of this machine, until dropped.
pub(crate) struct Server {
    pub port: u16,
    asked: Arc<Mutex<Vec<Asked>>>,
    connections: Arc<AtomicUsize>,
    let_go: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
}

impl Drop for Server {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        // One connection more, for the loop to see that it is over.
        let _ = TcpStream::connect(("127.0.0.1", self.port));
    }
}

impl Server {
    /// Answer every request with what `answer` makes of it.
    ///
    /// `None` where the test cannot use a server of its own, which it then
    /// passes without. That is where a port may not be listened on, and
    /// where the environment names a proxy, which requests to this machine
    /// would be sent to.
    pub fn start(answer: impl Fn(&Asked) -> Answer + Send + Sync + 'static) -> Option<Server> {
        let proxied = ["HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"];
        if let Some(name) = proxied.iter().find(|name| std::env::var_os(name).is_some_and(|v| !v.is_empty())) {
            eprintln!("{name} is set, so this test goes without its server");
            return None;
        }
        let listener = match TcpListener::bind("127.0.0.1:0") {
            Ok(listener) => listener,
            Err(e) => {
                eprintln!("no port to listen on ({e}), so this test goes without its server");
                return None;
            }
        };
        let server = Server {
            port: listener.local_addr().ok()?.port(),
            asked: Arc::default(),
            connections: Arc::default(),
            let_go: Arc::default(),
            stop: Arc::default(),
        };
        let (asked, connections, let_go, stop) =
            (Arc::clone(&server.asked), Arc::clone(&server.connections), Arc::clone(&server.let_go), Arc::clone(&server.stop));
        let answer = Arc::new(answer);
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                if stop.load(Ordering::SeqCst) {
                    break;
                }
                let Ok(stream) = stream else { continue };
                connections.fetch_add(1, Ordering::SeqCst);
                let (asked, let_go, answer) = (Arc::clone(&asked), Arc::clone(&let_go), Arc::clone(&answer));
                std::thread::spawn(move || {
                    let _ = serve(stream, &asked, &let_go, &*answer);
                });
            }
        });
        Some(server)
    }

    /// `path` on this server.
    pub fn url(&self, path: &str) -> String {
        format!("http://127.0.0.1:{}{path}", self.port)
    }

    /// The requests so far, in the order they came.
    pub fn asked(&self) -> Vec<Asked> {
        self.asked.lock().unwrap().clone()
    }

    /// Connections made to the server so far.
    pub fn connections(&self) -> usize {
        self.connections.load(Ordering::SeqCst)
    }

    /// Connections the server held without an answer that the client has let
    /// go of.
    pub fn let_go(&self) -> usize {
        self.let_go.load(Ordering::SeqCst)
    }
}

/// Read one request from `stream` and answer it. Every answer ends its
/// connection, which keeps the server to a few lines.
fn serve(
    stream: TcpStream,
    asked: &Mutex<Vec<Asked>>,
    let_go: &AtomicUsize,
    answer: &(dyn Fn(&Asked) -> Answer + Send + Sync),
) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut line = String::new();
    reader.read_line(&mut line)?;
    let mut words = line.split_whitespace();
    let (Some(method), Some(target)) = (words.next(), words.next()) else { return Ok(()) };
    let mut request = Asked { method: method.to_string(), target: target.to_string(), headers: Vec::new() };
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 || line.trim().is_empty() {
            break;
        }
        if let Some((name, value)) = line.split_once(':') {
            request.headers.push((name.trim().to_ascii_lowercase(), value.trim().to_string()));
        }
    }
    let answer = answer(&request);
    let head = request.method == "HEAD";
    asked.lock().unwrap().push(request);
    if answer.silent {
        // Until the client closes its end.
        let mut rest = Vec::new();
        let _ = reader.read_to_end(&mut rest);
        let_go.fetch_add(1, Ordering::SeqCst);
        return Ok(());
    }
    let mut stream = stream;
    let mut text = format!("HTTP/1.1 {} Answer\r\nconnection: close\r\n", answer.status);
    if !answer.headers.iter().any(|(name, _)| name == "content-length") {
        text.push_str(&format!("content-length: {}\r\n", answer.body.len()));
    }
    for (name, value) in &answer.headers {
        text.push_str(&format!("{name}: {value}\r\n"));
    }
    text.push_str("\r\n");
    stream.write_all(text.as_bytes())?;
    if !head {
        stream.write_all(&answer.body)?;
    }
    stream.flush()
}

/// Wait until `holds` does, for at most `patience`, and say whether it did.
pub(crate) fn wait_for(patience: Duration, mut holds: impl FnMut() -> bool) -> bool {
    let until = Instant::now() + patience;
    loop {
        if holds() {
            return true;
        }
        if Instant::now() >= until {
            return false;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Run the test `name` of this program once more, in a process of its own
/// with `set` in its environment, and say whether it passed. A test that
/// changes what the whole process is, such as into a forked one, does so
/// there, away from the tests that run beside it.
pub(crate) fn alone(name: &str, set: &[(&str, String)]) -> bool {
    let program = std::env::current_exe().expect("the path of the test program");
    let mut run = std::process::Command::new(program);
    run.args(["--exact", name, "--nocapture", "--test-threads=1"]);
    for (key, value) in set {
        run.env(key, value);
    }
    let out = run.output().expect("the test program runs");
    if !out.status.success() {
        eprintln!("{}\n{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    }
    // One test ran, and not none under a name that has changed.
    out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed")
}
