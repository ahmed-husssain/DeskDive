use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
    time::Duration,
};

use deskdive::models::{BrainEvent, BrainInput, Ctx, ModelError, ProfileConfig, brain};
use futures::{SinkExt, StreamExt, TryStreamExt, stream};
use rustls::ServerConfig;
use rustls_pki_types::{CertificateDer, PrivateKeyDer, pem::PemObject};
use serde_json::json;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
    time::Instant,
};
use tokio_rustls::TlsAcceptor;
use tokio_tungstenite::{accept_async, tungstenite::Message};

static SSL_CERT_ENV_LOCK: Mutex<()> = Mutex::new(());

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name)
}

fn context() -> Ctx {
    Ctx {
        session_id: "private-ca-test".into(),
        generation_id: 1,
        deadline: Instant::now() + Duration::from_secs(5),
        cancellation_token: Default::default(),
    }
}

#[allow(deprecated)]
fn tls_acceptor() -> TlsAcceptor {
    let cert_pem = include_bytes!("fixtures/localhost_cert.pem");
    let key_pem = include_bytes!("fixtures/localhost_key.pem");
    let certs: Vec<CertificateDer<'static>> = CertificateDer::pem_slice_iter(cert_pem)
        .collect::<Result<Vec<_>, _>>()
        .expect("valid localhost_cert.pem");
    let key = PrivateKeyDer::from_pem_slice(key_pem).expect("valid localhost_key.pem");
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let config = ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .expect("valid TLS protocol versions")
        .with_no_client_auth()
        .with_single_cert(certs, key)
        .expect("valid server cert and key");
    TlsAcceptor::from(Arc::new(config))
}

async fn spawn_https_server() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let acceptor = tls_acceptor();
    let body = json!({
        "id": "chatcmpl-test",
        "choices": [{
            "message": { "role": "assistant", "content": "ok" },
            "finish_reason": "stop"
        }]
    })
    .to_string();
    tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            let acceptor = acceptor.clone();
            let body = body.clone();
            tokio::spawn(async move {
                let Ok(mut tls) = acceptor.accept(stream).await else {
                    return;
                };
                let mut buf = [0_u8; 4096];
                let _ = tls.read(&mut buf).await;
                let response = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = tls.write_all(response.as_bytes()).await;
                let _ = tls.shutdown().await;
            });
        }
    });
    port
}

async fn spawn_wss_server() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let acceptor = tls_acceptor();
    tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            let acceptor = acceptor.clone();
            tokio::spawn(async move {
                let Ok(tls) = acceptor.accept(stream).await else {
                    return;
                };
                let Ok(mut ws) = accept_async(tls).await else {
                    return;
                };
                if let Some(Ok(_setup)) = ws.next().await {
                    let _ = ws
                        .send(Message::Text(json!({"setupComplete": {}}).to_string().into()))
                        .await;
                }
                if let Some(Ok(_turn)) = ws.next().await {
                    let _ = ws
                        .send(Message::Text(
                            json!({
                                "serverContent": {
                                    "modelTurn": { "parts": [{ "text": "ok" }] },
                                    "turnComplete": true
                                }
                            })
                            .to_string()
                            .into(),
                        ))
                        .await;
                }
            });
        }
    });
    port
}

struct ScopedSslCertFile {
    prev: Option<std::ffi::OsString>,
}

impl ScopedSslCertFile {
    fn set(path: &std::path::Path) -> Self {
        let prev = std::env::var_os("SSL_CERT_FILE");
        // Safety: callers hold `SSL_CERT_ENV_LOCK` for the duration of the test.
        unsafe { std::env::set_var("SSL_CERT_FILE", path) };
        Self { prev }
    }
}

impl Drop for ScopedSslCertFile {
    fn drop(&mut self) {
        match &self.prev {
            Some(value) => unsafe { std::env::set_var("SSL_CERT_FILE", value) },
            None => unsafe { std::env::remove_var("SSL_CERT_FILE") },
        }
    }
}

fn https_profile(port: u16) -> ProfileConfig {
    ProfileConfig {
        adapter: "deepseek-chat".into(),
        model: Some("fixture".into()),
        api_key_env: None,
        endpoint: Some(format!("https://localhost:{port}/v1")),
        thinking: None,
        reasoning_effort: None,
    }
}

fn wss_profile(port: u16) -> ProfileConfig {
    ProfileConfig {
        adapter: "gemini-live".into(),
        model: Some("fixture".into()),
        api_key_env: None,
        endpoint: Some(format!("wss://localhost:{port}/ws")),
        thinking: None,
        reasoning_effort: None,
    }
}

#[tokio::test]
async fn https_rejects_untrusted_private_ca_without_ssl_cert_file() {
    let _guard = SSL_CERT_ENV_LOCK.lock().unwrap();
    let port = spawn_https_server().await;
    let model = brain::build(&https_profile(port), Some("test-key")).expect("valid HTTPS profile");
    let err = model
        .open(context(), stream::iter(vec![BrainInput::Text("ping".into())]).boxed())
        .try_collect::<Vec<_>>()
        .await
        .expect_err("untrusted private CA must fail HTTPS TLS verification");
    assert!(matches!(err, ModelError::Transport(_)));
}

#[tokio::test]
async fn wss_rejects_untrusted_private_ca_without_ssl_cert_file() {
    let _guard = SSL_CERT_ENV_LOCK.lock().unwrap();
    let port = spawn_wss_server().await;
    let model = brain::build(&wss_profile(port), Some("test-key")).expect("valid WSS profile");
    let err = model
        .open(context(), stream::iter(vec![BrainInput::Text("ping".into())]).boxed())
        .try_collect::<Vec<_>>()
        .await
        .expect_err("untrusted private CA must fail WSS TLS handshake");
    assert!(matches!(err, ModelError::Transport(_)));
}

#[tokio::test]
#[ignore = "requires rustls-tls-native-roots (v0.4.0, #75)"]
async fn https_trusts_private_ca_via_ssl_cert_file() {
    let _guard = SSL_CERT_ENV_LOCK.lock().unwrap();
    let _env = ScopedSslCertFile::set(&fixture_path("private_ca.pem"));
    let port = spawn_https_server().await;
    let model = brain::build(&https_profile(port), Some("test-key")).expect("valid HTTPS profile");
    let events = model
        .open(context(), stream::iter(vec![BrainInput::Text("ping".into())]).boxed())
        .try_collect::<Vec<_>>()
        .await
        .expect("HTTPS request should trust private CA from SSL_CERT_FILE");
    assert!(
        events
            .iter()
            .any(|event| matches!(event, BrainEvent::TextDelta(t) if t == "ok"))
    );
}

#[tokio::test]
#[ignore = "requires native CA roots for tokio-tungstenite (v0.4.0, #75)"]
async fn wss_trusts_private_ca_via_ssl_cert_file() {
    let _guard = SSL_CERT_ENV_LOCK.lock().unwrap();
    let _env = ScopedSslCertFile::set(&fixture_path("private_ca.pem"));
    let port = spawn_wss_server().await;
    let model = brain::build(&wss_profile(port), Some("test-key")).expect("valid WSS profile");
    let events = model
        .open(context(), stream::iter(vec![BrainInput::Text("ping".into())]).boxed())
        .try_collect::<Vec<_>>()
        .await
        .expect("WSS connection should trust private CA from SSL_CERT_FILE");
    assert!(
        events
            .iter()
            .any(|event| matches!(event, BrainEvent::TextDelta(t) if t == "ok"))
    );
}
