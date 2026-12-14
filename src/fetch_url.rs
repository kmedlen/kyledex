use anyhow::{bail, Context, Result};
use reqwest::blocking::Client;
use reqwest::header::CONTENT_TYPE;
use scraper::{Html, Selector};
use std::net::{IpAddr, ToSocketAddrs};
use std::time::Duration;
use url::Url;

const MAX_WEB_BODY_BYTES: usize = 1024 * 1024;
const MAX_FETCH_TEXT_BYTES: usize = 16 * 1024;

pub fn fetch_url(url: &str) -> Result<String> {
    let parsed = validate_public_url(url)?;

    let client = Client::builder()
        .timeout(Duration::from_secs(15))
        .redirect(reqwest::redirect::Policy::limited(3))
        .user_agent("agent/1.0")
        .build()
        .context("could not build HTTP client")?;

    let response = client
        .get(parsed.clone())
        .send()
        .with_context(|| format!("request failed for {}", parsed))?;

    if !response.status().is_success() {
        bail!("request returned HTTP {}", response.status());
    }

    let content_type = response
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_owned();

    let body = response
        .text()
        .with_context(|| format!("could not read response body for {}", parsed))?;

    if body.len() > MAX_WEB_BODY_BYTES {
        bail!("response body is too large");
    }

    let extracted = if content_type.contains("text/html") {
        extract_readable_text_from_html(&body)
    } else if content_type.starts_with("text/") || content_type.is_empty() {
        body
    } else {
        bail!("unsupported content type: {}", content_type);
    };

    Ok(truncate_fetch_output(format!("URL: {}\n\n{}", parsed, extracted)))
}

fn validate_public_url(url: &str) -> Result<Url> {
    let parsed = Url::parse(url).context("invalid URL")?;

    match parsed.scheme() {
        "http" | "https" => {}
        scheme => bail!("unsupported URL scheme: {}", scheme),
    }

    if !parsed.username().is_empty() || parsed.password().is_some() {
        bail!("URLs with embedded credentials are not allowed");
    }

    let host = parsed.host_str().context("URL must include a host")?;
    block_private_host(host)?;

    Ok(parsed)
}

fn block_private_host(host: &str) -> Result<()> {
    if host.eq_ignore_ascii_case("localhost") {
        bail!("localhost is not allowed");
    }

    let addrs = (host, 80)
        .to_socket_addrs()
        .with_context(|| format!("could not resolve host {}", host))?;

    for addr in addrs {
        if is_blocked_ip(addr.ip()) {
            bail!("host resolves to a blocked IP address");
        }
    }

    Ok(())
}

fn is_blocked_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            v4.is_private()
                || v4.is_loopback()
                || v4.is_link_local()
                || v4.is_broadcast()
                || v4.is_unspecified()
        }
        IpAddr::V6(v6) => {
            v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_unique_local()
                || v6.is_unicast_link_local()
        }
    }
}

fn extract_readable_text_from_html(html: &str) -> String {
    let document = Html::parse_document(html);
    let title_selector = Selector::parse("title").unwrap();
    let body_selector = Selector::parse("body").unwrap();

    let title = document
        .select(&title_selector)
        .next()
        .map(|node| normalize_whitespace(&node.text().collect::<Vec<_>>().join(" ")))
        .unwrap_or_default();

    let body_text = if let Some(body) = document.select(&body_selector).next() {
        body.text().collect::<Vec<_>>().join("\n")
    } else {
        document.root_element().text().collect::<Vec<_>>().join("\n")
    };

    let cleaned = normalize_whitespace_lines(&body_text);

    if title.is_empty() {
        cleaned
    } else {
        format!("Title: {}\n\n{}", title, cleaned)
    }
}

fn normalize_whitespace(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn normalize_whitespace_lines(s: &str) -> String {
    s.lines()
        .map(normalize_whitespace)
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

fn truncate_fetch_output(mut output: String) -> String {
    if output.len() <= MAX_FETCH_TEXT_BYTES {
        return output;
    }

    let mut boundary = MAX_FETCH_TEXT_BYTES;
    while !output.is_char_boundary(boundary) {
        boundary -= 1;
    }
    output.truncate(boundary);
    output.push_str("\n[output truncated]");
    output
}
