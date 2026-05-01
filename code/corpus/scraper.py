"""
Corpus scraper: fetches and caches support documentation from three domains.
Stores chunked passages in data/corpus.json. Use --scrape flag to refresh.
"""

import json
import re
import time
from pathlib import Path
from typing import Optional
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

DATA_DIR = Path(__file__).parent.parent / "data"
CORPUS_FILE = DATA_DIR / "corpus.json"

DOMAIN_CONFIGS = {
    "hackerrank": {
        "seed_url": "https://support.hackerrank.com/",
        "allowed_domains": ["support.hackerrank.com"],
        "name": "HackerRank Support",
    },
    "claude": {
        "seed_url": "https://support.claude.com/en/",
        "allowed_domains": ["support.claude.com", "support.claude.ai"],
        "name": "Claude Help Center",
    },
    "visa": {
        "seed_url": "https://www.visa.co.in/support.html",
        "allowed_domains": ["www.visa.co.in"],
        "name": "Visa India Support",
    },
}

CHUNK_TOKEN_TARGET = 300
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}
REQUEST_DELAY = 1.0
MAX_PAGES_PER_DOMAIN = 150


def _words(text: str) -> int:
    return len(text.split())


def _chunk_text(text: str, url: str, domain: str, title: str) -> list[dict]:
    """Split text into ~300-token passages, returning passage dicts."""
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk_words = words[i : i + CHUNK_TOKEN_TARGET]
        chunk_text = " ".join(chunk_words).strip()
        if len(chunk_text) > 30:
            chunks.append(
                {
                    "text": chunk_text,
                    "url": url,
                    "domain": domain,
                    "title": title,
                }
            )
        i += CHUNK_TOKEN_TARGET
    return chunks


def _clean_text(soup: BeautifulSoup) -> str:
    """Extract clean body text from BeautifulSoup, removing nav/footer noise."""
    for tag in soup(["nav", "footer", "script", "style", "header", "aside", "form"]):
        tag.decompose()
    main = soup.find("main") or soup.find("article") or soup.find("div", role="main")
    root = main if main else soup
    text = root.get_text(separator=" ", strip=True)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _get_links(soup: BeautifulSoup, base_url: str, allowed_domains: list[str]) -> list[str]:
    links = []
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if href.startswith("#") or href.startswith("mailto:") or href.startswith("javascript:"):
            continue
        full = urljoin(base_url, href)
        parsed = urlparse(full)
        if parsed.scheme not in ("http", "https"):
            continue
        if parsed.netloc in allowed_domains:
            links.append(full.split("#")[0])
    return list(set(links))


def _fetch(url: str, session: requests.Session) -> Optional[BeautifulSoup]:
    try:
        resp = session.get(url, timeout=15, headers=HEADERS)
        if resp.status_code != 200:
            return None
        ct = resp.headers.get("content-type", "")
        if "html" not in ct:
            return None
        return BeautifulSoup(resp.text, "html.parser")
    except Exception as e:
        print(f"  [warn] fetch failed {url}: {e}")
        return None


def scrape_domain(domain_key: str, config: dict, session: requests.Session) -> list[dict]:
    """BFS crawl of a support domain, returning all chunked passages."""
    print(f"\nScraping {config['name']} ...")
    seed = config["seed_url"]
    allowed = config["allowed_domains"]
    visited = set()
    queue = [seed]
    passages = []

    while queue and len(visited) < MAX_PAGES_PER_DOMAIN:
        url = queue.pop(0)
        if url in visited:
            continue
        visited.add(url)

        soup = _fetch(url, session)
        if not soup:
            time.sleep(REQUEST_DELAY)
            continue

        title_tag = soup.find("title")
        title = title_tag.get_text(strip=True) if title_tag else url

        text = _clean_text(soup)
        if _words(text) > 20:
            chunks = _chunk_text(text, url, domain_key, title)
            passages.extend(chunks)
            print(f"  [{len(visited):3d}] {len(chunks)} chunks  {url[:80]}")

        for link in _get_links(soup, url, allowed):
            if link not in visited:
                queue.append(link)

        time.sleep(REQUEST_DELAY)

    print(f"  -> {len(passages)} passages from {len(visited)} pages")
    return passages


def scrape_all(force: bool = False) -> list[dict]:
    """Scrape all domains (or load cached corpus). Returns flat passage list."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if CORPUS_FILE.exists() and not force:
        print(f"Loading cached corpus from {CORPUS_FILE}")
        with open(CORPUS_FILE, "r", encoding="utf-8") as f:
            corpus = json.load(f)
        print(f"Loaded {len(corpus)} passages.")
        return corpus

    print("Starting full corpus scrape (this may take a few minutes)...")
    session = requests.Session()
    all_passages = []

    for domain_key, config in DOMAIN_CONFIGS.items():
        passages = scrape_domain(domain_key, config, session)
        all_passages.extend(passages)

    with open(CORPUS_FILE, "w", encoding="utf-8") as f:
        json.dump(all_passages, f, ensure_ascii=False, indent=2)

    print(f"\nCorpus saved: {len(all_passages)} passages -> {CORPUS_FILE}")
    return all_passages


if __name__ == "__main__":
    scrape_all(force=True)
