import csv
import os
import re
import time
import requests
from bs4 import BeautifulSoup
from urllib.parse import quote_plus

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "id-ID,id;q=0.9,en-US;q=0.8",
}

QUERIES = [
    "mangrove",
    "hutan bakau",
    "restorasi mangrove",
    "tanam mangrove",
    "penebangan mangrove",
    "kerusakan mangrove",
    "abrasi mangrove",
    "tambak mangrove",
    "limbah mangrove",
    "rehabilitasi mangrove",
]

OUT_CSV = "/root/projects/mangrovewatch/data/raw_news.csv"


def collect_links():
    seen = set()
    items = []

    # 1. Antara News
    for q in QUERIES:
        for page in range(1, 4):
            url = f"https://www.antaranews.com/search?q={quote_plus(q)}&page={page}"
            try:
                r = requests.get(url, headers=HEADERS, timeout=12)
                if r.status_code != 200:
                    continue
                soup = BeautifulSoup(r.text, "html.parser")
                for a in soup.find_all("a", href=True):
                    href = a["href"]
                    if "antaranews.com/berita/" in href and href not in seen:
                        # Filter irrelevant sidebar links by checking anchor text or href slug
                        slug = href.lower()
                        if any(k in slug for k in ["mangrove", "bakau", "pesisir", "abrasi", "pantai", "tambak", "karbon", "hutan", "limbah"]):
                            seen.add(href)
                            items.append(("Antara News", href))
                time.sleep(0.3)
            except Exception:
                continue

    # 2. Detik.com
    for q in QUERIES:
        for page in range(1, 4):
            url = f"https://www.detik.com/search/searchall?query={quote_plus(q)}&page={page}"
            try:
                r = requests.get(url, headers=HEADERS, timeout=12)
                if r.status_code != 200:
                    continue
                soup = BeautifulSoup(r.text, "html.parser")
                for a in soup.find_all("a", href=True):
                    href = a["href"].split("?")[0]
                    if "detik.com/" in href and "/d-" in href and href not in seen:
                        slug = href.lower()
                        if any(k in slug for k in ["mangrove", "bakau", "pesisir", "abrasi", "tambak"]):
                            seen.add(href)
                            items.append(("Detik.com", href))
                time.sleep(0.3)
            except Exception:
                continue

    # 3. Republika
    for q in ["mangrove", "hutan bakau", "abrasi mangrove", "tanam mangrove", "rusak mangrove"]:
        url = f"https://republika.co.id/search/{quote_plus(q)}"
        try:
            r = requests.get(url, headers=HEADERS, timeout=12)
            if r.status_code != 200:
                continue
            soup = BeautifulSoup(r.text, "html.parser")
            for a in soup.find_all("a", href=True):
                href = a["href"].split("?")[0]
                if "republika.co.id/berita/" in href and href not in seen:
                    slug = href.lower()
                    if any(k in slug for k in ["mangrove", "bakau", "pesisir", "abrasi"]):
                        seen.add(href)
                        items.append(("Republika", href))
            time.sleep(0.3)
        except Exception:
            continue

    return items


def fetch_article(portal, url):
    try:
        r = requests.get(url, headers=HEADERS, timeout=12)
        if r.status_code != 200:
            return None
        soup = BeautifulSoup(r.text, "html.parser")

        og_title = soup.find("meta", property="og:title")
        title = og_title["content"].strip() if og_title and og_title.get("content") else ""
        if not title and soup.title:
            title = soup.title.get_text(strip=True)

        og_desc = soup.find("meta", property="og:description")
        desc = og_desc["content"].strip() if og_desc and og_desc.get("content") else ""

        pub_meta = soup.find("meta", property="article:published_time")
        pub_date = pub_meta["content"][:10] if pub_meta and pub_meta.get("content") else "2026-01-01"

        # Extract body paragraphs
        paras = []
        for p in soup.find_all("p"):
            txt = p.get_text(" ", strip=True)
            if len(txt) > 45 and not any(bad in txt.lower() for bad in ["baca juga", "scroll to continue", "copyright", "simak berita", "advertisement", "halaman selanjutnya"]):
                paras.append(txt)
        body = " ".join(paras[:6])

        full_text = f"{title}. {desc} {body}".strip()
        full_text = re.sub(r"\s+", " ", full_text)

        # Must actually talk about mangrove/bakau
        if not any(w in full_text.lower() for w in ["mangrove", "bakau"]):
            return None

        return {
            "portal": portal,
            "url": url,
            "date": pub_date,
            "title": title,
            "summary": desc if desc else (paras[0] if paras else title),
            "text": full_text,
        }
    except Exception:
        return None


def main():
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    links = collect_links()
    print(f"Collected candidate URLs: {len(links)}")

    rows = []
    seen_titles = set()
    for idx, (portal, url) in enumerate(links, 1):
        art = fetch_article(portal, url)
        if art:
            t_norm = re.sub(r"[^a-z0-9]", "", art["title"].lower())[:60]
            if t_norm and t_norm not in seen_titles:
                seen_titles.add(t_norm)
                rows.append(art)
        if idx % 25 == 0:
            print(f"Processed {idx}/{len(links)} -> valid unique: {len(rows)}")
        time.sleep(0.2)

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["portal", "url", "date", "title", "summary", "text"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"DONE! Saved {len(rows)} unique mangrove articles to {OUT_CSV}")


if __name__ == "__main__":
    main()
