import csv
import re
import time
import requests
from bs4 import BeautifulSoup
from urllib.parse import quote_plus

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept-Language": "id-ID,id;q=0.9,en-US;q=0.8",
}

RAW_CSV = "/root/projects/mangrovewatch/data/raw_news.csv"

THREAT_QUERIES = [
    "rusak mangrove",
    "babat mangrove",
    "penebangan bakau",
    "alih fungsi mangrove",
    "tumpahan minyak mangrove",
    "sampah mangrove",
    "reklamasi mangrove",
    "kasus mangrove",
    "tambak udang mangrove",
    "kritis mangrove",
    "hutan bakau rusak",
    "pencemaran pesisir bakau",
    "abrasi parah bakau",
    "ilegal mangrove",
]


def load_existing():
    rows = []
    seen_urls = set()
    seen_titles = set()
    with open(RAW_CSV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
            seen_urls.add(r["url"])
            seen_titles.add(re.sub(r"[^a-z0-9]", "", r["title"].lower())[:60])
    return rows, seen_urls, seen_titles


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

        paras = []
        for p in soup.find_all("p"):
            txt = p.get_text(" ", strip=True)
            if len(txt) > 45 and not any(bad in txt.lower() for bad in ["baca juga", "scroll to continue", "copyright", "simak berita", "advertisement", "halaman selanjutnya"]):
                paras.append(txt)
        body = " ".join(paras[:6])
        full_text = re.sub(r"\s+", " ", f"{title}. {desc} {body}".strip())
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
    rows, seen_urls, seen_titles = load_existing()
    candidates = []

    # Antara & Detik threat-focused queries
    for q in THREAT_QUERIES:
        for page in range(1, 3):
            for portal, base in [
                ("Antara News", f"https://www.antaranews.com/search?q={quote_plus(q)}&page={page}"),
                ("Detik.com", f"https://www.detik.com/search/searchall?query={quote_plus(q)}&page={page}"),
            ]:
                try:
                    r = requests.get(base, headers=HEADERS, timeout=12)
                    if r.status_code != 200:
                        continue
                    soup = BeautifulSoup(r.text, "html.parser")
                    for a in soup.find_all("a", href=True):
                        href = a["href"].split("?")[0]
                        if portal == "Antara News" and "antaranews.com/berita/" not in href:
                            continue
                        if portal == "Detik.com" and ("detik.com/" not in href or "/d-" not in href):
                            continue
                        if href not in seen_urls and any(k in href.lower() for k in ["mangrove", "bakau", "pesisir", "abrasi", "tambak", "limbah", "reklamasi"]):
                            seen_urls.add(href)
                            candidates.append((portal, href))
                    time.sleep(0.25)
                except Exception:
                    continue

    # 3rd Portal: CNN Indonesia
    for q in ["mangrove", "hutan bakau", "kerusakan mangrove", "abrasi mangrove", "restorasi mangrove"]:
        try:
            r = requests.get(f"https://www.cnnindonesia.com/search/?query={quote_plus(q)}", headers=HEADERS, timeout=12)
            if r.status_code == 200:
                soup = BeautifulSoup(r.text, "html.parser")
                for a in soup.find_all("a", href=True):
                    href = a["href"].split("?")[0]
                    if "cnnindonesia.com/" in href and href not in seen_urls and any(k in href.lower() for k in ["mangrove", "bakau", "pesisir", "abrasi"]):
                        seen_urls.add(href)
                        candidates.append(("CNN Indonesia", href))
            time.sleep(0.25)
        except Exception:
            continue

    print("New candidate URLs:", len(candidates))
    added = 0
    for portal, url in candidates:
        art = fetch_article(portal, url)
        if art:
            t_norm = re.sub(r"[^a-z0-9]", "", art["title"].lower())[:60]
            if t_norm and t_norm not in seen_titles:
                seen_titles.add(t_norm)
                rows.append(art)
                added += 1
        time.sleep(0.15)

    with open(RAW_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["portal", "url", "date", "title", "summary", "text"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Added {added} new unique articles. Total now: {len(rows)}")


if __name__ == "__main__":
    main()
