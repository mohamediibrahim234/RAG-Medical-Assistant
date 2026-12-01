"""
Build dataset from entire Wikipedia categories of medical articles
(CC BY-SA 4.0 license). Pulls plain-text extracts of every article
in each category into data/raw/.

=== EDIT LOG (see CHANGELOG.md for details) ===
- [FIX #23] `get_category_members` now follows the `cmcontinue` token
  returned by the Wikipedia API in a loop, so it actually walks the
  ENTIRE category instead of stopping at the first 500-item page (or at
  MAX_ARTICLES_PER_CATEGORY, whichever came first). Set
  MAX_ARTICLES_PER_CATEGORY = None below to fetch a category in full.
"""
import requests
import time
import re
import os

from _paths import RAW_DIR  # noqa: E402
WIKI_API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "MedicalAssistantRAG/1.0 (educational project; https://github.com/mohamediibrahim234/RAG-Medical-Assistant)"

# verified exact category names on Wikipedia
CATEGORIES = [
    "Category:Infectious diseases",
    "Category:Cardiovascular diseases",
    "Category:Neurological disorders",
    "Category:Cutaneous conditions",
    "Category:Endocrine diseases",
    "Category:Genetic diseases and disorders",
    "Category:Musculoskeletal disorders",
    "Category:Gastrointestinal tract disorders",
    "Category:Cancer",
    "Category:Mental disorders",
]

# [FIX #23] None = pull an entire category with no cap.
# Override without editing: WIKI_MAX_PER_CATEGORY=60 python scripts/...
_cap = os.environ.get("WIKI_MAX_PER_CATEGORY", "").strip()
MAX_ARTICLES_PER_CATEGORY = int(_cap) if _cap else None
REQUEST_DELAY_SECONDS = 1.0  # slower on purpose so Wikipedia doesn't rate-limit us (429)


def get_category_members(category: str, limit=None):
    """[FIX #23] Paginates through categorymembers using cmcontinue until
    either the API says there is no more data, or `limit` is reached
    (limit=None means "no cap, fetch everything")."""
    titles = []
    cmcontinue = None

    while True:
        params = {
            "action": "query", "list": "categorymembers", "cmtitle": category,
            "cmtype": "page", "cmlimit": 500, "format": "json",
        }
        if cmcontinue:
            params["cmcontinue"] = cmcontinue

        r = requests.get(WIKI_API, params=params, headers={"User-Agent": USER_AGENT}, timeout=15)
        r.raise_for_status()
        data = r.json()

        for member in data.get("query", {}).get("categorymembers", []):
            titles.append(member["title"])
            if limit is not None and len(titles) >= limit:
                return titles

        cmcontinue = data.get("continue", {}).get("cmcontinue")
        if not cmcontinue:
            break
        time.sleep(0.3)  # be polite between pagination requests too

    return titles


def fetch_wikipedia_extract(title: str, retries: int = 1):
    """Fetches one article. On rate-limit (429) it waits and retries once
    instead of crashing the whole script."""
    params = {
        "action": "query", "prop": "extracts", "explaintext": True,
        "titles": title, "format": "json", "redirects": 1,
    }
    for attempt in range(retries + 1):
        try:
            r = requests.get(WIKI_API, params=params, headers={"User-Agent": USER_AGENT}, timeout=15)
            r.raise_for_status()
        except requests.exceptions.HTTPError as e:
            if r.status_code == 429 and attempt < retries:
                print(f"  Rate-limited on '{title}', waiting 10s and retrying...")
                time.sleep(10)
                continue
            print(f"  Skipping '{title}': {e}")
            return None
        except requests.exceptions.RequestException as e:
            print(f"  Skipping '{title}': {e}")
            return None

        pages = r.json().get("query", {}).get("pages", {})
        for page_id, page in pages.items():
            if page_id == "-1" or not page.get("extract"):
                return None
            return {"title": page.get("title", title), "text": page["extract"]}
        return None


def clean_text(text: str) -> str:
    text = re.sub(r"\n{2,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def slugify(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    all_titles = set()

    for category in CATEGORIES:
        members = get_category_members(category, MAX_ARTICLES_PER_CATEGORY)
        if not members:
            print(f"WARNING: 0 results for '{category}' - check exact spelling on Wikipedia")
        else:
            print(f"{category}: found {len(members)} articles")
        all_titles.update(members)
        time.sleep(REQUEST_DELAY_SECONDS)

    print(f"\nTotal unique articles to fetch: {len(all_titles)}\n")

    saved, skipped = 0, 0
    for i, title in enumerate(sorted(all_titles), start=1):
        if (RAW_DIR / f"wiki_{slugify(title)}.txt").exists():
            saved += 1  # already fetched on a previous run - makes the script resumable
            continue
        result = fetch_wikipedia_extract(title)
        if not result or len(result["text"].split()) < 50:
            skipped += 1
            continue
        url = f"https://en.wikipedia.org/wiki/{result['title'].replace(' ', '_')}"
        header = (
            f"SOURCE: Wikipedia - Creative Commons Attribution-ShareAlike 4.0 (CC BY-SA 4.0)\n"
            f"TOPIC: {result['title']}\nORIGINAL SOURCE: {url}\n\n"
        )
        body = clean_text(result["text"])
        (RAW_DIR / f"wiki_{slugify(result['title'])}.txt").write_text(header + body, encoding="utf-8")
        saved += 1
        if i % 25 == 0:
            print(f"  ...progress: {i}/{len(all_titles)} processed")
        time.sleep(REQUEST_DELAY_SECONDS)

    print(f"\nDone. Saved {saved} articles, skipped {skipped}.")


if __name__ == "__main__":
    main()
