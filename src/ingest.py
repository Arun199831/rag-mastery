import feedparser
import json
import os
from newspaper import Article
from dotenv import load_dotenv

load_dotenv()

RSS_FEEDS = [
    "https://feeds.finance.yahoo.com/rss/2.0/headline?s=^GSPC&region=US&lang=en-US",
    "https://www.cnbc.com/id/100003114/device/rss/rss.html",
    "https://feeds.reuters.com/reuters/businessNews",
]

def fetch_financial_news():
    articles = []
    for url in RSS_FEEDS:
        feed = feedparser.parse(url)
        for entry in feed.entries[:15]:
            try:
                article = Article(entry.link)
                article.download()
                article.parse()
                content = article.text
                if content and len(content) > 200:
                    articles.append({
                        "title": entry.title,
                        "content": content,
                        "source": feed.feed.get("title", url),
                        "published_at": entry.get("published", ""),
                        "url": entry.link
                    })
                    print(f"OK: {entry.title[:60]} ({len(content)} chars)")
            except Exception as e:
                print(f"SKIP: {entry.title[:60]} -- {e}")

    os.makedirs("data", exist_ok=True)
    with open("data/articles.json", "w") as f:
        json.dump(articles, f, indent=2)

    print(f"Fetched {len(articles)} articles")
    return articles

if __name__ == "__main__":
    fetch_financial_news()
