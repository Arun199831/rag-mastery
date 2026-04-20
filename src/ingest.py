import feedparser
import json
import os
from newspaper import Article
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from logger import logger

RSS_FEEDS = [
    "https://feeds.finance.yahoo.com/rss/2.0/headline?s=^GSPC&region=US&lang=en-US",
    "https://www.cnbc.com/id/100003114/device/rss/rss.html",
    "https://feeds.reuters.com/reuters/businessNews",
]

def fetch_articles(max_per_feed: int = 10) -> list[dict]:
    articles = []
    
    for feed_url in RSS_FEEDS:
        logger.info(f"Fetching feed: {feed_url}")
        feed = feedparser.parse(feed_url)
        
        for entry in feed.entries[:max_per_feed]:
            try:
                article = Article(entry.link)
                article.download()
                article.parse()
                
                content = article.text
                if not content or len(content) < 200:
                    logger.warning(f"Skipping short article: {entry.title[:60]}")
                    continue
                
                articles.append({
                    "title": entry.title,
                    "content": content,
                    "source": feed.feed.get("title", feed_url),
                    "published_at": entry.get("published", ""),
                    "url": entry.link
                })
                logger.info(f"OK: {entry.title[:60]} ({len(content)} chars)")
                
            except Exception as e:
                logger.error(f"SKIP: {entry.title[:60]} — {e}")
    
    os.makedirs("data", exist_ok=True)
    with open("data/articles.json", "w") as f:
        json.dump(articles, f, indent=2)
    
    logger.info(f"Total articles fetched: {len(articles)}")
    return articles

if __name__ == "__main__":
    articles = fetch_articles()
    logger.info(f"Saved {len(articles)} articles to data/articles.json")