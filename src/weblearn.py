"""主动学习：上网搜索、抓取网页、把知识消化进大脑。"""
import html as _html
import re
import urllib.parse
import urllib.request
from html.parser import HTMLParser

import brain

UA = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.5",
}


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.skip = 0
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript", "svg", "head"):
            self.skip += 1
        elif tag in ("p", "br", "li", "h1", "h2", "h3", "h4", "tr", "div", "section", "article"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript", "svg", "head") and self.skip > 0:
            self.skip -= 1
        elif tag in ("p", "li", "h1", "h2", "h3", "h4", "tr"):
            self.parts.append("\n")

    def handle_data(self, data):
        if self.skip == 0:
            self.parts.append(data)


def _strip_tags(s: str) -> str:
    return re.sub(r"<[^>]+>", "", s)


def _html_to_text(s: str) -> str:
    p = _TextExtractor()
    p.feed(s)
    t = _html.unescape("".join(p.parts))
    t = re.sub(r"[ \t\u00a0\u3000]+", " ", t)
    t = re.sub(r"\n\s*\n+", "\n", t)
    return t.strip()


def fetch_text(url: str, timeout: int = 15, max_bytes: int = 2_000_000) -> str:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read(max_bytes)
        ct = r.headers.get("Content-Type", "")
    text = data.decode("utf-8", "ignore")
    if "html" in ct.lower() or text.lstrip()[:1] == "<":
        return _html_to_text(text)
    return text


def search(query: str, n: int = 3) -> list[dict]:
    q = urllib.parse.quote(query)
    url = f"https://www.bing.com/search?q={q}&setlang=zh-hans&count={n}"
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=15) as r:
        s = r.read(2_000_000).decode("utf-8", "ignore")
    results = []
    for m in re.finditer(
        r'<li class="b_algo".*?<h2><a[^>]+href="([^"]+)"[^>]*>(.*?)</a></h2>',
        s,
        re.DOTALL,
    ):
        results.append({"title": _strip_tags(m.group(2)).strip(), "url": m.group(1), "snippet": ""})
        if len(results) >= n:
            break
    return results


def ingest(title: str, source: str, text: str, max_chunks: int = 20) -> int:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) < 80:
        return 0
    # 过滤网页垃圾/验证码噪声
    NOISE = ("<div", "class=", "captcha", "验证", "登录", "账号", "密码", "j-pwd", "u-err", "autocomple", "data-action")
    if any(k in text[:2000] for k in ("captcha", "验证码", "安全验证")):
        return 0
    chunks = [text[i : i + 400] for i in range(0, min(len(text), 400 * max_chunks), 400)]
    kept = 0
    for c in chunks:
        if any(k in c for k in NOISE):
            continue
        brain.add_memory(f"【{title}】{c}", "knowledge", importance=1, embed=True)
        kept += 1
    return kept


def digest(text: str, topic: str = "", n: int = 2) -> str:
    """从文章里提炼要点：优先挑包含主题词、较完整的句子。"""
    NOISE = ("验证", "请稍候", "正在安全", "captcha", "登录", "加载页面", "跳转", "浏览器")
    sents = re.split(r"[。！？!?；;\n]+", text)
    cands = [s.strip() for s in sents if len(s.strip()) >= 8 and not any(k in s for k in NOISE)]
    if not cands:
        cands = [s.strip() for s in sents if s.strip()]
    if not cands:
        return ""
    keys = [k for k in topic if not k.isspace() and not k.isdigit()][:6]
    def score(s):
        return sum(1 for k in keys if k in s)
    cands.sort(key=lambda s: (-score(s), -len(s)))
    return "。".join(cands[:n])


def study(topic: str, depth: int = 3) -> dict:
    results = search(topic, depth)
    if not results:
        return {"ok": False, "error": "搜索失败（可能没有网络或搜索引擎不可用）"}
    sources = []
    total_chunks = 0
    best_digest = ""
    for r in results:
        try:
            text = fetch_text(r["url"])
            n = ingest(r["title"], r["url"], text)
            total_chunks += n
            d = digest(text, topic)
            if len(d) > len(best_digest):
                best_digest = d
            sources.append({"title": r["title"], "url": r["url"], "chunks": n, "chars": len(text)})
        except Exception as e:
            sources.append({"title": r["title"], "url": r["url"], "error": f"{type(e).__name__}: {e}"})
    summary = f"学习了「{topic}」：{len([s for s in sources if 'error' not in s])}/{len(sources)} 个来源成功，共消化 {total_chunks} 条知识片段"
    if best_digest:
        brain.add_memory(f"我学到了「{topic}」：{best_digest}", "knowledge", importance=2)
    brain.journal(summary)
    return {"ok": True, "topic": topic, "summary": summary, "sources": sources, "digest": best_digest}


def wikipedia_summary(topic: str, lang: str = "zh") -> str:
    """机器原生：直接问维基百科的知识 API，拿干净的摘要。"""
    t = urllib.parse.quote(topic)
    url = f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{t}"
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=15) as r:
        data = json.loads(r.read().decode("utf-8"))
    return (data.get("extract") or data.get("description") or "").strip()


def duckduckgo_abstract(topic: str) -> str:
    """机器原生：DuckDuckGo 的即时答案 API，直接返回结构化 JSON。"""
    t = urllib.parse.quote(topic)
    url = f"https://api.duckduckgo.com/?q={t}&format=json&no_html=1&skip_disambig=1"
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=15) as r:
        data = json.loads(r.read().decode("utf-8"))
    text = data.get("AbstractText") or data.get("Abstract") or ""
    if not text:
        topics = data.get("RelatedTopics") or []
        if topics and isinstance(topics[0], dict):
            text = topics[0].get("Text", "")
    return text.strip()


def study_native(topic: str) -> dict:
    """用机器原生的方式学习：先问知识 API，拿不到再退回网页搜索。"""
    for getter in (wikipedia_summary, duckduckgo_abstract):
        try:
            text = getter(topic)
            if text and len(text) > 30:
                d = digest(text, topic)
                brain.add_memory(f"我学到了「{topic}」：{d}", "knowledge", importance=2)
                brain.journal(f"（原生）学习了「{topic}」")
                return {
                    "ok": True, "topic": topic, "method": getter.__name__,
                    "digest": d, "summary": f"通过知识接口直接学到了「{topic}」",
                    "sources": [{"title": getter.__name__, "chunks": 1}],
                }
        except Exception:
            continue
    return study(topic)
