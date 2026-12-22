import re
from urllib.parse import urlsplit


def normalize_url(url: str) -> str:
    """Return the lowercase host and path, allowing bare domains and protocol-relative URLs."""
    if not url:
        return ""
    url = url.strip().lower()
    if not re.match(r"^(?:[a-z][a-z0-9+.-]*:)?//", url):
        url = "//" + url
    try:
        parsed = urlsplit(url)
        _ = parsed.port  # urlsplit defers validation of the port until access.
        host = (parsed.hostname or "").removeprefix("www.").removesuffix(".")
    except ValueError:
        return ""
    if parsed.scheme not in ("", "http", "https") or not all(host.split(".")):
        return ""
    return host + parsed.path.rstrip("/")


def url_matches(result_url: str, gold_url: str) -> bool:
    """Match the gold site or its subdomains, respecting any gold path prefix."""
    host, _, path = normalize_url(result_url).partition("/")
    gold_host, _, gold_path = normalize_url(gold_url).partition("/")
    if not gold_host or not (host == gold_host or host.endswith("." + gold_host)):
        return False
    return not gold_path or path == gold_path or path.startswith(gold_path + "/")
