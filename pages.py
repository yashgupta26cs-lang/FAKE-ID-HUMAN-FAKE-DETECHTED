"""
VeriBorder AI - page addresses for browsers, search engines and phones
=====================================================================

static/index.html holds every page of the site as a <div class="view"> block that ends with
<!-- /view -->. Each block names its own address, title and description (data-path, data-title,
data-description). This module turns that one file into:

  * one HTML page per address (/, /scanner, /how-it-works, ...) with its own title, description
    and canonical link. The other pages are sent as inert <template> blocks, so search engines
    see different text at every address while app.js can still switch pages without a reload.
  * robots.txt and sitemap.xml
  * the service worker, with the page list and the asset version filled in

Settings (environment variables, all optional)
  VERIBORDER_SITE_URL             public address, for example https://www.example.com
                                  (default: the address Render gives the service)
  VERIBORDER_GOOGLE_VERIFICATION  code from Google Search Console's "HTML tag" method
"""
from __future__ import annotations

import json
import os
import re
from html import escape, unescape
from typing import Dict, NamedTuple, Optional

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
DEFAULT_SITE_URL = "https://veriborder-ai.onrender.com"
SITE_NAME = "VeriBorder"

_VIEW = re.compile(r'<div class="view" id="view-(?P<key>[\w-]+)"(?P<attrs>[^>]*)>(?P<body>.*?)<!-- /view -->', re.S)
_ATTR = re.compile(r'data-(path|title|description)="([^"]*)"')
_VERSION = re.compile(r"app\.js\?v=(\w+)")
_HEAD_SLOT = "<!-- page-head -->"
# app.js binds the scanner's controls once at start-up, so its markup is always in the page.
_ALWAYS_LIVE = "scanner"


class Page(NamedTuple):
    key: str
    path: str
    title: str
    description: str


def _read(name: str) -> str:
    with open(os.path.join(STATIC_DIR, name), encoding="utf-8") as fh:
        return fh.read()


def _site_url() -> str:
    url = os.environ.get("VERIBORDER_SITE_URL") or os.environ.get("RENDER_EXTERNAL_URL") or DEFAULT_SITE_URL
    return url.strip().rstrip("/")


def _structured_data(site: str, description: str) -> str:
    data = [
        {"@context": "https://schema.org", "@type": "WebSite", "name": SITE_NAME,
         "alternateName": ["VeriBorder AI", "Veri Border"], "url": f"{site}/"},
        {"@context": "https://schema.org", "@type": "WebApplication", "name": "VeriBorder AI", "url": f"{site}/",
         "description": description, "applicationCategory": "SecurityApplication", "operatingSystem": "Any",
         "image": f"{site}/static/icons/icon-512.png",
         "offers": {"@type": "Offer", "price": "0", "priceCurrency": "INR"}},
    ]
    return json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")


class Site:
    """Everything is built once, when the server starts."""

    def __init__(self) -> None:
        self.url = _site_url()
        html = _read("index.html")
        self.version = _VERSION.search(html).group(1)
        self.pages: Dict[str, Page] = {}
        for match in _VIEW.finditer(html):
            attrs = {k: unescape(v) for k, v in _ATTR.findall(match["attrs"])}
            page = Page(match["key"], attrs["path"], attrs["title"], attrs["description"])
            self.pages[page.path] = page
        self._html = {path: self._render(html, page) for path, page in self.pages.items()}
        self.service_worker = (_read("sw.js").replace("__VERSION__", self.version)
                               .replace("__PAGES__", json.dumps(list(self.pages))))

    def html(self, path: str) -> str:
        return self._html[path]

    def _head(self, page: Page) -> str:
        url, title, text = self.url + page.path, escape(page.title), escape(page.description)
        tags = [
            f"<title>{title}</title>",
            f'<meta name="description" content="{text}">',
            f'<link rel="canonical" href="{escape(url)}">',
            '<meta property="og:type" content="website">',
            f'<meta property="og:site_name" content="{SITE_NAME}">',
            f'<meta property="og:title" content="{title}">',
            f'<meta property="og:description" content="{text}">',
            f'<meta property="og:url" content="{escape(url)}">',
            f'<meta property="og:image" content="{escape(self.url)}/static/icons/share.png">',
            '<meta property="og:image:width" content="1200">',
            '<meta property="og:image:height" content="630">',
            '<meta name="twitter:card" content="summary_large_image">',
        ]
        if page.path == "/":
            tags.append(f'<script type="application/ld+json">{_structured_data(self.url, page.description)}</script>')
            code = os.environ.get("VERIBORDER_GOOGLE_VERIFICATION", "").strip()
            if code:
                tags.append(f'<meta name="google-site-verification" content="{escape(code)}">')
        return "\n  ".join(tags)

    def _render(self, html: str, page: Page) -> str:
        def place(match: "re.Match[str]") -> str:
            attrs = match["attrs"].replace(" hidden", "")
            opening = f'<div class="view" id="view-{match["key"]}"{attrs}'
            if match["key"] == page.key:
                return f"{opening}>{match['body']}"
            if match["key"] == _ALWAYS_LIVE:
                return f"{opening} hidden>{match['body']}"
            return f'<template data-page="{match["key"]}">{opening} hidden>{match["body"].rstrip()}</template>'

        return _VIEW.sub(place, html).replace(_HEAD_SLOT, self._head(page), 1)

    def robots(self) -> str:
        return ("User-agent: *\nDisallow: /api/\nDisallow: /uploads/\nDisallow: /docs\nDisallow: /redoc\n\n"
                f"Sitemap: {self.url}/sitemap.xml\n")

    def sitemap(self) -> str:
        rows = "".join(f"  <url><loc>{escape(self.url + path)}</loc></url>\n" for path in self.pages)
        return ('<?xml version="1.0" encoding="UTF-8"?>\n'
                '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n' + rows + "</urlset>\n")


_site: Optional[Site] = None


def site() -> Site:
    global _site
    if _site is None:
        _site = Site()
    return _site
