/* VeriBorder service worker. Served at /sw.js with the version and page list filled in by pages.py.
   It keeps the site's own pages, styles and icons so the installed app opens quickly, even while the
   free server is waking up. ID photos, selfies, results, history and the watchlist are never cached:
   /api, /uploads and /samples always go straight to the network. */
"use strict";

const CACHE = "veriborder-v__VERSION__";
const PAGES = __PAGES__;
const OFFLINE = "/static/offline.html";
const ASSETS = ["/static/style.css?v=__VERSION__", "/static/app.js?v=__VERSION__",
                "/static/icons/icon.svg", "/static/icons/icon-192.png", OFFLINE];
const WAIT_MS = 2500;

self.addEventListener("install", (event) => {
  event.waitUntil(caches.open(CACHE).then((c) => c.addAll([...PAGES, ...ASSETS])).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (event) => {
  event.waitUntil(caches.keys()
    .then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
    .then(() => self.clients.claim()));
});

// Newest page when the server answers in time, otherwise the saved copy.
async function openPage(event, path) {
  const cache = await caches.open(CACHE);
  const saved = await cache.match(path);
  const live = fetch(event.request).then((res) => {
    // A sleeping host can answer with its own "starting" page. Only keep pages that are really ours.
    if (res.ok && res.headers.get("X-VeriBorder-Page")) {
      event.waitUntil(cache.put(path, res.clone()));
      return res;
    }
    if (saved) throw new Error("not a VeriBorder page");
    return res;
  });
  if (!saved) return live.catch(() => cache.match(OFFLINE));
  const fallback = live.catch(() => saved);
  event.waitUntil(fallback);
  return Promise.race([fallback, new Promise((done) => setTimeout(() => done(saved), WAIT_MS))]);
}

self.addEventListener("fetch", (event) => {
  const url = new URL(event.request.url);
  if (event.request.method !== "GET" || url.origin !== self.location.origin) return;
  if (event.request.mode === "navigate") {
    if (PAGES.includes(url.pathname)) event.respondWith(openPage(event, url.pathname));
    return;
  }
  if (ASSETS.includes(url.pathname + url.search)) {
    event.respondWith(caches.match(event.request).then((hit) => hit || fetch(event.request)));
  }
});
