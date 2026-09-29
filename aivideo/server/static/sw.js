/* Service worker: fast app shell, offline start, and "share to app" from the phone gallery (Android). */
const SHELL = "aivideo-shell-v1";
const SHELL_FILES = ["/", "/static/app.css", "/static/app.js", "/manifest.webmanifest",
  "/static/icons/icon-192.png", "/static/icons/icon-512.png", "/static/icons/apple-touch-icon.png", "/static/icons/favicon.png"];

self.addEventListener("install", (event) => {
  event.waitUntil(caches.open(SHELL).then((c) => c.addAll(SHELL_FILES)).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (event) => {
  event.waitUntil(caches.keys()
    .then((keys) => Promise.all(keys.filter((k) => k.startsWith("aivideo-shell-") && k !== SHELL).map((k) => caches.delete(k))))
    .then(() => self.clients.claim()));
});

async function receiveShare(request) {
  const form = await request.formData();
  const files = form.getAll("media").filter((f) => f && typeof f !== "string");
  const cache = await caches.open("share-target");
  let i = 0;
  for (const f of files) {
    await cache.put(`/shared/${Date.now()}-${i++}`, new Response(f, {
      headers: { "Content-Type": f.type || "application/octet-stream", "X-File-Name": encodeURIComponent(f.name || "shared"),
        "X-Last-Modified": String(f.lastModified || Date.now()) },
    }));
  }
  return Response.redirect(`/?shared=${files.length}`, 303);
}

self.addEventListener("fetch", (event) => {
  const req = event.request;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;
  if (req.method === "POST" && url.pathname === "/share-target") {
    event.respondWith(receiveShare(req));
    return;
  }
  if (req.method !== "GET" || url.pathname.startsWith("/api/") || req.headers.has("range")) return;
  if (req.mode === "navigate") {
    // network first so updates show up immediately; cached shell when offline
    event.respondWith(fetch(req).then((res) => {
      const copy = res.clone();
      caches.open(SHELL).then((c) => c.put("/", copy));
      return res;
    }).catch(() => caches.match("/")));
    return;
  }
  if (url.pathname.startsWith("/static/") || url.pathname === "/manifest.webmanifest") {
    // stale-while-revalidate for static assets
    event.respondWith(caches.open(SHELL).then(async (cache) => {
      const cached = await cache.match(req);
      const net = fetch(req).then((res) => { if (res.ok) cache.put(req, res.clone()); return res; }).catch(() => cached);
      return cached || net;
    }));
  }
});

self.addEventListener("notificationclick", (event) => {
  event.notification.close();
  event.waitUntil(self.clients.matchAll({ type: "window" }).then((list) => {
    for (const c of list) if ("focus" in c) return c.focus();
    return self.clients.openWindow("/");
  }));
});
