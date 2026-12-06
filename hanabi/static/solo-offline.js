const cachePrefix = "hanabi-solo-shell-";
const cacheName = cachePrefix + "{{offline_version}}";
const assets = [
  "./", "app.js", "room-client.js", "styles.css", "cards.css", "deck.webp", "icon.png",
  "solo-worker.js", "solo-policy.js",
].map((path) => new URL(path, self.registration.scope).href);

self.addEventListener("install", (event) => {
  event.waitUntil((async () => {
    const cache = await caches.open(cacheName);
    await cache.addAll(assets);
    await self.skipWaiting();
  })());
});

self.addEventListener("activate", (event) => {
  event.waitUntil((async () => {
    const oldCaches = await caches.keys();
    await Promise.all(oldCaches.filter((name) => name.startsWith(cachePrefix) && name !== cacheName)
      .map((name) => caches.delete(name)));
    await self.clients.claim();
  })());
});

self.addEventListener("fetch", (event) => {
  if (event.request.method !== "GET") return;
  const url = new URL(event.request.url);
  if (event.request.mode === "navigate" && url.search === "?solo=1") url.search = "";
  if (!assets.includes(url.href)) return;
  event.respondWith(fetch(event.request).catch(async (error) => {
    const cache = await caches.open(cacheName);
    const saved = await cache.match(url.href);
    if (!saved) throw error;
    return saved;
  }));
});
