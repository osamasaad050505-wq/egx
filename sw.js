// بورصتي — service worker: network first, falls back to the last saved copy when offline
const C = 'borsati-v5';
const CORE = ['./', 'index.html', 'manifest.json', 'icon-192.png', 'icon-512.png', 'meta.json', 'app.enc', 'vault.enc'];
self.addEventListener('install', e => { e.waitUntil(caches.open(C).then(c => Promise.all(CORE.map(u => c.add(u).catch(() => {}))))); self.skipWaiting() });
self.addEventListener('activate', e => { e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== C).map(k => caches.delete(k))))); self.clients.claim() });
self.addEventListener('fetch', e => {
  const r = e.request, u = new URL(r.url);
  if (r.method !== 'GET' || u.origin !== location.origin) return;           // GitHub API, Claude, CDN: never cached
  e.respondWith(fetch(r).then(res => { if (res.ok) { const cp = res.clone(); caches.open(C).then(c => c.put(u.origin + u.pathname, cp)) } return res })
    .catch(async () => (await caches.match(r, {ignoreSearch: true})) || (r.mode === 'navigate' && await caches.match('index.html')) ||
      new Response('<!doctype html><meta charset="utf-8"><body dir="rtl" style="font-family:sans-serif;padding:2em">مفيش نت دلوقتي. افتح التطبيق تاني لما النت يرجع.</body>', {status: 200, headers: {'Content-Type': 'text/html; charset=utf-8'}})));
});
