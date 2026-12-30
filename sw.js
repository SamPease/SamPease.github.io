/* Decrypts the page's files as the browser asks for them, so the viewer itself needs no changes. */
const root=new URL('./',self.location).pathname,E=new TextEncoder();
const T={html:'text/html; charset=utf-8',js:'text/javascript; charset=utf-8',css:'text/css; charset=utf-8',json:'application/json',txt:'text/plain; charset=utf-8',md:'text/plain; charset=utf-8',jpg:'image/jpeg',jpeg:'image/jpeg',png:'image/png',webp:'image/webp',gif:'image/gif',svg:'image/svg+xml',pdf:'application/pdf',mp3:'audio/mpeg',mp4:'video/mp4',woff2:'font/woff2'};
const PUBLIC=['sw.js','lock.json'];
self.addEventListener('install',()=>self.skipWaiting());self.addEventListener('activate',e=>e.waitUntil(self.clients.claim()));
const key=()=>new Promise((ok,no)=>{const o=indexedDB.open('page:'+root,1);o.onupgradeneeded=()=>o.result.createObjectStore('k');o.onerror=()=>no(o.error);o.onsuccess=()=>{const r=o.result.transaction('k').objectStore('k').get('key');r.onsuccess=()=>{o.result.close();ok(r.result)};r.onerror=()=>no(r.error)}});
/* Runs before the viewer: hides the password in the address bar. */
const BOOT=`<script>sessionStorage.removeItem('tried');if(location.hash.startsWith('#k='))history.replaceState(null,'',location.pathname);</script>`;
async function open(path,req){const nav=req.mode==='navigate',lock=()=>nav?fetch(root+'index.html',{cache:'no-cache'}):new Response('Locked',{status:403});
 const k=await key().catch(()=>null);if(!k)return lock();
 const id=[...new Uint8Array(await crypto.subtle.sign('HMAC',k.mac,E.encode(path)))].slice(0,20).map(b=>b.toString(16).padStart(2,'0')).join('');
 const r=await fetch(root+'f/'+id,{cache:'no-cache'});if(!r.ok)return r.status===404&&path==='index.html'?lock():new Response('Not found',{status:r.status});
 const b=new Uint8Array(await r.arrayBuffer());let d;
 try{d=await crypto.subtle.decrypt({name:'AES-GCM',iv:b.subarray(0,12),additionalData:E.encode(path)},k.enc,b.subarray(12))}catch{return lock()}
 if(path==='index.html')d=new TextDecoder().decode(d).replace(/<head>/i,m=>m+'<meta name="robots" content="noindex,nofollow"><meta name="referrer" content="no-referrer">'+BOOT);
 return new Response(d,{headers:{'content-type':T[path.split('.').pop().toLowerCase()]||'application/octet-stream','cache-control':'no-store'}})}
self.addEventListener('fetch',e=>{const u=new URL(e.request.url);if(u.origin!==location.origin||!u.pathname.startsWith(root)||e.request.method!=='GET')return;
 const p=decodeURIComponent(u.pathname.slice(root.length))||'index.html';if(PUBLIC.includes(p)||p.startsWith('f/'))return;e.respondWith(open(p,e.request))});
