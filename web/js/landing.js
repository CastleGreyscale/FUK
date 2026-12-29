/* FUK landing page: interactive AOV viewer, exposure demo, small UI bits.
   The demos read a real FUK frame baked by deploy/web/bake_demo.py, so the
   values they show (depth, normals, IDs, >1.0 highlights) are what FUK wrote. */
(function () {
    'use strict';

    const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    /* ---------------- header + reveal ---------------- */
    const header = document.querySelector('.site-header');
    const onScroll = () => header && header.classList.toggle('scrolled', window.scrollY > 8);
    window.addEventListener('scroll', onScroll, { passive: true });
    onScroll();

    if ('IntersectionObserver' in window && !reduceMotion) {
        const io = new IntersectionObserver((entries) => {
            for (const e of entries) if (e.isIntersecting) { e.target.classList.add('in'); io.unobserve(e.target); }
        }, { rootMargin: '0px 0px -8% 0px' });
        document.querySelectorAll('.reveal').forEach((el) => io.observe(el));
    } else {
        document.querySelectorAll('.reveal').forEach((el) => el.classList.add('in'));
    }

    /* ---------------- no short last lines ----------------
       Ties the last few words of each text block together, so no line is left
       holding just one or two. It reads the copy as written, so edit it freely. */
    const tieTail = (el, minWords = 3, maxChars = 30) => {
        const walk = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
        const nodes = [];
        while (walk.nextNode()) nodes.push(walk.currentNode);
        const text = nodes.map((n) => n.data).join('').trimEnd();
        let cut = text.length, words = 0;
        for (const t of [...text.matchAll(/\S+/g)].reverse()) {
            if (words >= minWords || (words && text.length - t.index > maxChars)) break;
            cut = t.index;
            if (/[\p{L}\p{N}]/u.test(t[0])) words++;   // an arrow isn't a word
        }
        let at = 0;
        for (const n of nodes) {
            const from = Math.max(0, cut - at);
            at += n.data.length;
            // Commands stay as they are: a no-break space would break them when pasted.
            if (from >= n.data.length || n.parentElement.closest('code')) continue;
            n.data = n.data.slice(0, from)
                + n.data.slice(from).replace(/\s+/g, '\u00a0').replace(/-(?=\w)/g, '-\u2060');
        }
    };
    document.querySelectorAll('main p, .ticks li > span, .roadmap li, .reqs small, .foot-brand p, .foot-base span, .sister em, .lane li span')
        .forEach((el) => tieTail(el));

    /* ---------------- embedded videos (demos page) ----------------
       <div class="video" data-video="..."> takes a full embed URL
       (framerate.tv/watch/..., player.vimeo.com/...) or a bare Vimeo ID.
       Empty ones keep their "coming soon" placeholder. */
    document.querySelectorAll('.video[data-video]').forEach((box) => {
        const v = (box.dataset.video || '').trim();
        if (!v) return;
        const iframe = document.createElement('iframe');
        iframe.src = /^https?:\/\//.test(v) ? v : `https://player.vimeo.com/video/${v}`;
        iframe.title = box.dataset.title || 'FUK demo';
        iframe.loading = 'lazy';
        iframe.allow = 'autoplay; fullscreen; picture-in-picture';
        box.replaceChildren(iframe);
    });

    /* ---------------- tabs (project tree / sidecar) ---------------- */
    document.querySelectorAll('[data-tabs]').forEach((root) => {
        const tabs = root.querySelectorAll('[role="tab"]');
        tabs.forEach((tab) => tab.addEventListener('click', () => {
            tabs.forEach((t) => {
                const on = t === tab;
                t.setAttribute('aria-selected', on);
                document.getElementById(t.getAttribute('aria-controls')).hidden = !on;
            });
        }));
    });

    /* ---------------- copy buttons ---------------- */
    document.querySelectorAll('[data-copy]').forEach((btn) => {
        btn.addEventListener('click', async () => {
            const src = document.getElementById(btn.dataset.copy);
            const text = [...src.querySelectorAll('[data-cmd]')].map((n) => n.textContent).join('\n');
            try {
                await navigator.clipboard.writeText(text);
                btn.textContent = 'Copied';
            } catch (_) {
                btn.textContent = 'Select & copy';
            }
            setTimeout(() => { btn.textContent = 'Copy'; }, 1600);
        });
    });

    /* =====================================================================
       Baked frames
       A demo's data-scene points at a file written by deploy/web/bake_demo.py
       from one frame of a FUK multilayer EXR: float beauty, Z, normals and
       Cryptomatte IDs, gzipped. Format notes live in that script.
       ===================================================================== */
    const HALF = (() => {
        const t = new Float32Array(65536);
        for (let h = 0; h < 65536; h++) {
            const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
            t[h] = e === 0 ? s * m * 2 ** -24
                : e === 31 ? (m ? NaN : s * Infinity)
                : s * (1 + m / 1024) * 2 ** (e - 15);
        }
        return t;
    })();

    async function fetchBytes(url) {
        const res = await fetch(url);
        if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
        let buf = new Uint8Array(await res.arrayBuffer());
        // Some hosts send .bin with Content-Encoding: gzip and the browser has
        // already unpacked it; only decompress if the gzip magic is still there.
        if (buf[0] === 0x1f && buf[1] === 0x8b) {
            const stream = new Blob([buf]).stream().pipeThrough(new DecompressionStream('gzip'));
            buf = new Uint8Array(await new Response(stream).arrayBuffer());
        }
        return buf;
    }

    function decodeScene(bytes) {
        const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
        const magic = String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]);
        if (magic !== 'FUKD') throw new Error('not a FUK demo file');
        const jsonLen = dv.getUint32(8, true);
        const meta = JSON.parse(new TextDecoder().decode(bytes.subarray(12, 12 + jsonLen)));
        const base = 12 + jsonLen + ((4 - ((12 + jsonLen) % 4)) % 4);
        const W = meta.width, H = meta.height;
        const scene = { W, H, meta, objects: meta.objects || ['background'] };

        for (const b of meta.buffers) {
            const n = b.shape.reduce((a, c) => a * c, 1), off = base + b.offset;
            let arr;
            if (b.type === 'f16p') {
                arr = new Float32Array(n);
                const lo = bytes.subarray(off, off + n), hi = bytes.subarray(off + n, off + 2 * n);
                for (let i = 0; i < n; i++) arr[i] = HALF[lo[i] | (hi[i] << 8)];
            } else if (b.type === 'i8') {
                const src = new Int8Array(bytes.buffer, bytes.byteOffset + off, n);
                arr = new Float32Array(n);
                for (let i = 0; i < n; i++) arr[i] = src[i] / 127;
            } else if (b.type === 'u8') {
                arr = bytes.slice(off, off + n);
            } else {
                throw new Error(`unknown buffer type ${b.type}`);
            }
            scene[b.name] = arr;
        }
        if (!scene.beauty) throw new Error('no beauty buffer');
        return scene;
    }

    const scenes = new Map();
    const loadScene = (url) => {
        if (!scenes.has(url)) scenes.set(url, fetchBytes(url).then(decodeScene));
        return scenes.get(url);
    };

    /* ---------------- display helpers ---------------- */
    const LUT_N = 4096;
    const toSRGB = new Uint8ClampedArray(LUT_N + 1);
    for (let i = 0; i <= LUT_N; i++) {
        const l = i / LUT_N;
        toSRGB[i] = Math.round(255 * (l <= 0.0031308 ? 12.92 * l : 1.055 * Math.pow(l, 1 / 2.4) - 0.055));
    }
    const fromSRGB8 = new Float32Array(256);
    for (let i = 0; i < 256; i++) {
        const s = i / 255;
        fromSRGB8[i] = s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
    }
    const disp = (v) => toSRGB[v >= 1 ? LUT_N : v > 0 ? (v * LUT_N) | 0 : 0];

    function passCanvas(W, H, fill) {
        const c = document.createElement('canvas');
        c.width = W; c.height = H;
        const ctx = c.getContext('2d');
        const img = ctx.createImageData(W, H), px = img.data;
        for (let i = 0, j = 0; i < W * H; i++, j += 4) { fill(i, px, j); px[j + 3] = 255; }
        ctx.putImageData(img, 0, 0);
        return c;
    }

    // A Cryptomatte viewer's look: one well-separated colour per object.
    function idColour(i) {
        if (i === 0) return [0, 0, 0];
        const h = (i * 0.618034) % 1, s = 0.65, l = 0.55;
        const f = (n) => {
            const k = (n + h * 12) % 12;
            return l - s * Math.min(l, 1 - l) * Math.max(-1, Math.min(k - 3, 9 - k, 1));
        };
        return [Math.round(255 * f(0)), Math.round(255 * f(8)), Math.round(255 * f(4))];
    }

    const fmt = (v, n = 3) => (v === Infinity ? 'inf' : v.toFixed(n));
    const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);

    function stagePixel(stage, ev, W, H) {
        const r = stage.getBoundingClientRect();
        const fx = Math.min(Math.max((ev.clientX - r.left) / r.width, 0), 0.9999);
        const fy = Math.min(Math.max((ev.clientY - r.top) / r.height, 0), 0.9999);
        return { fx, x: (fx * W) | 0, y: (fy * H) | 0 };
    }

    function fileLabel(demo, s, extra) {
        const el = demo.querySelector('.demo-file');
        const src = s.meta.source || {};
        if (el) el.innerHTML = `<b>${esc(s.meta.label)}</b> · ${src.width || s.W}×${src.height || s.H} · ${esc(extra)}`;
    }

    function failed(demo, err) {
        console.warn('FUK demo:', err);
        const out = demo.querySelector('.readout');
        if (out) out.textContent = 'The demo frame didn’t load.';
        demo.querySelectorAll('.stage-hint, .wipe-handle, .stage-label').forEach((n) => { n.hidden = true; });
    }

    // Load lazily when a demo first nears the viewport.
    function whenNear(el, fn) {
        const go = () => loadScene(el.dataset.scene).then((s) => fn(s), (e) => failed(el, e));
        if (!('IntersectionObserver' in window)) { go(); return; }
        const io = new IntersectionObserver((es) => {
            if (es.some((e) => e.isIntersecting)) { io.disconnect(); go(); }
        }, { rootMargin: '600px 0px' });
        io.observe(el);
    }

    /* =====================================================================
       AOV viewer: wipe between beauty and a pass
       ===================================================================== */
    const aov = document.getElementById('aov-demo');
    if (aov && aov.dataset.scene) whenNear(aov, (s) => {
        const { W, H } = s;
        const zm = s.meta.z || {};
        const zNear = zm.near ?? 0, zFar = zm.far ?? 1, zUnit = /metre/.test(zm.units || '') ? ' m' : '';

        const passes = {
            beauty: { label: 'RGBA', canvas: passCanvas(W, H, (i, px, j) => {
                px[j] = disp(s.beauty[i * 3]); px[j + 1] = disp(s.beauty[i * 3 + 1]); px[j + 2] = disp(s.beauty[i * 3 + 2]);
            }) },
        };
        // Log ramp when Z is positive: a subject at 1-3 against a room at 60-100
        // is a flat white cut-out on a linear ramp. Linear for 0-based Z.
        const useLog = zNear > 0 && zFar > zNear;
        const zMap = useLog
            ? ((lo, k) => (z) => 1 - (Math.log(Math.max(z, 1e-6)) - lo) * k)(Math.log(zNear), 1 / (Math.log(zFar) - Math.log(zNear)))
            : (z) => 1 - (z - zNear) / (zFar - zNear || 1);
        if (s.z) passes.depth = { label: 'depth.Z', canvas: passCanvas(W, H, (i, px, j) => {
            const v = Math.max(0, Math.min(1, zMap(s.z[i])));
            px[j] = px[j + 1] = px[j + 2] = Math.round(255 * v);
        }) };
        if (s.normal) passes.normal = { label: 'N.XYZ', canvas: passCanvas(W, H, (i, px, j) => {
            px[j] = Math.round(255 * (s.normal[i * 3] * 0.5 + 0.5));
            px[j + 1] = Math.round(255 * (s.normal[i * 3 + 1] * 0.5 + 0.5));
            px[j + 2] = Math.round(255 * (s.normal[i * 3 + 2] * 0.5 + 0.5));
        }) };
        if (s.crypto) {
            const pal = s.objects.map((_, i) => idColour(i));
            passes.crypto = { label: 'CryptoObject', canvas: passCanvas(W, H, (i, px, j) => {
                const c = pal[s.crypto[i]];
                px[j] = c[0]; px[j + 1] = c[1]; px[j + 2] = c[2];
            }) };
        }
        if (s.alpha) passes.alpha = { label: 'A', canvas: passCanvas(W, H, (i, px, j) => { px[j] = px[j + 1] = px[j + 2] = s.alpha[i]; }) };

        const stage = aov.querySelector('.stage');
        const canvas = stage.querySelector('canvas');
        canvas.width = W; canvas.height = H;
        const ctx = canvas.getContext('2d');
        const handle = stage.querySelector('.wipe-handle');
        const labelL = stage.querySelector('.stage-label.l');
        const labelR = stage.querySelector('.stage-label.r');
        const hint = stage.querySelector('.stage-hint');
        const out = aov.querySelector('.readout');
        const buttons = [...aov.querySelectorAll('[data-pass]')];
        buttons.forEach((b) => { b.hidden = !passes[b.dataset.pass]; });
        let mode = passes.depth ? 'depth' : 'beauty', split = 0.5;
        fileLabel(aov, s, 'float');

        function draw() {
            ctx.drawImage(passes.beauty.canvas, 0, 0);
            const wipe = mode !== 'beauty';
            if (wipe) {
                const sx = Math.round(split * W);
                if (sx < W) ctx.drawImage(passes[mode].canvas, sx, 0, W - sx, H, sx, 0, W - sx, H);
            }
            handle.hidden = !wipe;
            labelR.hidden = !wipe;
            handle.style.left = (split * 100) + '%';
            labelL.textContent = 'RGBA';
            labelR.textContent = passes[mode].label;
            stage.classList.toggle('wipe', wipe);
            stage.setAttribute('aria-valuenow', Math.round(split * 100));
            buttons.forEach((o) => o.setAttribute('aria-pressed', o.dataset.pass === mode));
        }

        function probe(x, y) {
            const i = y * W + x;
            const rgb = [s.beauty[i * 3], s.beauty[i * 3 + 1], s.beauty[i * 3 + 2]];
            let html = `<span>px <b>${x},${y}</b></span><span>RGB <b>${fmt(rgb[0])} ${fmt(rgb[1])} ${fmt(rgb[2])}</b></span>`;
            if (s.z) html += `<span>Z <b>${fmt(s.z[i], 2)}${zUnit}</b></span>`;
            if (s.normal) html += `<span>N <b>${fmt(s.normal[i * 3], 2)} ${fmt(s.normal[i * 3 + 1], 2)} ${fmt(s.normal[i * 3 + 2], 2)}</b></span>`;
            if (s.crypto) html += `<span>id <b>${esc(s.objects[s.crypto[i]])}</b></span>`;
            out.innerHTML = html;
        }

        buttons.forEach((b) => b.addEventListener('click', () => { mode = b.dataset.pass; draw(); }));

        let dragging = false;
        stage.addEventListener('pointerdown', (e) => {
            dragging = true; stage.setPointerCapture(e.pointerId);
            const p = stagePixel(stage, e, W, H); split = p.fx; draw(); probe(p.x, p.y);
            hint.classList.add('gone');
        });
        stage.addEventListener('pointermove', (e) => {
            const p = stagePixel(stage, e, W, H);
            if (dragging) { split = p.fx; draw(); }
            probe(p.x, p.y);
        });
        const end = () => { dragging = false; };
        stage.addEventListener('pointerup', end);
        stage.addEventListener('pointercancel', end);
        stage.addEventListener('keydown', (e) => {
            if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
            e.preventDefault();
            split = Math.min(1, Math.max(0, split + (e.key === 'ArrowRight' ? 0.05 : -0.05)));
            draw(); hint.classList.add('gone');
        });

        draw();
        probe((W * 0.55) | 0, (H * 0.55) | 0);
    });

    /* =====================================================================
       Exposure: float vs 8-bit, side by side at one exposure
       Wipe view: float left of the handle, 8-bit right of it. 8-bit is the
       baked SDR original when there is one, otherwise this frame clamped and
       quantised the way an 8-bit file would store it.
       Over-white view: the frame dimmed to grey, with every pixel stored
       above 1.0 coloured by how many stops over white it sits.
       ===================================================================== */
    const STOP_BANDS = [ // [lower bound in stops over 1.0, colour, legend]
        [0, [255, 214, 64], '+0–1'],
        [1, [255, 140, 26], '+1–2'],
        [2, [240, 60, 48], '+2–3'],
        [3, [214, 51, 255], '+3 stops'],
    ];
    const bandOf = (stops) => { let b = 0; for (let k = 1; k < STOP_BANDS.length; k++) if (stops >= STOP_BANDS[k][0]) b = k; return b; };

    const expo = document.getElementById('expo-demo');
    if (expo && expo.dataset.scene) whenNear(expo, (s) => {
        const { W, H } = s, N = W * H;
        const sdr = new Float32Array(N * 3);
        if (s.sdr) for (let i = 0; i < N * 3; i++) sdr[i] = fromSRGB8[s.sdr[i]];
        else for (let i = 0; i < N * 3; i++) sdr[i] = fromSRGB8[disp(s.beauty[i])];
        const peak = s.meta.peak, over = s.meta.clippedFraction;

        // Stops over white per pixel (-1 = at or below 1.0); fixed, so computed once.
        const stops = new Float32Array(N);
        const bandArea = new Float64Array(STOP_BANDS.length);
        for (let i = 0; i < N; i++) {
            const m = Math.max(s.beauty[i * 3], s.beauty[i * 3 + 1], s.beauty[i * 3 + 2]);
            stops[i] = m > 1 ? Math.log2(m) : -1;
            if (m > 1) bandArea[bandOf(stops[i])]++;
        }

        const stage = expo.querySelector('.stage');
        const canvas = stage.querySelector('canvas');
        canvas.width = W; canvas.height = H;
        const ctx = canvas.getContext('2d');
        const img = ctx.createImageData(W, H), px = img.data;
        const handle = stage.querySelector('.wipe-handle');
        const labelL = stage.querySelector('.stage-label.l');
        const labelR = stage.querySelector('.stage-label.r');
        const hint = stage.querySelector('.stage-hint');
        const slider = expo.querySelector('input[type="range"]');
        const outEv = expo.querySelector('output');
        const out = expo.querySelector('.readout');
        const buttons = [...expo.querySelectorAll('[data-view]')];
        let view = 'wipe', split = 0.5, last = null;

        // Start the handle across the frame's main highlight, so one light is
        // seen both ways on load. Weight each column by how far over white its
        // pixels sit, smooth, and take the peak.
        if (peak > 1) {
            const col = new Float32Array(W);
            for (let i = 0; i < N; i++) if (stops[i] >= 0) col[i % W] += 1 + stops[i];
            let best = -1, bestX = W / 2;
            const r = Math.max(4, W >> 6);
            for (let x = 0; x < W; x++) {
                let sum = 0;
                for (let k = Math.max(0, x - r); k <= Math.min(W - 1, x + r); k++) sum += col[k];
                if (sum > best) { best = sum; bestX = x; }
            }
            split = Math.min(0.9, Math.max(0.1, bestX / W));
        }

        function draw() {
            const ev = parseFloat(slider.value), gain = Math.pow(2, ev);
            if (view === 'wipe') {
                const sx = Math.round(split * W);
                for (let y = 0; y < H; y++) {
                    for (let x = 0; x < W; x++) {
                        const i = y * W + x, j = i * 4, buf = x < sx ? s.beauty : sdr;
                        px[j] = disp(buf[i * 3] * gain);
                        px[j + 1] = disp(buf[i * 3 + 1] * gain);
                        px[j + 2] = disp(buf[i * 3 + 2] * gain);
                        px[j + 3] = 255;
                    }
                }
            } else {
                for (let i = 0, j = 0; i < N; i++, j += 4) {
                    if (stops[i] >= 0) {
                        const c = STOP_BANDS[bandOf(stops[i])][1];
                        px[j] = c[0]; px[j + 1] = c[1]; px[j + 2] = c[2];
                    } else {
                        const l = 0.2126 * s.beauty[i * 3] + 0.7152 * s.beauty[i * 3 + 1] + 0.0722 * s.beauty[i * 3 + 2];
                        px[j] = px[j + 1] = px[j + 2] = disp(l * gain) * 0.55;
                    }
                    px[j + 3] = 255;
                }
            }
            ctx.putImageData(img, 0, 0);
            const wipe = view === 'wipe';
            handle.hidden = !wipe;
            labelR.hidden = !wipe;
            handle.style.left = (split * 100) + '%';
            labelL.textContent = wipe ? 'EXR · float' : 'stored above 1.0';
            stage.classList.toggle('wipe', wipe);
            stage.setAttribute('aria-valuenow', Math.round(split * 100));
            buttons.forEach((b) => b.setAttribute('aria-pressed', b.dataset.view === view));
            outEv.textContent = (ev > 0 ? '+' : '') + ev.toFixed(1);
            if (last) probe(last.x, last.y); else summary();
        }

        function summary() {
            if (view === 'stops') {
                out.innerHTML = STOP_BANDS.map(([, c, name], k) =>
                    `<span><i class="swatch" style="background:rgb(${c})"></i>${name} <b>${(100 * bandArea[k] / N).toFixed(2)}%</b></span>`).join('');
                return;
            }
            out.innerHTML = peak > 1
                ? `<span>float peak <b>${peak.toFixed(2)}</b></span><span class="ok">${Math.log2(peak).toFixed(1)} stops over white kept</span>` +
                  `<span class="warn">${(100 * over).toFixed(1)}% of the frame above 1.0, past what 8-bit holds</span>`
                : `<span>peak <b>${peak.toFixed(3)}</b></span><span>Nothing stored above 1.0 in this frame</span>`;
        }

        function probe(x, y) {
            const i = y * W + x;
            const f = [s.beauty[i * 3], s.beauty[i * 3 + 1], s.beauty[i * 3 + 2]];
            const b = [sdr[i * 3], sdr[i * 3 + 1], sdr[i * 3 + 2]];
            out.innerHTML =
                `<span>px <b>${x},${y}</b></span>` +
                `<span>float <b>${fmt(f[0])} ${fmt(f[1])} ${fmt(f[2])}</b></span>` +
                `<span>8-bit <b>${fmt(b[0])} ${fmt(b[1])} ${fmt(b[2])}</b></span>` +
                (stops[i] >= 0 ? `<span class="ok">+${stops[i].toFixed(1)} stops over white</span>` : '');
        }

        buttons.forEach((b) => b.addEventListener('click', () => { view = b.dataset.view; draw(); }));
        slider.addEventListener('input', () => { hint.classList.add('gone'); draw(); });

        let dragging = false;
        stage.addEventListener('pointerdown', (e) => {
            if (view !== 'wipe') return;
            dragging = true; stage.setPointerCapture(e.pointerId);
            const p = stagePixel(stage, e, W, H); split = p.fx; last = p; draw();
            hint.classList.add('gone');
        });
        stage.addEventListener('pointermove', (e) => {
            const p = stagePixel(stage, e, W, H); last = p;
            if (dragging) { split = p.fx; draw(); } else probe(p.x, p.y);
        });
        const end = () => { dragging = false; };
        stage.addEventListener('pointerup', end);
        stage.addEventListener('pointercancel', end);
        stage.addEventListener('pointerleave', () => { if (!dragging) { last = null; summary(); } });
        stage.addEventListener('keydown', (e) => {
            if (view !== 'wipe' || (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight')) return;
            e.preventDefault();
            split = Math.min(1, Math.max(0, split + (e.key === 'ArrowRight' ? 0.05 : -0.05)));
            draw(); hint.classList.add('gone');
        });

        fileLabel(expo, s, 'exposure check');
        draw();
    });
})();
