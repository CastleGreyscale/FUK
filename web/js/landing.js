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
       Exposure: 8-bit SDR vs 32-bit float
       ===================================================================== */
    const expo = document.getElementById('expo-demo');
    if (expo && expo.dataset.scene) whenNear(expo, (s) => {
        const { W, H } = s, N = W * H;
        // The 8-bit side: the baked SDR original when there is one, otherwise
        // what an 8-bit delivery of this frame keeps (clamp to 1, quantise).
        const sdr = new Float32Array(N * 3);
        if (s.sdr) for (let i = 0; i < N * 3; i++) sdr[i] = fromSRGB8[s.sdr[i]];
        else for (let i = 0; i < N * 3; i++) sdr[i] = fromSRGB8[disp(s.beauty[i])];
        const peak = s.meta.peak, clipped = s.meta.clippedFraction;

        const canvas = expo.querySelector('canvas');
        canvas.width = W; canvas.height = H;
        const ctx = canvas.getContext('2d');
        const img = ctx.createImageData(W, H), px = img.data;
        const slider = expo.querySelector('input[type="range"]');
        const outEv = expo.querySelector('output');
        const out = expo.querySelector('.readout');
        const label = expo.querySelector('.stage-label.l');
        const hint = expo.querySelector('.stage-hint');
        const buttons = expo.querySelectorAll('[data-depth]');
        let src = 'float', last = null;

        function draw() {
            const ev = parseFloat(slider.value), gain = Math.pow(2, ev);
            const buf = src === 'float' ? s.beauty : sdr;
            for (let i = 0, j = 0; i < N; i++, j += 4) {
                px[j] = disp(buf[i * 3] * gain);
                px[j + 1] = disp(buf[i * 3 + 1] * gain);
                px[j + 2] = disp(buf[i * 3 + 2] * gain);
                px[j + 3] = 255;
            }
            ctx.putImageData(img, 0, 0);
            outEv.textContent = (ev > 0 ? '+' : '') + ev.toFixed(1);
            label.textContent = src === 'float' ? 'EXR · float' : 'SDR · 8-bit';
            if (last) probe(last.x, last.y); else summary();
        }

        function summary() {
            out.innerHTML = src === 'float'
                ? (peak > 1
                    ? `<span>peak <b>${peak.toFixed(2)}</b></span><span class="ok">${Math.log2(peak).toFixed(1)} stops above 1.0 preserved</span>`
                    : `<span>peak <b>${peak.toFixed(3)}</b></span>`)
                : `<span>peak <b>1.000</b></span><span class="warn">${(100 * clipped).toFixed(1)}% of pixels clipped at 1.0. That detail is gone</span>`;
        }

        function probe(x, y) {
            const i = y * W + x, buf = src === 'float' ? s.beauty : sdr;
            const v = [buf[i * 3], buf[i * 3 + 1], buf[i * 3 + 2]];
            const clip = src !== 'float' && v.every((c) => c >= 0.999);
            out.innerHTML =
                `<span>px <b>${x},${y}</b></span>` +
                `<span>stored <b>${fmt(v[0])} ${fmt(v[1])} ${fmt(v[2])}</b></span>` +
                (clip ? '<span class="warn">clipped</span>' : (Math.max(...v) > 1 ? '<span class="ok">above white</span>' : ''));
        }

        buttons.forEach((b) => b.addEventListener('click', () => {
            src = b.dataset.depth;
            buttons.forEach((o) => o.setAttribute('aria-pressed', o === b));
            draw();
        }));
        slider.addEventListener('input', () => { hint.classList.add('gone'); draw(); });

        const stage = expo.querySelector('.stage');
        stage.addEventListener('pointermove', (e) => { const p = stagePixel(stage, e, W, H); last = p; probe(p.x, p.y); });
        stage.addEventListener('pointerleave', () => { last = null; summary(); });

        fileLabel(expo, s, 'exposure check');
        draw();
    });
})();
