/* FUK landing page: interactive AOV viewer, exposure demo, small UI bits.
   The "render" is a tiny CPU ray tracer so the demos show real per-pixel
   float data (depth, normals, IDs, >1.0 highlights) without shipping images. */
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
       Ray tracer
       ===================================================================== */
    const W = 800, H = 450;
    const OBJECTS = [
        null,
        { name: 'ground' },
        { name: 'hero_sphere', c: [-1.3, 0.8, -0.2], r: 0.8, albedo: [0.42, 0.16, 0.78], mirror: 0, spec: 1.2 },
        { name: 'chrome_ball', c: [0.45, 0.55, 0.55], r: 0.55, albedo: [0.9, 0.9, 0.88], mirror: 0.7, spec: 0 },
        { name: 'practical',   c: [1.6, 0.32, -0.5],  r: 0.32, emit: [6.0, 3.3, 1.3] },
        { name: 'prop',        c: [0.98, 0.18, 1.4],  r: 0.18, albedo: [0.95, 0.5, 0.12], mirror: 0, spec: 0.6 },
    ];
    const CRYPTO = [[0, 0, 0], [0.18, 0.55, 0.62], [0.93, 0.32, 0.55], [0.98, 0.78, 0.2], [0.35, 0.85, 0.4], [0.45, 0.45, 1.0]];

    const norm = (v) => { const l = Math.hypot(v[0], v[1], v[2]); return [v[0] / l, v[1] / l, v[2] / l]; };
    const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const SUN = norm([0.55, 0.22, -1]);
    const FILL = norm([-0.6, 0.7, 0.8]);

    function sky(d) {
        const t = Math.sqrt(Math.max(d[1], 0));
        const r = 0.82 * (1 - t) + 0.12 * t, g = 0.66 * (1 - t) + 0.17 * t, b = 0.78 * (1 - t) + 0.45 * t;
        const cs = Math.max(dot(d, SUN), 0);
        const core = Math.pow(cs, 900), halo = Math.pow(cs, 24);
        return [r + 14 * core + 1.2 * halo, g + 12.5 * core + 0.9 * halo, b + 10 * core + 0.6 * halo];
    }

    // Nearest hit from origin o along unit dir d. Returns [t, id] or null.
    function hit(o, d, skipId) {
        let best = Infinity, id = 0;
        for (let i = 2; i < OBJECTS.length; i++) {
            if (i === skipId) continue;
            const s = OBJECTS[i];
            const ox = o[0] - s.c[0], oy = o[1] - s.c[1], oz = o[2] - s.c[2];
            const b = ox * d[0] + oy * d[1] + oz * d[2];
            const c = ox * ox + oy * oy + oz * oz - s.r * s.r;
            const disc = b * b - c;
            if (disc < 0) continue;
            const t = -b - Math.sqrt(disc);
            if (t > 1e-4 && t < best) { best = t; id = i; }
        }
        if (d[1] < -1e-6 && skipId !== 1) {
            const t = -o[1] / d[1];
            if (t > 1e-4 && t < best) { best = t; id = 1; }
        }
        return id ? [best, id] : null;
    }

    function shadowed(p, l, selfId) {
        const h = hit(p, l, selfId);
        return h !== null && h[1] !== 4; // the practical is a light, not an occluder
    }

    // Diffuse-ish shading at a surface point (no recursion).
    function shade(p, n, id, d, depth) {
        const s = OBJECTS[id];
        if (s.emit) return s.emit.slice();
        let albedo, mirror = 0, spec = 0;
        if (id === 1) {
            const ch = (Math.floor(p[0] * 2) + Math.floor(p[2] * 2)) & 1;
            const g = ch ? 0.2 : 0.15;
            albedo = [g, g, g * 1.04];
        } else { albedo = s.albedo; mirror = s.mirror; spec = s.spec; }

        const amb = 0.28 + 0.22 * (n[1] * 0.5 + 0.5);
        let r = albedo[0] * amb * 0.75, g = albedo[1] * amb * 0.8, b = albedo[2] * amb * 1.0;

        const ndl = dot(n, SUN);
        if (ndl > 0 && !shadowed(p, SUN, id)) {
            const k = 2.4 * ndl;
            r += albedo[0] * k; g += albedo[1] * k * 0.93; b += albedo[2] * k * 0.84;
            if (spec) {
                const hv = norm([SUN[0] - d[0], SUN[1] - d[1], SUN[2] - d[2]]);
                const sp = spec * Math.pow(Math.max(dot(n, hv), 0), 90) * 6;
                r += sp; g += sp * 0.95; b += sp * 0.9;
            }
        }
        const ndf = Math.max(dot(n, FILL), 0) * 0.55;
        r += albedo[0] * ndf * 0.6; g += albedo[1] * ndf * 0.7; b += albedo[2] * ndf;

        // Warm bounce from the practical light
        const L = OBJECTS[4];
        const lx = L.c[0] - p[0], ly = L.c[1] - p[1], lz = L.c[2] - p[2];
        const ld2 = lx * lx + ly * ly + lz * lz, ld = Math.sqrt(ld2);
        const ndp = (n[0] * lx + n[1] * ly + n[2] * lz) / ld;
        if (ndp > 0 && id !== 4) {
            const k = ndp * (L.r * L.r) / ld2 * 1.6;
            r += albedo[0] * L.emit[0] * k; g += albedo[1] * L.emit[1] * k; b += albedo[2] * L.emit[2] * k;
        }

        if (mirror && depth === 0) {
            const dn = 2 * dot(d, n);
            const rd = norm([d[0] - dn * n[0], d[1] - dn * n[1], d[2] - dn * n[2]]);
            const rc = trace(p, rd, 1, id);
            const fres = mirror + (1 - mirror) * Math.pow(1 - Math.max(-dot(d, n), 0), 5);
            r = r * (1 - fres) + rc[0] * fres; g = g * (1 - fres) + rc[1] * fres; b = b * (1 - fres) + rc[2] * fres;
        }

        if (id === 1) { // distance haze toward the horizon
            const dist = Math.hypot(p[0], p[2] - 6.6);
            const f = 1 - Math.exp(-dist * 0.045);
            r = r * (1 - f) + 0.8 * f; g = g * (1 - f) + 0.65 * f; b = b * (1 - f) + 0.76 * f;
        }
        return [r, g, b];
    }

    function surfaceNormal(p, id) {
        if (id === 1) return [0, 1, 0];
        const s = OBJECTS[id];
        return [(p[0] - s.c[0]) / s.r, (p[1] - s.c[1]) / s.r, (p[2] - s.c[2]) / s.r];
    }

    function trace(o, d, depth, skipId) {
        const h = hit(o, d, skipId);
        if (!h) return sky(d);
        const p = [o[0] + d[0] * h[0], o[1] + d[1] * h[0], o[2] + d[2] * h[0]];
        return shade(p, surfaceNormal(p, h[1]), h[1], d, depth);
    }

    let scene = null;
    function render() {
        if (scene) return scene;
        const N = W * H;
        const hdr = new Float32Array(N * 3), z = new Float32Array(N), nrm = new Float32Array(N * 3), ids = new Uint8Array(N);
        const eye = [0.2, 1.6, 6.6], target = [0.1, 0.55, 0];
        const fw = norm([target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]]);
        const rt = norm([-fw[2], 0, fw[0]]);
        const up = [rt[1] * fw[2] - rt[2] * fw[1], rt[2] * fw[0] - rt[0] * fw[2], rt[0] * fw[1] - rt[1] * fw[0]];
        const tanY = Math.tan((36 / 2) * Math.PI / 180), tanX = tanY * W / H;

        for (let y = 0; y < H; y++) {
            const v = (1 - (y + 0.5) / H * 2) * tanY;
            for (let x = 0; x < W; x++) {
                const u = ((x + 0.5) / W * 2 - 1) * tanX;
                const d = norm([fw[0] + rt[0] * u + up[0] * v, fw[1] + rt[1] * u + up[1] * v, fw[2] + rt[2] * u + up[2] * v]);
                const i = y * W + x;
                const h = hit(eye, d, 0);
                let c;
                if (!h) { c = sky(d); z[i] = Infinity; }
                else {
                    const p = [eye[0] + d[0] * h[0], eye[1] + d[1] * h[0], eye[2] + d[2] * h[0]];
                    const n = surfaceNormal(p, h[1]);
                    c = shade(p, n, h[1], d, 0);
                    z[i] = h[0] * dot(d, fw);
                    nrm[i * 3] = n[0]; nrm[i * 3 + 1] = n[1]; nrm[i * 3 + 2] = n[2];
                    ids[i] = h[1];
                }
                hdr[i * 3] = c[0]; hdr[i * 3 + 1] = c[1]; hdr[i * 3 + 2] = c[2];
            }
        }
        let peak = 0;
        for (let i = 0; i < hdr.length; i++) if (hdr[i] > peak) peak = hdr[i];
        scene = { hdr, z, nrm, ids, peak };
        return scene;
    }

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
    const disp = (v) => toSRGB[v >= 1 ? LUT_N : v <= 0 ? 0 : (v * LUT_N) | 0];

    function makeCanvas() {
        const c = document.createElement('canvas');
        c.width = W; c.height = H;
        return c;
    }

    function passCanvas(fill) {
        const c = makeCanvas(), ctx = c.getContext('2d');
        const img = ctx.createImageData(W, H), px = img.data;
        for (let i = 0, j = 0; i < W * H; i++, j += 4) { fill(i, px, j); px[j + 3] = 255; }
        ctx.putImageData(img, 0, 0);
        return c;
    }

    const fmt = (v, n = 3) => (v === Infinity ? 'inf' : v.toFixed(n));

    function stagePixel(stage, ev) {
        const r = stage.getBoundingClientRect();
        const fx = Math.min(Math.max((ev.clientX - r.left) / r.width, 0), 0.9999);
        const fy = Math.min(Math.max((ev.clientY - r.top) / r.height, 0), 0.9999);
        return { fx, x: (fx * W) | 0, y: (fy * H) | 0 };
    }

    // Render lazily when a demo first nears the viewport.
    function whenNear(el, fn) {
        if (!('IntersectionObserver' in window)) { fn(); return; }
        const io = new IntersectionObserver((es) => {
            if (es.some((e) => e.isIntersecting)) { io.disconnect(); fn(); }
        }, { rootMargin: '400px 0px' });
        io.observe(el);
    }

    /* =====================================================================
       AOV viewer: wipe between beauty and a pass
       ===================================================================== */
    const aov = document.getElementById('aov-demo');
    if (aov) whenNear(aov, () => {
        const s = render();
        const zs = s.z, zMin = 4.5, zMax = 16;
        const passes = {
            beauty: { label: 'RGBA', canvas: passCanvas((i, px, j) => { px[j] = disp(s.hdr[i * 3]); px[j + 1] = disp(s.hdr[i * 3 + 1]); px[j + 2] = disp(s.hdr[i * 3 + 2]); }) },
            depth: { label: 'depth.Z', canvas: passCanvas((i, px, j) => {
                const v = zs[i] === Infinity ? 0 : Math.max(0, Math.min(1, 1 - (zs[i] - zMin) / (zMax - zMin)));
                px[j] = px[j + 1] = px[j + 2] = Math.round(255 * Math.pow(v, 1.4));
            }) },
            normal: { label: 'normal.RGB', canvas: passCanvas((i, px, j) => {
                if (!s.ids[i]) { px[j] = px[j + 1] = px[j + 2] = 0; return; }
                px[j] = Math.round(255 * (s.nrm[i * 3] * 0.5 + 0.5));
                px[j + 1] = Math.round(255 * (s.nrm[i * 3 + 1] * 0.5 + 0.5));
                px[j + 2] = Math.round(255 * (s.nrm[i * 3 + 2] * 0.5 + 0.5));
            }) },
            crypto: { label: 'crypto_object', canvas: passCanvas((i, px, j) => {
                const c = CRYPTO[s.ids[i]];
                px[j] = 255 * c[0]; px[j + 1] = 255 * c[1]; px[j + 2] = 255 * c[2];
            }) },
            alpha: { label: 'A', canvas: passCanvas((i, px, j) => { px[j] = px[j + 1] = px[j + 2] = s.ids[i] > 1 ? 255 : 0; }) },
        };

        const stage = aov.querySelector('.stage');
        const canvas = stage.querySelector('canvas');
        canvas.width = W; canvas.height = H;
        const ctx = canvas.getContext('2d');
        const handle = stage.querySelector('.wipe-handle');
        const labelL = stage.querySelector('.stage-label.l');
        const labelR = stage.querySelector('.stage-label.r');
        const hint = stage.querySelector('.stage-hint');
        const out = aov.querySelector('.readout');
        const buttons = aov.querySelectorAll('[data-pass]');
        let mode = 'depth', split = 0.5;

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
        }

        function probe(x, y) {
            const i = y * W + x, id = s.ids[i];
            const rgb = [s.hdr[i * 3], s.hdr[i * 3 + 1], s.hdr[i * 3 + 2]];
            const n = id ? `${fmt(s.nrm[i * 3], 2)} ${fmt(s.nrm[i * 3 + 1], 2)} ${fmt(s.nrm[i * 3 + 2], 2)}` : '—';
            out.innerHTML =
                `<span>px <b>${x},${y}</b></span>` +
                `<span>RGB <b>${fmt(rgb[0])} ${fmt(rgb[1])} ${fmt(rgb[2])}</b></span>` +
                `<span>Z <b>${fmt(s.z[i], 2)}</b></span>` +
                `<span>N <b>${n}</b></span>` +
                `<span>id <b>${id ? OBJECTS[id].name : 'sky'}</b></span>`;
        }

        buttons.forEach((b) => b.addEventListener('click', () => {
            mode = b.dataset.pass;
            buttons.forEach((o) => o.setAttribute('aria-pressed', o === b));
            draw();
        }));

        let dragging = false;
        stage.addEventListener('pointerdown', (e) => {
            dragging = true; stage.setPointerCapture(e.pointerId);
            const p = stagePixel(stage, e); split = p.fx; draw(); probe(p.x, p.y);
            hint.classList.add('gone');
        });
        stage.addEventListener('pointermove', (e) => {
            const p = stagePixel(stage, e);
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
        probe((W * 0.3) | 0, (H * 0.55) | 0);
    });

    /* =====================================================================
       Exposure: 8-bit SDR vs 32-bit float
       ===================================================================== */
    const expo = document.getElementById('expo-demo');
    if (expo) whenNear(expo, () => {
        const s = render();
        const N = W * H;
        // What an 8-bit SDR delivery keeps: clamp to [0,1], quantise, decode.
        const sdr = new Float32Array(N * 3);
        for (let i = 0; i < N * 3; i++) {
            const v = Math.min(Math.max(s.hdr[i], 0), 1);
            sdr[i] = fromSRGB8[disp(v)];
        }
        let clippedSrc = 0;
        for (let i = 0; i < N; i++) if (s.hdr[i * 3] > 1 || s.hdr[i * 3 + 1] > 1 || s.hdr[i * 3 + 2] > 1) clippedSrc++;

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
            const buf = src === 'float' ? s.hdr : sdr;
            for (let i = 0, j = 0; i < N; i++, j += 4) {
                px[j] = disp(buf[i * 3] * gain);
                px[j + 1] = disp(buf[i * 3 + 1] * gain);
                px[j + 2] = disp(buf[i * 3 + 2] * gain);
                px[j + 3] = 255;
            }
            ctx.putImageData(img, 0, 0);
            outEv.textContent = (ev > 0 ? '+' : '') + ev.toFixed(1);
            label.textContent = src === 'float' ? 'EXR · 32-bit float' : 'SDR · 8-bit';
            if (last) probe(last.x, last.y); else summary();
        }

        function summary() {
            const pct = (100 * clippedSrc / N).toFixed(1);
            out.innerHTML = src === 'float'
                ? `<span>peak <b>${s.peak.toFixed(2)}</b></span><span class="ok">${Math.log2(s.peak).toFixed(1)} stops above 1.0 preserved</span>`
                : `<span>peak <b>1.000</b></span><span class="warn">${pct}% of pixels clipped at 1.0. That detail is gone</span>`;
        }

        function probe(x, y) {
            const i = y * W + x, buf = src === 'float' ? s.hdr : sdr;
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
        stage.addEventListener('pointermove', (e) => { const p = stagePixel(stage, e); last = p; probe(p.x, p.y); });
        stage.addEventListener('pointerleave', () => { last = null; summary(); });

        draw();
    });
})();
