/**
 * HdrStats — what an SDR -> HDR conversion did, from the runner's measurement
 * (ltx_hdr_runner._measure). Luminance of scene-linear Rec.709; 1.0 is diffuse
 * white, and "stops" are log2 of that.
 *
 * Histogram: one bar per half stop. Bar height is on a square-root scale so
 * the highlight bins (often under 1%) stay visible next to the midtone bulk;
 * each bar is split by share into pixels that were clipped in the source
 * (orange, on top) and the rest (blue). Colours validated against the card
 * surface (#252525) with the dataviz palette checker.
 */

import { useMemo, useState } from 'react';

const SLOT = 12;          // px per bin: 10px bar + 2px surface gap
const BAR = 10;
const PLOT_H = 64;
const AXIS_H = 14;
const GAP = 2;            // between stacked segments
const RADIUS = 4;

const fmtPct = (v) => {
  if (v == null) return '—';
  const pct = 100 * v;
  return `${pct > 0 && pct < 0.1 ? pct.toFixed(2) : pct.toFixed(1)}%`;
};
const fmtLin = (v) => (v == null ? '—' : v >= 10 ? v.toFixed(1) : v.toFixed(2));
const fmtStops = (s) => `${s >= 0 ? '+' : '−'}${Math.abs(s).toFixed(1)}`;

// Rect with only its top corners rounded: square at the baseline / joint.
function topRounded(x, y, w, h) {
  const r = Math.min(RADIUS, h, w / 2);
  return `M${x},${y + h}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}`
    + `Q${x + w},${y} ${x + w},${y + r}V${y + h}Z`;
}

function useBins(histogram) {
  return useMemo(() => {
    if (!histogram?.all?.length) return null;
    const { lo, step, all, clipped } = histogram;
    const last = all.length - 1;
    const zeroBin = Math.floor((0 - lo) / step);
    // Trim empty ends, but keep the bin holding 1.0 so the marker always shows.
    let first = all.findIndex((v) => v >= 1e-4);
    let end = last - [...all].reverse().findIndex((v) => v >= 1e-4);
    if (first < 0) { first = zeroBin; end = zeroBin; }
    first = Math.min(first, zeroBin);
    end = Math.max(end, zeroBin);
    const bins = [];
    for (let i = first; i <= end; i++) {
      bins.push({
        from: lo + i * step,
        to: lo + (i + 1) * step,
        openLow: i === 0,
        openHigh: i === last,
        share: all[i],
        clipped: clipped ? clipped[i] : null,
      });
    }
    return { bins, lo: lo + first * step, step };
  }, [histogram]);
}

function binLabel(b) {
  if (b.openLow) return `below ${fmtStops(b.to)} stops`;
  if (b.openHigh) return `above ${fmtStops(b.from)} stops`;
  return `${fmtStops(b.from)} to ${fmtStops(b.to)} stops (${fmtLin(2 ** b.from)}–${fmtLin(2 ** b.to)})`;
}

function Histogram({ data, hasClipped }) {
  const [hover, setHover] = useState(null);
  const { bins, lo, step } = data;
  const width = bins.length * SLOT;
  const maxRoot = Math.sqrt(Math.max(...bins.map((b) => b.share), 1e-9));
  const xOfStop = (s) => ((s - lo) / step) * SLOT;

  // Even-stop ticks inside the drawn range.
  const ticks = [];
  for (let s = Math.ceil(lo / 2) * 2; s <= lo + bins.length * step; s += 2) ticks.push(s);

  const active = hover != null ? bins[hover] : null;

  return (
    <div className="hdr-stats-chart" onMouseLeave={() => setHover(null)}>
      <svg
        viewBox={`0 0 ${width} ${PLOT_H + AXIS_H}`}
        width="100%"
        role="img"
        aria-label="Output luminance histogram, share of pixels per half stop"
      >
        {/* 1.0 (diffuse white) marker */}
        <line
          className="hdr-stats-marker"
          x1={xOfStop(0)} x2={xOfStop(0)} y1={0} y2={PLOT_H}
        />
        {bins.map((b, i) => {
          const x = i * SLOT + (SLOT - BAR) / 2;
          const h = (Math.sqrt(b.share) / maxRoot) * PLOT_H;
          const clipShare = hasClipped && b.share > 0 ? Math.min(b.clipped / b.share, 1) : 0;
          let hClip = h * clipShare;
          let hRest = h - hClip;
          // Keep the 2px joint only when both segments are worth drawing.
          if (hClip >= 1 && hRest >= 1) { hRest = Math.max(hRest - GAP, 0.5); }
          const yRest = PLOT_H - hRest;
          const yClip = yRest - (hRest >= 1 && hClip >= 1 ? GAP : 0) - hClip;
          const restOnTop = hClip < 1;
          return (
            <g key={b.from} className={hover === i ? 'is-hover' : undefined}>
              {hRest >= 0.5 && (
                <path
                  className="hdr-stats-bar hdr-stats-bar--rest"
                  d={restOnTop ? topRounded(x, yRest, BAR, hRest)
                    : `M${x},${PLOT_H}V${yRest}H${x + BAR}V${PLOT_H}Z`}
                />
              )}
              {hClip >= 1 && (
                <path className="hdr-stats-bar hdr-stats-bar--clipped"
                      d={topRounded(x, yClip, BAR, hClip)} />
              )}
              {/* Hit target: the whole column, bigger than the mark. */}
              <rect
                x={i * SLOT} y={0} width={SLOT} height={PLOT_H}
                fill="transparent"
                tabIndex={0}
                aria-label={`${binLabel(b)}: ${fmtPct(b.share)} of pixels`}
                onMouseEnter={() => setHover(i)}
                onFocus={() => setHover(i)}
                onBlur={() => setHover(null)}
              />
            </g>
          );
        })}
        <line className="hdr-stats-axis" x1={0} x2={width} y1={PLOT_H + 0.5} y2={PLOT_H + 0.5} />
        {ticks.map((s) => (
          <text key={s} className="hdr-stats-tick" x={xOfStop(s)} y={PLOT_H + AXIS_H - 3}
                textAnchor="middle">
            {s === 0 ? '1.0' : fmtStops(s).replace('.0', '')}
          </text>
        ))}
      </svg>

      {active && (
        <div
          className="hdr-stats-tooltip"
          style={{ left: `${((hover + 0.5) / bins.length) * 100}%` }}
        >
          <div className="hdr-stats-tooltip-title">{binLabel(active)}</div>
          <div>{fmtPct(active.share)} of pixels</div>
          {hasClipped && active.share > 0 && (
            <div>{fmtPct(active.clipped)} were clipped in the source</div>
          )}
        </div>
      )}
    </div>
  );
}

function Tile({ label, value, sub }) {
  return (
    <div className="hdr-stats-tile">
      <div className="hdr-stats-tile-label">{label}</div>
      <div className="hdr-stats-tile-value">{value}</div>
      {sub && <div className="hdr-stats-tile-sub">{sub}</div>}
    </div>
  );
}

export default function HdrStats({ stats }) {
  const [showTable, setShowTable] = useState(false);
  const data = useBins(stats?.histogram);
  if (!stats) return null;

  const hasClipped = !!stats.histogram?.clipped;
  const peakStops = Math.log2(Math.max(stats.peak, 1e-6));

  return (
    <div className="hdr-stats">
      <div className="hdr-stats-tiles">
        <Tile label="Peak" value={fmtLin(stats.peak)}
              sub={`${fmtStops(peakStops)} stops over 1.0`} />
        <Tile label="Above 1.0" value={fmtPct(stats.above_white)} sub="of pixels" />
        <Tile label="Source clipped" value={fmtPct(stats.source_clipped)}
              sub={stats.clipped_median != null
                ? `now median ${fmtLin(stats.clipped_median)}` : null} />
        <Tile label="Midtone gain"
              value={stats.midtone_gain != null ? `×${stats.midtone_gain.toFixed(2)}` : '—'}
              sub="model's exposure shift" />
      </div>

      <p className="hdr-stats-note">
        Median {fmtLin(stats.p50)} · 99th {fmtLin(stats.p99)} · 99.9th {fmtLin(stats.p999)}
        {' '}(linear luminance{stats.frames > 1 ? `, ${stats.frames} frames` : ''})
      </p>

      {data && (
        <>
          <div className="hdr-stats-chart-head">
            <span className="hdr-stats-chart-title">Luminance, stops from 1.0</span>
            {hasClipped && (
              <span className="hdr-stats-legend">
                <span className="hdr-stats-swatch hdr-stats-swatch--rest" />Rest
                <span className="hdr-stats-swatch hdr-stats-swatch--clipped" />Clipped in source
              </span>
            )}
          </div>
          <Histogram data={data} hasClipped={hasClipped} />
          <div className="hdr-stats-chart-foot">
            <span>Bar height: square-root scale</span>
            <button type="button" className="hdr-stats-table-toggle"
                    onClick={() => setShowTable((v) => !v)}>
              {showTable ? 'Hide table' : 'Table'}
            </button>
          </div>
          {showTable && (
            <table className="hdr-stats-table">
              <thead>
                <tr>
                  <th>Range</th>
                  <th>Pixels</th>
                  {hasClipped && <th>Clipped in source</th>}
                </tr>
              </thead>
              <tbody>
                {data.bins.filter((b) => b.share > 0).map((b) => (
                  <tr key={b.from}>
                    <td>{binLabel(b)}</td>
                    <td>{fmtPct(b.share)}</td>
                    {hasClipped && <td>{fmtPct(b.clipped)}</td>}
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </>
      )}
    </div>
  );
}
