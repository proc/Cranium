import { useEffect, useRef, useState } from "react";

export type Point = { t: number; v: number; extra?: string };

/**
 * Minimal single-series time chart (line+area or bars) with a hover tooltip
 * and a table view. One series → no legend; the title names it.
 */
export default function TimeChart({
  title,
  points,
  kind,
  format,
  height = 160,
}: {
  title: string;
  points: Point[];
  kind: "line" | "bar";
  format: (v: number) => string;
  height?: number;
}) {
  const box = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(600);
  const [hover, setHover] = useState<number | null>(null);
  const [table, setTable] = useState(false);

  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setWidth(el.clientWidth));
    ro.observe(el);
    setWidth(el.clientWidth);
    return () => ro.disconnect();
  }, []);

  const pad = { l: 44, r: 8, t: 8, b: 20 };
  const w = Math.max(200, width);
  const iw = w - pad.l - pad.r;
  const ih = height - pad.t - pad.b;
  const max = Math.max(...points.map((p) => p.v), 0);
  const niceMax = nice(max || 1);
  const x = (i: number) => pad.l + (points.length <= 1 ? iw / 2 : (i / (points.length - 1)) * iw);
  const y = (v: number) => pad.t + ih - (v / niceMax) * ih;
  const ticks = [0, niceMax / 2, niceMax];
  const fmtTime = (t: number) => new Date(t * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });

  const onMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * w;
    if (px < pad.l - 6 || px > w - pad.r + 6 || points.length === 0) return setHover(null);
    const i = Math.round(((px - pad.l) / iw) * (points.length - 1));
    setHover(Math.max(0, Math.min(points.length - 1, i)));
  };

  const barW = Math.max(2, iw / Math.max(points.length, 1) - 2); // 2px surface gap between bars
  const h = hover !== null ? points[hover] : null;

  return (
    <div className="chart-card">
      <div className="row between">
        <h4 className="chart-title">{title}</h4>
        <button className="link sm" onClick={() => setTable(!table)}>
          {table ? "Chart" : "Table"}
        </button>
      </div>
      {table ? (
        <div className="chart-table">
          <table className="table compact">
            <thead>
              <tr>
                <th>Time</th>
                <th className="right">Value</th>
              </tr>
            </thead>
            <tbody>
              {[...points].reverse().map((p) => (
                <tr key={p.t}>
                  <td>{fmtTime(p.t)}</td>
                  <td className="right num">{format(p.v)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <div ref={box} className="chart-box" style={{ height }}>
          <svg width={w} height={height} viewBox={`0 0 ${w} ${height}`} onMouseMove={onMove} onMouseLeave={() => setHover(null)} role="img" aria-label={title}>
            {ticks.map((t) => (
              <g key={t}>
                <line x1={pad.l} x2={w - pad.r} y1={y(t)} y2={y(t)} className="grid" />
                <text x={pad.l - 6} y={y(t)} className="axis" textAnchor="end" dominantBaseline="middle">
                  {niceMax >= 10 ? Math.round(t).toLocaleString() : format(t)}
                </text>
              </g>
            ))}
            {points.length > 1 &&
              [0, Math.floor((points.length - 1) / 2), points.length - 1].map((i) => (
                <text key={i} x={x(i)} y={height - 4} className="axis" textAnchor={i === 0 ? "start" : i === points.length - 1 ? "end" : "middle"}>
                  {fmtTime(points[i].t)}
                </text>
              ))}
            {kind === "line" ? (
              <>
                <path d={`M${x(0)},${y(0)} ${points.map((p, i) => `L${x(i)},${y(p.v)}`).join(" ")} L${x(points.length - 1)},${y(0)} Z`} className="area" />
                <path d={points.map((p, i) => `${i ? "L" : "M"}${x(i)},${y(p.v)}`).join(" ")} className="line" />
              </>
            ) : (
              points.map((p, i) =>
                p.v > 0 ? (
                  <path key={p.t} d={bar(x(i) - barW / 2, y(p.v), barW, y(0) - y(p.v))} className={`bar ${hover === i ? "on" : ""}`} />
                ) : null,
              )
            )}
            {h && hover !== null && (
              <g pointerEvents="none">
                {kind === "line" && <line x1={x(hover)} x2={x(hover)} y1={pad.t} y2={pad.t + ih} className="crosshair" />}
                {kind === "line" && <circle cx={x(hover)} cy={y(h.v)} r={4} className="dot-mark" />}
              </g>
            )}
          </svg>
          {h && hover !== null && (
            <div className="chart-tip" style={{ left: Math.min(Math.max(x(hover), 70), w - 70), top: 4 }}>
              <div className="muted small">{fmtTime(h.t)}</div>
              <div className="strong num">{format(h.v)}</div>
              {h.extra && <div className="muted small">{h.extra}</div>}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

/** Bar with 4px rounded top, square at the baseline. */
function bar(x: number, y: number, w: number, h: number) {
  const r = Math.min(4, w / 2, h);
  return `M${x},${y + h} V${y + r} Q${x},${y} ${x + r},${y} H${x + w - r} Q${x + w},${y} ${x + w},${y + r} V${y + h} Z`;
}

function nice(v: number) {
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  const n = v / p;
  return (n <= 1 ? 1 : n <= 2 ? 2 : n <= 5 ? 5 : 10) * p;
}
