"""Server-rendered SVG charts for scripts/dashboard.py (no external libraries).

Follows the dataviz method: validated categorical palette (3 slots, light and dark steps,
checked with validate_palette.js), 2px lines, hairline grid, one y-axis per chart, legend for
>= 2 series, crosshair tooltip on line charts, per-mark tooltips on bars and dots, and a table
view under every chart (relief for the sub-3:1 light-mode slots). Text never wears the series
color. Tooltips are filled with textContent only.
"""
import html
import json
import math
import time

CHART_CSS = """
:root{--s1:#257de0;--s2:#f47230;--s3:#00b894;--grid:#e8eaee;--axis:#8a919c}
@media (prefers-color-scheme:dark){:root{--s1:#338ced;--s2:#e76624;--s3:#00a888;--grid:#262c38;--axis:#7d8696}}
.viz{position:relative;margin-top:6px}
.viz svg{width:100%;height:auto;display:block;overflow:visible}
.viz.bars svg{max-width:760px}
.viz text{fill:var(--muted);font-size:11px;font-variant-numeric:tabular-nums}
.viz .grid{stroke:var(--grid);stroke-width:1}
.viz .ln{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.viz .cross{stroke:var(--axis);stroke-width:1;visibility:hidden}
.viz .tip{position:absolute;pointer-events:none;background:var(--card);border:1px solid var(--line);
 border-radius:8px;padding:6px 8px;font-size:12px;box-shadow:0 2px 8px #0002;visibility:hidden;z-index:5;white-space:nowrap}
.viz .tip b{font-weight:600}.viz .tip .k{display:inline-block;width:10px;height:2px;vertical-align:middle;margin-right:6px}
.legend{display:flex;flex-wrap:wrap;gap:4px 14px;margin:4px 0 0;font-size:12px;color:var(--fg)}
.legend i{display:inline-block;width:14px;height:2px;vertical-align:middle;margin-right:6px}
.legend i.dot{width:8px;height:8px;border-radius:50%}
.legend i.sq{width:10px;height:10px;border-radius:2px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,130px),1fr));gap:10px;margin-bottom:8px}
.tile{border:1px solid var(--line);border-radius:8px;padding:8px 10px}
.tile .v{font-size:clamp(18px,1.2vw + 10px,24px);font-weight:600}.tile .l{color:var(--muted);font-size:12px}
.tile .s{color:var(--muted);font-size:11px}
details.tv{margin-top:4px}details.tv summary{cursor:pointer;color:var(--muted);font-size:12px}
.chart-title{font-size:13px;font-weight:600;margin:10px 0 0}
"""

CHART_JS = """
<script>
// charts bind to the elements they draw on; initCharts runs again after a live refresh
window.initCharts=function(root){root=root||document;
root.querySelectorAll('.viz[data-kind=line]').forEach(function(box){
  var d=JSON.parse(box.querySelector('script').textContent), svg=box.querySelector('svg'),
      cross=box.querySelector('.cross'), tip=box.querySelector('.tip');
  function show(ev){
    var r=svg.getBoundingClientRect(), vb=svg.viewBox.baseVal, x=(ev.clientX-r.left)*vb.width/r.width;
    var best=0,bd=1e18; d.px.forEach(function(p,i){var dd=Math.abs(p-x); if(dd<bd){bd=dd;best=i;}});
    cross.setAttribute('x1',d.px[best]); cross.setAttribute('x2',d.px[best]); cross.style.visibility='visible';
    tip.replaceChildren(); var h=document.createElement('div'); h.textContent=d.xl[best]; tip.appendChild(h);
    d.series.forEach(function(s){var v=s.v[best]; if(v===null) return; var row=document.createElement('div');
      var k=document.createElement('span'); k.className='k'; k.style.background='var(--'+s.c+')'; row.appendChild(k);
      var b=document.createElement('b'); b.textContent=s.f[best]; row.appendChild(b);
      row.appendChild(document.createTextNode(' '+s.n)); tip.appendChild(row);});
    tip.style.visibility='visible'; var left=(d.px[best]/vb.width)*r.width;
    tip.style.left=Math.min(Math.max(0,left+12), r.width-tip.offsetWidth)+'px'; tip.style.top='4px';
  }
  function hide(){cross.style.visibility='hidden'; tip.style.visibility='hidden';}
  svg.addEventListener('pointermove',show); svg.addEventListener('pointerleave',hide);
});
root.querySelectorAll('.viz [data-tip]').forEach(function(el){
  var box=el.closest('.viz'), tip=box.querySelector('.tip');
  function show(ev){var r=box.getBoundingClientRect(); tip.replaceChildren();
    el.getAttribute('data-tip').split('|').forEach(function(t,i){var dv=document.createElement('div');
      if(i===0){var b=document.createElement('b'); b.textContent=t; dv.appendChild(b);} else dv.textContent=t; tip.appendChild(dv);});
    tip.style.visibility='visible'; tip.style.left=Math.min(ev.clientX-r.left+12, r.width-tip.offsetWidth)+'px';
    tip.style.top=Math.max(0, ev.clientY-r.top-10)+'px';}
  el.addEventListener('pointermove',show); el.addEventListener('focus',function(){show({clientX:box.getBoundingClientRect().left+20,clientY:box.getBoundingClientRect().top+20});});
  el.addEventListener('pointerleave',function(){tip.style.visibility='hidden';});
  el.addEventListener('blur',function(){tip.style.visibility='hidden';});
});
};
initCharts(document);
</script>
"""

SLOTS = ["s1", "s2", "s3"]
_uid = [0]


def e(x):
    return html.escape(str(x))


def nice_ticks(lo, hi, n=4):
    if hi <= lo:
        hi = lo + (abs(lo) or 1)
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw), default=10 * mag)
    start = math.floor(lo / step + 1e-9) * step
    ticks, v = [], start
    while len(ticks) < 12:
        ticks.append(round(v, 10))
        if v >= hi - 1e-9 and len(ticks) >= 2:  # the axis must cover the highest value
            break
        v += step
    return ticks


def fmt_num(v, digits=None):
    if v is None:
        return "—"
    if digits is not None:
        return f"{v:,.{digits}f}"
    a = abs(v)
    if a >= 10000:
        return f"{v / 1000:,.0f}K"
    if a >= 100:
        return f"{v:,.0f}"
    if a >= 1:
        return f"{v:,.2f}".rstrip("0").rstrip(".")
    if a == 0:
        return "0"
    return f"{v:.3g}"


def table_view(headers, rows):
    head = "".join(f"<th>{e(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{e(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f'<details class="tv"><summary>table view</summary><table><tr>{head}</tr>{body}</table></details>'


def legend(names, dots=False, squares=False):
    if len(names) < 2:
        return ""
    cls = "dot" if dots else "sq" if squares else ""
    return '<div class="legend">' + "".join(
        f'<span><i class="{cls}" style="background:var(--{SLOTS[i]})"></i>{e(n)}</span>'
        for i, n in enumerate(names)) + "</div>"


def _line_chart(title, xs, series, x_kind="time", y_fmt=None, y_min=None, y_max=None, height=170):
    """xs: list of x values (epoch seconds or steps); series: [(name, [y or None, ...]), ...] (<=3)."""
    series = [(n, ys) for n, ys in series if any(v is not None for v in ys)][:3]
    if not xs or not series:
        return f'<div class="chart-title">{e(title)}</div><p class="muted">no data yet</p>'
    W, H, L, R, T, B = 440, height, 44, 10, 10, 24
    vals = [v for _, ys in series for v in ys if v is not None]
    lo = y_min if y_min is not None else min(vals)
    hi = y_max if y_max is not None else max(vals)
    if y_min is None and lo > 0 and (hi - lo) / max(hi, 1e-9) > 0.5:
        lo = 0.0
    ticks = nice_ticks(lo, hi)
    lo, hi = ticks[0], ticks[-1]
    x0, x1 = min(xs), max(xs)
    sx = lambda x: L + (x - x0) / ((x1 - x0) or 1) * (W - L - R)
    sy = lambda y: T + (1 - (y - lo) / ((hi - lo) or 1)) * (H - T - B)
    yf = y_fmt or fmt_num
    grid = "".join(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{sy(t):.1f}" y2="{sy(t):.1f}"/>'
                   f'<text x="{L - 6}" y="{sy(t) + 4:.1f}" text-anchor="end">{e(yf(t))}</text>' for t in ticks)
    if x_kind == "time":
        xlab = lambda x: time.strftime("%H:%M", time.localtime(x))
        xfull = lambda x: time.strftime("%m-%d %H:%M", time.localtime(x))
    elif x_kind == "seconds":  # elapsed time since a start, e.g. a server's uptime
        xlab = lambda x: f"{x / 60:.0f}m" if x >= 120 else f"{x:.0f}s"
        xfull = lambda x: f"t+{int(x // 60)}m{int(x % 60):02d}s"
    else:
        xlab = lambda x: fmt_num(x, 0)
        xfull = lambda x: f"step {x:,.0f}"
    xt = [x0 + (x1 - x0) * k / 4 for k in range(5)] if x1 > x0 else [x0]
    xaxis = "".join(f'<text x="{sx(x):.1f}" y="{H - 6}" text-anchor="{"start" if i == 0 else "end" if i == len(xt) - 1 else "middle"}">'
                    f'{e(xlab(x))}</text>' for i, x in enumerate(xt))
    paths = []
    for i, (name, ys) in enumerate(series):
        d, pen = [], "M"
        for x, y in zip(xs, ys):
            if y is None:  # sparse series (e.g. eval every N steps): connect the known points
                continue
            d.append(f"{pen}{sx(x):.1f},{sy(y):.1f}")
            pen = "L"
        paths.append(f'<path class="ln" style="stroke:var(--{SLOTS[i]})" d="{" ".join(d)}"/>')
        known = [(x, y) for x, y in zip(xs, ys) if y is not None]
        if len(known) <= 40 and len(known) < len(xs) / 2:
            paths.append("".join(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3.5" style="fill:var(--{SLOTS[i]});'
                                 f'stroke:var(--card);stroke-width:2"/>' for x, y in known))
        last = next(((x, y) for x, y in zip(reversed(xs), reversed(ys)) if y is not None), None)
        if last:
            paths.append(f'<circle cx="{sx(last[0]):.1f}" cy="{sy(last[1]):.1f}" r="4" style="fill:var(--{SLOTS[i]});'
                         f'stroke:var(--card);stroke-width:2"/>')
    data = {"px": [round(sx(x), 1) for x in xs], "xl": [xfull(x) for x in xs],
            "series": [{"n": n, "c": SLOTS[i], "v": ys, "f": [yf(v) if v is not None else None for v in ys]}
                       for i, (n, ys) in enumerate(series)]}
    _uid[0] += 1
    svg = (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{e(title)}">{grid}'
           f'<line class="grid" x1="{L}" x2="{L}" y1="{T}" y2="{H - B}"/>{xaxis}{"".join(paths)}'
           f'<line class="cross" x1="0" x2="0" y1="{T}" y2="{H - B}"/></svg>')
    rows = [[xfull(x)] + [yf(ys[k]) if ys[k] is not None else "" for _, ys in series] for k, x in enumerate(xs)][-60:]
    return (f'<div class="chart-title">{e(title)}</div>'
            f'<div class="viz" data-kind="line"><script type="application/json">{json.dumps(data)}</script>'
            f'{svg}<div class="tip"></div></div>{legend([n for n, _ in series])}'
            + table_view(["x"] + [n for n, _ in series], rows))


def _bar_compare(title, categories, series, fmt=None, x_max=None):
    """Grouped horizontal bars: categories (metrics) x series (<=3 models)."""
    series = series[:3]
    if not categories or not series:
        return f'<div class="chart-title">{e(title)}</div><p class="muted">no data yet</p>'
    f = fmt or fmt_num
    vmax = x_max or max([v for _, vs in series for v in vs if v is not None] + [1e-9])
    bar_h, gap, group_gap, L, R = 14, 2, 14, 150, 60
    W = 640
    H = len(categories) * (len(series) * (bar_h + gap) + group_gap) + 6
    out, y = [], 4
    for ci, cat in enumerate(categories):
        out.append(f'<text x="{L - 8}" y="{y + (len(series) * (bar_h + gap)) / 2 + 4:.1f}" text-anchor="end">{e(cat)}</text>')
        for si, (name, vs) in enumerate(series):
            v = vs[ci]
            if v is None:
                y += bar_h + gap
                continue
            w = max(2.0, (v / vmax) * (W - L - R))
            r = min(4, w / 2)
            path = (f"M{L},{y} h{w - r:.1f} a{r},{r} 0 0 1 {r},{r} v{bar_h - 2 * r} a{r},{r} 0 0 1 -{r},{r} h-{w - r:.1f} z")
            out.append(f'<path d="{path}" style="fill:var(--{SLOTS[si]})" tabindex="0" '
                       f'data-tip="{e(f(v))}|{e(name)}|{e(cat)}"/>'
                       f'<text x="{L + w + 6:.1f}" y="{y + bar_h - 3}">{e(f(v))}</text>')
            y += bar_h + gap
        y += group_gap
    rows = [[cat] + [f(vs[ci]) if vs[ci] is not None else "" for _, vs in series] for ci, cat in enumerate(categories)]
    return (f'<div class="chart-title">{e(title)}</div><div class="viz bars"><svg viewBox="0 0 {W} {H}" role="img" '
            f'aria-label="{e(title)}">{"".join(out)}</svg><div class="tip"></div></div>'
            f'{legend([n for n, _ in series], squares=True)}' + table_view(["metric"] + [n for n, _ in series], rows))


def _dot_chart(title, points, x_label, y_label, x_fmt=None, y_fmt=None, budget_x=None):
    """points: [(label, x, y)], one series, direct-labeled; optional vertical budget line."""
    pts = [(lab, x, y) for lab, x, y in points if x is not None and y is not None]
    if not pts:
        return f'<div class="chart-title">{e(title)}</div><p class="muted">no data yet</p>'
    xf, yf = x_fmt or fmt_num, y_fmt or fmt_num
    W, H, L, R, T, B = 640, 220, 50, 20, 12, 34
    xs = [x for _, x, _ in pts] + ([budget_x] if budget_x else [])
    ys = [y for _, _, y in pts]
    xt, yt = nice_ticks(min(xs) * 0.98, max(xs) * 1.02), nice_ticks(0, max(ys) * 1.1)
    sx = lambda x: L + (x - xt[0]) / ((xt[-1] - xt[0]) or 1) * (W - L - R)
    sy = lambda y: T + (1 - (y - yt[0]) / ((yt[-1] - yt[0]) or 1)) * (H - T - B)
    g = "".join(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{sy(t):.1f}" y2="{sy(t):.1f}"/>'
                f'<text x="{L - 6}" y="{sy(t) + 4:.1f}" text-anchor="end">{e(yf(t))}</text>' for t in yt)
    g += "".join(f'<text x="{sx(t):.1f}" y="{H - 18}" text-anchor="middle">{e(xf(t))}</text>' for t in xt)
    g += f'<text x="{(L + W - R) / 2}" y="{H - 2}" text-anchor="middle">{e(x_label)}</text>'
    g += f'<text x="4" y="{T + 2}">{e(y_label)}</text>'
    if budget_x:
        g += (f'<line x1="{sx(budget_x):.1f}" x2="{sx(budget_x):.1f}" y1="{T}" y2="{H - B}" '
              f'style="stroke:var(--axis);stroke-width:1"/><text x="{sx(budget_x) + 4:.1f}" y="{T + 10}">budget</text>')
    dots = "".join(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="5" style="fill:var(--s1);stroke:var(--card);'
                   f'stroke-width:2" tabindex="0" data-tip="{e(yf(y))}|{e(lab)}|{e(xf(x))} {e(x_label)}"/>'
                   f'<text x="{sx(x) + 8:.1f}" y="{sy(y) - 6:.1f}">{e(lab)}</text>' for lab, x, y in pts)
    rows = [[lab, xf(x), yf(y)] for lab, x, y in pts]
    return (f'<div class="chart-title">{e(title)}</div><div class="viz bars"><svg viewBox="0 0 {W} {H}" role="img" '
            f'aria-label="{e(title)}">{g}{dots}</svg><div class="tip"></div></div>'
            + table_view(["label", x_label, y_label], rows))


def tiles(items):
    """items: [(label, value, sub)]: stat tiles for headline numbers."""
    return '<div class="tiles">' + "".join(
        f'<div class="tile"><div class="l">{e(l)}</div><div class="v">{e(v)}</div>'
        f'{f"<div class=s>{e(s)}</div>" if s else ""}</div>' for l, v, s in items) + "</div>"


def _wrap(fn):
    def inner(*a, **k):
        return f'<div class="chart" style="min-width:0">{fn(*a, **k)}</div>'
    inner.__name__ = fn.__name__.lstrip("_")
    return inner


line_chart = _wrap(_line_chart)
bar_compare = _wrap(_bar_compare)
dot_chart = _wrap(_dot_chart)
