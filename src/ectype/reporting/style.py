"""Stylesheet and the small optional script of the profile report page (ADR-0016).

Standard library only (nothing to import). The page is complete without the script: it only
un-hides the column filter and opens every ``<details>`` before printing. Neither string makes
any external request: no ``url(``, no ``@import``, no web font, no network call.

Colours are tokens on ``:root``, redefined for ``prefers-color-scheme: dark``. Body text and
secondary text (``--ink``, ``--ink-2``, ``--ink-3``) meet WCAG AA (4.5:1) on ``--ground`` and
``--surface`` in both schemes; ``tests/report/test_report_render.py`` computes the ratios from
this string.
"""

from __future__ import annotations

_TOKENS_LIGHT = (
    "--ground:#f4f3f8;--surface:#ffffff;--ink:#1d1530;--ink-2:#4f4768;--ink-3:#686080;"
    "--line:#dcd8e8;--track:#e9e6f1;"
    "--purple:#4a1d7a;--purple-ink:#4a1d7a;--purple-wash:#efe9f7;"
    "--teal:#0a6b70;--teal-ink:#0a6b70;--teal-wash:#e2f0f0;"
    "--rose:#b4235a;--rose-ink:#a31d50;--rose-wash:#fbe9f0;"
)
_TOKENS_DARK = (
    "--ground:#120e1c;--surface:#1b1629;--ink:#ece9f5;--ink-2:#bdb6d1;--ink-3:#9b93b3;"
    "--line:#342c4a;--track:#2a2340;"
    "--purple:#a18ae0;--purple-ink:#c5b5f2;--purple-wash:#272040;"
    "--teal:#35a6aa;--teal-ink:#63c7cb;--teal-wash:#15302f;"
    "--rose:#e2638f;--rose-ink:#f291b4;--rose-wash:#3a1826;"
)

CSS: str = (
    ":root{" + _TOKENS_LIGHT
    + '--sans:system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;'
    '--mono:ui-monospace,"Cascadia Mono","SF Mono",Menlo,Consolas,monospace;'
    "color-scheme:light dark}\n"
    "@media (prefers-color-scheme:dark){:root{" + _TOKENS_DARK + "}}\n"
    """*{box-sizing:border-box}
[hidden]{display:none!important}
html{-webkit-text-size-adjust:100%;scroll-padding-top:16px}
body{margin:0;background:var(--ground);color:var(--ink);font:16px/1.55 var(--sans);overflow-wrap:anywhere}
a{color:var(--purple-ink);text-underline-offset:2px}
a:focus-visible,summary:focus-visible,input:focus-visible,.scroll:focus-visible{outline:2px solid var(--teal-ink);outline-offset:2px;border-radius:2px}
code{font:0.88em/1.4 var(--mono);background:var(--purple-wash);padding:1px 5px;border-radius:4px;overflow-wrap:anywhere}
b{font-weight:650}
p{margin:0 0 10px}
ul,ol{margin:0 0 14px}
.vh{position:absolute!important;width:1px;height:1px;margin:-1px;padding:0;overflow:hidden;clip:rect(0 0 0 0);clip-path:inset(50%);white-space:nowrap;border:0}
.skip{position:absolute;left:-999px;top:0;background:var(--surface);padding:8px 12px;z-index:5}
.skip:focus{left:8px;top:8px}
.shell{display:grid;grid-template-columns:200px minmax(0,1fr);gap:40px;max-width:1240px;margin:0 auto;padding:32px 28px 80px}
.rail{position:sticky;top:24px;align-self:start;font-size:.92rem}
.brand{margin:0 0 20px;font-weight:700;color:var(--purple-ink);letter-spacing:-.01em}
.brand span{display:block;font-weight:400;color:var(--ink-3)}
.rail ol{list-style:none;margin:0;padding:0;border-left:1px solid var(--line)}
.rail li a{display:flex;justify-content:space-between;gap:8px;padding:5px 0 5px 14px;margin-left:-1px;border-left:2px solid transparent;color:var(--ink-2);text-decoration:none}
.rail li a:hover{color:var(--ink);border-left-color:var(--purple)}
.rail li a span{color:var(--ink-3);font-variant-numeric:tabular-nums}
main{min-width:0}
section{margin:0 0 56px}
h1{font-size:2.25rem;line-height:1.12;letter-spacing:-.02em;margin:0 0 14px;font-weight:700}
h2{font-size:1.45rem;line-height:1.2;letter-spacing:-.012em;margin:0 0 6px;font-weight:700}
h2.minor{font-size:1.05rem;margin:30px 0 8px}
h3{font-size:1rem;line-height:1.3;margin:0;font-weight:650}
section>h3{margin:28px 0 8px}
.lede{font-size:1.12rem;line-height:1.55;max-width:68ch;margin:0 0 18px;color:var(--ink)}
.desc,.intro{max-width:70ch;margin:0 0 14px;color:var(--ink-2)}
.notice{max-width:76ch;margin:0 0 14px;padding:8px 12px;border-left:3px solid var(--teal);background:var(--teal-wash);border-radius:0 6px 6px 0}
.notice.serious{border-left-color:var(--rose);background:var(--rose-wash)}
.facts{display:flex;flex-wrap:wrap;gap:10px 34px;margin:8px 0 26px;padding:14px 0;border-top:1px solid var(--line);border-bottom:1px solid var(--line)}
.facts div{min-width:0}
.facts dt{font-size:.8rem;color:var(--ink-3)}
.facts dd{margin:0;font-weight:650;font-variant-numeric:tabular-nums}
.facts dd.mono{font:500 .9rem/1.6 var(--mono)}
figure{margin:0 0 18px}
figcaption{font-size:.85rem;color:var(--ink-3);max-width:78ch;margin-bottom:8px}
.act{list-style:none;margin:0 0 10px;padding:0;max-width:76ch}
.act li{position:relative;padding:7px 0 7px 22px;border-bottom:1px solid var(--line)}
.act li::before{content:"";position:absolute;left:3px;top:.95em;width:8px;height:8px;border-radius:50%;border:2px solid var(--ink-3)}
.act li.serious::before{background:var(--rose);border-color:var(--rose)}
.act .advice,table.alerts .advice{display:block;color:var(--ink-2);font-size:.92rem}
.lvl{font-weight:650;white-space:nowrap;margin-right:4px}
.serious .lvl,.lvl.serious{color:var(--rose-ink)}
td .lvl::before{content:"";display:inline-block;width:8px;height:8px;border-radius:50%;border:2px solid var(--ink-3);margin-right:7px;vertical-align:0}
td .lvl.serious::before{background:var(--rose);border-color:var(--rose)}
.filter{display:flex;flex-wrap:wrap;gap:8px 20px;align-items:center;margin:0 0 16px;font-size:.92rem}
.filter input[type=search]{font:inherit;padding:5px 9px;border:1px solid var(--ink-3);border-radius:6px;background:var(--surface);color:var(--ink);width:16rem;max-width:100%;margin-left:6px}
.filter input[type=checkbox]{accent-color:var(--purple);margin-right:6px}
.filter .count{margin:0;color:var(--ink-3)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(290px,100%),1fr));gap:14px}
.col{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:14px 14px 12px;min-width:0;break-inside:avoid}
.col:target,tr:target{outline:2px solid var(--purple);outline-offset:-1px}
.col header{display:block;margin-bottom:8px}
.kind{margin:2px 0 0;font-size:.84rem;color:var(--ink-2);display:flex;justify-content:space-between;gap:10px}
.kind span:first-child{flex:none;max-width:60%;color:var(--ink-2);text-align:left}
.kind span{color:var(--ink-3);text-align:right;min-width:0}
.missline{margin:0 0 10px;font-size:.8rem;color:var(--ink-3);display:flex;align-items:center;gap:8px}
.missline.has{color:var(--ink-2)}
.miss{display:block;flex:none;width:64px;height:6px;border-radius:3px;background:var(--track);overflow:hidden}
.miss span{display:block;height:100%;background:var(--rose);border-radius:3px}
.stats{display:flex;flex-wrap:wrap;gap:4px 18px;margin:8px 0 0;font-size:.84rem}
.stats dt{color:var(--ink-3);font-size:.76rem}
.stats dd{margin:0;font-variant-numeric:tabular-nums}
.stats1{margin:6px 0 0;font-size:.82rem;color:var(--ink-2);font-variant-numeric:tabular-nums}
.nochart{margin:6px 0 0;font-size:.9rem;color:var(--ink-2)}
.small{margin:6px 0 0;font-size:.82rem;color:var(--ink-2)}
.small.intro{margin:-6px 0 14px;max-width:68ch}
.flagline{margin:6px 0 0;font-size:.82rem;color:var(--ink-2)}
.notes{margin:10px 0 0;padding:8px 0 0;border-top:1px solid var(--line);font-size:.82rem;color:var(--ink-2)}
.notes summary{cursor:pointer;color:var(--ink-3)}
.notes ul{margin:6px 0 0;padding-left:16px}
.notes li{margin:3px 0}
.col.compact{padding:10px 12px 9px}
.col.compact .missline{margin-bottom:6px}
details.more{margin:6px 0 14px}
details.more>summary{cursor:pointer;color:var(--ink-2);padding:6px 0}
.chart{display:block;width:100%;height:auto;overflow:visible}
.col .chart{max-width:460px}
.chart .axis{stroke:var(--line);stroke-width:1}
.chart .bar{fill:var(--purple)}
.chart .bar.rest{fill:var(--ink-3);opacity:.6}
.chart .bar.pooled{fill:var(--rose)}
.chart .atom line{stroke:var(--rose);stroke-width:2}
.chart .atom circle{fill:var(--rose);stroke:var(--surface);stroke-width:2}
.chart .median{fill:var(--ink)}
.chart text{font:12px var(--sans);fill:var(--ink-2)}
.chart text.tick{fill:var(--ink-3);font-variant-numeric:tabular-nums}
.chart text.val{font-variant-numeric:tabular-nums}
.chart text.rest,.chart text.pooled{font-style:italic}
.chart text.atom-lab{fill:var(--rose-ink)}
.chart text.lab{fill:var(--ink-2)}
.chart .second{fill:none;stroke:var(--teal);stroke-width:1.5;stroke-linejoin:round}
.chart .atom.second line{stroke:var(--teal)}
.chart .atom.second circle{fill:var(--surface);stroke:var(--teal);stroke-width:1.5}
.chart .median.second{fill:none;stroke:var(--teal);stroke-width:1.2}
.chart .cell{fill:var(--teal)}
.chart .cell.none{fill:none;stroke:var(--line)}
.chart a text{fill:var(--purple-ink);text-decoration:underline}
.chart.parts{max-width:420px;margin:6px 0}
.chart.parts .track{fill:var(--track)}
.chart .seg.a{fill:var(--teal)}
.chart .seg.b{fill:var(--teal);opacity:.55}
.chart.strip{height:58px}
.strip .track{fill:var(--track)}
.strip .on{fill:var(--purple)}
.strip .off{fill:var(--ink-3);opacity:.55}
.strip .flag{fill:var(--rose)}
.strip a:hover .track,.strip a:focus .track{fill:var(--purple-wash);stroke:var(--purple);stroke-width:1;vector-effect:non-scaling-stroke}
.mini{max-width:330px;margin:8px 0 4px}
.chart.weekdays{max-width:360px}
.chart.hours{max-width:420px}
.pairs{list-style:none;margin:0;padding:0;max-width:86ch}
.pairs li{display:grid;grid-template-columns:72px 38px minmax(0,1fr);gap:10px;align-items:center;padding:7px 0;border-bottom:1px solid var(--line)}
.meter{display:block;height:6px;border-radius:3px;background:var(--track);overflow:hidden}
.meter span{display:block;height:100%;background:var(--teal);border-radius:3px}
.num{font-variant-numeric:tabular-nums;color:var(--ink-2)}
.pairs .num{font-size:.9rem}
.tag{display:inline-block;margin-left:8px;padding:0 7px;border-radius:9px;font-size:.76rem;line-height:1.6;background:var(--teal-wash);color:var(--teal-ink);max-width:100%}
.tag.plain{background:var(--track);color:var(--ink-2)}
.with{color:var(--ink-2)}
.rules{padding-left:18px;max-width:86ch}
.eq{font-weight:600}.eq a{font-weight:600}
section>p,section>ul:not([class]),section>ol:not([class]){max-width:80ch}
.rules>li{margin:8px 0}
.rules .how{display:block;color:var(--ink-2);font-size:.92rem}
.plain{list-style:none;padding:0}
.scroll{overflow-x:auto;max-width:100%;margin:0 0 18px}
.scroll table.wide{min-width:640px}
table{border-collapse:collapse;width:auto;min-width:min(100%,30rem);font-size:.9rem;background:var(--surface);border:1px solid var(--line)}
th,td{text-align:left;vertical-align:top;padding:6px 10px;border-bottom:1px solid var(--line);overflow-wrap:break-word}
thead th{overflow-wrap:normal}
table.alerts tbody th,tbody th:first-child{overflow-wrap:anywhere}
table.cols,table.alerts{width:100%}
td.why{width:45%}
table.alerts tbody th{font-weight:400}
thead th{font-size:.8rem;font-weight:600;color:var(--ink-3)}
tbody th{font-weight:600}
table:not(.kf):not(.two) tbody th:first-child{min-width:10em}
td.num,th.num{text-align:right}td.num{white-space:nowrap}
table.cols td:last-child{color:var(--ink-2);min-width:16rem}
.matrixfig .scroll{max-width:600px}
.box{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:14px;margin:0 0 14px}
.defs{display:grid;grid-template-columns:13rem minmax(0,1fr);gap:8px 20px;max-width:64rem}
.defs dt{font-weight:650}
.defs dd{margin:0;color:var(--ink-2);max-width:72ch}
.explain{max-width:78ch;margin:14px 0 22px;font-size:.88rem;color:var(--ink-2)}
.about{display:grid;grid-template-columns:max-content minmax(0,1fr);gap:4px 18px;margin:0 0 14px}
.about dt{color:var(--ink-3)}
.about dd{margin:0}
footer{margin-top:40px;padding-top:14px;border-top:1px solid var(--line);font-size:.86rem;color:var(--ink-3)}
@media (max-width:860px){
.shell{grid-template-columns:minmax(0,1fr);gap:18px;padding:18px 16px 60px}
.rail{position:static}
.brand{margin-bottom:10px}.brand span{display:inline}
.rail ol{display:flex;flex-wrap:wrap;gap:2px 16px;border-left:0}
.rail li a{padding:3px 0;border-left:0;margin:0;text-decoration:underline}
h1{font-size:1.7rem}.lede{font-size:1.02rem}
.pairs li{grid-template-columns:48px 34px minmax(0,1fr)}
.about,.defs{grid-template-columns:minmax(0,1fr);gap:0}
.defs dd{margin-bottom:8px}
.about dd{margin-bottom:6px}
table.special:not(.kf):not(.two) tbody th:first-child{min-width:7.5em}
table.special td.why{width:52%}
}
@media print{
:root{""" + _TOKENS_LIGHT + """}
body{background:#fff}.shell{display:block;padding:0}
.rail,.skip,.filter{display:none!important}
.col,.box,figure,tr,.pairs li,.rules>li{break-inside:avoid}
section{break-inside:auto}h2,h3{break-after:avoid}
.col{border-color:#bbb}
.scroll{overflow:visible}
details::details-content{content-visibility:visible;display:contents}
}
"""
)

# -- comparison page (ectype.reporting.drift) ----------------------------------------------------
# The first fingerprint is purple and filled, the second teal and outlined: the two never
# differ by colour alone. Appended to CSS; nothing above is changed.
CSS += """
.verdict{display:flex;gap:12px;align-items:flex-start;max-width:76ch;margin:0 0 16px;padding:12px 14px;border:1px solid var(--line);border-radius:8px;background:var(--surface);font-size:1.08rem}
.verdict .mark{flex:none;width:14px;height:14px;margin-top:.3em;border-radius:50%}
.verdict.v-drift{border-left:4px solid var(--rose)}
.verdict.v-drift .mark{background:var(--rose);border-radius:2px;transform:rotate(45deg)}
.verdict.v-none{border-left:4px solid var(--teal)}
.verdict.v-none .mark{border:3px solid var(--teal)}
.verdict.v-inconclusive{border-left:4px dashed var(--ink-3)}
.verdict.v-inconclusive .mark{border:3px dashed var(--ink-3)}
.legend{display:flex;flex-wrap:wrap;gap:2px 16px;margin:4px 0 0;font-size:.8rem;color:var(--ink-2)}
.legend span{display:inline-flex;align-items:center;gap:6px;min-width:0}
.sw{flex:none;display:inline-block;width:14px;height:9px;border-radius:2px}
.sw1{background:var(--purple)}
.sw2{background:var(--teal-wash);border:1.5px solid var(--teal)}
.chart .bar.second{fill:var(--teal-wash);stroke:var(--teal);stroke-width:1.25}
.chart .bar.second.rest,.chart .bar.second.pooled{opacity:1}
.chart text.v2{fill:var(--teal-ink)}
.dcol .chart .second{stroke-width:2}
.dcol .chart.hist rect.bar:not(.second){fill-opacity:.78}
.side{margin:8px 0 2px;font-size:.8rem;color:var(--ink-3)}
.howfar{margin:0 0 8px;font-size:.88rem;color:var(--ink-2)}
.changes{margin:8px 0 0;padding-left:18px;font-size:.84rem;color:var(--ink-2)}
.changes li{margin:2px 0}
.kfw{margin:10px 0 0}
table.kf{width:100%;min-width:0;font-size:.82rem;border:0;background:transparent}
table.kf th,table.kf td{padding:3px 6px 3px 0;border-bottom:1px solid var(--line)}
table.kf td{font-variant-numeric:tabular-nums}
table.kf thead th:nth-child(2){color:var(--purple-ink)}
table.kf thead th:nth-child(3){color:var(--teal-ink)}
table.kf tbody th{font-weight:400;color:var(--ink-3)}
table.two thead th:nth-child(2){color:var(--purple-ink)}
table.two thead th:nth-child(3){color:var(--teal-ink)}
table.two tbody th{font-weight:500;color:var(--ink-2)}
.decision{max-width:76ch;font-size:.92rem;color:var(--ink-2)}
.pairs .say b{font-weight:600}
"""


# -- data quality (ADR-0027) ----------------------------------------------------------------------
# The scorecard: six tiles, the number in ink and a thin purple bar on the track. No colour
# carries a verdict (no red, amber, green): the bar is the score, nothing else; a pillar that
# does not apply has an empty, dashed track and says why in words.
CSS += """
.qcard{list-style:none;margin:6px 0 14px;padding:0;display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;max-width:920px}
.qp{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:12px 14px 10px;min-width:0}
.qhead{display:flex;justify-content:space-between;align-items:baseline;gap:10px;margin:0 0 6px}
.qt{font-weight:650;color:var(--ink);text-decoration:none}
.qt:hover{text-decoration:underline}
.qs{font-size:1.9rem;line-height:1;font-weight:700;letter-spacing:-.02em;font-variant-numeric:tabular-nums;color:var(--ink)}
.qp.na .qs{font-size:1.05rem;font-weight:600;color:var(--ink-3)}
.qbar{display:block;height:6px;border-radius:3px;background:var(--track);overflow:hidden;margin:0 0 8px}
.qbar span{display:block;height:100%;background:var(--purple);border-radius:3px}
.qp.na .qbar{background:transparent;border:1px dashed var(--ink-3);height:6px}
.qq{margin:0;font-size:.84rem;color:var(--ink-2)}
.qn{margin:4px 0 0;font-size:.8rem;color:var(--ink-3)}
.qmade{margin:8px 0 0;font-size:.8rem;color:var(--ink-2);border-top:1px solid var(--line);padding-top:6px}
.qmade summary{cursor:pointer;color:var(--ink-3)}
.qmade p{margin:6px 0}.qmade ul{margin:4px 0;padding-left:16px}
.qmade code{font-size:.78rem}
h3.qh{margin:26px 0 8px;display:flex;gap:10px;align-items:baseline}
h3.qh .num{font-weight:600}
.qf{list-style:none;margin:0 0 8px;padding:0;max-width:86ch}
.qf li{display:grid;grid-template-columns:64px minmax(0,1fr);gap:12px;align-items:start;padding:7px 0;border-bottom:1px solid var(--line)}
.qf .meter{margin-top:.6em}
.qf .meter span{background:var(--purple)}
.qf .meter.few{background:repeating-linear-gradient(90deg,var(--track) 0 3px,transparent 3px 6px)}
.qtext{display:block}
.qmeta{display:block;font-size:.8rem;color:var(--ink-3)}
.qline .lvl{text-decoration:none}
p.qlink{margin:0 0 14px}
@media (max-width:860px){.qcard{grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}.qs{font-size:1.5rem}.qp{padding:10px 10px 8px}.qf li{grid-template-columns:40px minmax(0,1fr);gap:8px}}
@media (max-width:340px){.qcard{grid-template-columns:minmax(0,1fr)}}
@media print{.qp{break-inside:avoid}}
"""


#: progressive enhancement only: the column filter and opening ``<details>`` for printing
SCRIPT: str = (
    "(function(){var d=document,f=d.querySelector('form.filter');"
    "if(f){var q=f.querySelector('input[type=search]'),c=f.querySelector('input[type=checkbox]'),"
    "o=f.querySelector('.count'),it=d.querySelectorAll('#columns [data-name]'),n=it.length;"
    "var u=function(){var t=q.value.trim().toLowerCase(),k=c.checked,s=0;"
    "for(var i=0;i<n;i++){var e=it[i],v=(!t||e.getAttribute('data-name').indexOf(t)>=0)"
    "&&(!k||e.getAttribute('data-flag')==='1');e.hidden=!v;if(v)s++}"
    "o.textContent='Showing '+s+' of '+n+(n===1?' column':' columns')};"
    "f.addEventListener('input',u);f.addEventListener('change',u);"
    "f.addEventListener('submit',function(e){e.preventDefault()});f.hidden=false;u()}"
    "var p=[];addEventListener('beforeprint',function(){"
    "d.querySelectorAll('details:not([open])').forEach(function(x){x.open=true;p.push(x)})});"
    "addEventListener('afterprint',function(){p.forEach(function(x){x.open=false});p=[]})})();"
)

__all__ = ["CSS", "SCRIPT"]
