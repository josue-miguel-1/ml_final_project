"""Visual components for the app: CSS and small HTML builders (no Streamlit code, so they can be tested alone).

Design language: a photography-first, Apple-style system. One interactive colour (Action Blue), near-black ink,
white and parchment surfaces, a dark hero tile, 18px hairline cards, pill buttons, and no shadows or gradients.
Risk direction is shown by position, sign and words, with minimal red and green as a secondary cue.
"""
from __future__ import annotations

from html import escape

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600&display=swap');
:root{
  --blue:#0066cc; --blue-focus:#0071e3; --ink:#1d1d1f; --ink-80:#333333; --muted:#6e6e73;
  --canvas:#ffffff; --parchment:#f5f5f7; --pearl:#fafafc; --tile:#272729; --hairline:#e0e0e0; --soft:#e8e8ed;
  --on-dark:#ffffff; --on-dark-muted:#cccccc; --lowers:#a1a1a6; --risk:#d70015; --ok:#248a3d;
  --sans:'SF Pro Text','SF Pro Display',-apple-system,BlinkMacSystemFont,'Inter',system-ui,'Segoe UI',sans-serif;
}
html, body, [class*="css"], .stApp { font-family:var(--sans); }
.stApp { background:var(--parchment); color:var(--ink); overflow-x:hidden; }
.stApp p, .stApp li, .stApp label { font-size:17px; line-height:1.47; letter-spacing:-0.016em; color:var(--ink); }
#MainMenu, footer, [data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"] { display:none; }
[data-testid="stSidebar"], [data-testid="collapsedControl"] { display:none; }
.block-container, [data-testid="stMainBlockContainer"] { max-width:860px; padding-top:0 !important; padding-bottom:80px; }

/* hero: full-bleed dark tile */
div.hero { background:var(--tile); color:var(--on-dark); width:100vw; margin-left:calc(50% - 50vw); padding:72px 0 64px; margin-bottom:32px; }
div.hero .hero-in { max-width:860px; margin:0 auto; padding:0 24px; }
div.hero h1.hero-title { color:var(--on-dark); font-family:var(--sans); font-size:56px; font-weight:600; line-height:1.07; letter-spacing:-0.28px; margin:20px 0 16px; padding:0; }
div.hero p.hero-lead { color:var(--on-dark-muted); font-size:24px; font-weight:300; line-height:1.5; letter-spacing:0; margin:0; max-width:680px; }
.pill { display:inline-block; background:rgba(255,255,255,.12); color:var(--on-dark); border-radius:9999px; padding:6px 14px; font-size:14px; font-weight:600; line-height:1.29; letter-spacing:-0.016em; }
.notice { background:var(--canvas); border:1px solid var(--hairline); color:var(--ink-80); border-radius:18px; padding:16px 20px; font-size:14px; line-height:1.43; letter-spacing:-0.016em; margin-bottom:24px; }

/* tabs (sub-nav feel) */
.stTabs [data-baseweb="tab-list"] { gap:8px; border-bottom:1px solid var(--hairline); }
.stTabs [data-baseweb="tab"] { height:48px; padding:0 14px; font-size:17px; font-weight:400; color:var(--muted); background:transparent; }
.stTabs [data-baseweb="tab"] p { font-size:17px; font-weight:400; color:inherit; }
.stTabs [aria-selected="true"], .stTabs [aria-selected="true"] p { color:var(--ink); font-weight:600; }
.stTabs [data-baseweb="tab-highlight"] { background:var(--blue); height:2px; }
.stTabs [data-baseweb="tab-border"] { background:transparent; }

/* form cards */
[data-testid="stForm"] { border:none; padding:0; background:transparent; }
[data-testid="stVerticalBlockBorderWrapper"] { background:var(--canvas); border:1px solid var(--hairline); border-radius:18px; box-shadow:none; padding:8px 8px; }
[data-testid="stForm"] [data-testid="stVerticalBlockBorderWrapper"] { margin-bottom:8px; }
.sec-title { font-size:21px; font-weight:600; line-height:1.19; letter-spacing:0.011em; color:var(--ink); margin:4px 0 4px; }
.sec-sub { color:var(--muted); font-size:14px; line-height:1.43; letter-spacing:-0.016em; margin:0 0 12px; }
[data-testid="stWidgetLabel"] p { font-size:14px; font-weight:400; line-height:1.43; letter-spacing:-0.016em; color:var(--ink); }

/* inputs: soft rects, pill primary button */
[data-baseweb="input"], [data-baseweb="base-input"] { border-radius:11px; background:var(--canvas); }
[data-baseweb="input"] { border:1px solid #d2d2d7; }
[data-baseweb="select"] > div { border-radius:11px; border:1px solid #d2d2d7; background:var(--canvas); }
[data-baseweb="input"]:focus-within, [data-baseweb="select"] > div:focus-within { border-color:var(--blue-focus); outline:2px solid var(--blue-focus); outline-offset:0; }
.stButton > button, [data-testid="stFormSubmitButton"] > button {
  border-radius:9999px; min-height:48px; padding:11px 22px; width:100%; border:none; box-shadow:none;
  background:var(--blue); color:var(--on-dark); font-size:17px; font-weight:400; letter-spacing:-0.016em; transition:transform .12s ease; }
.stButton > button p, [data-testid="stFormSubmitButton"] > button p { color:var(--on-dark); font-size:17px; font-weight:400; }
.stButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover { background:var(--blue); filter:brightness(1.06); }
.stButton > button:active, [data-testid="stFormSubmitButton"] > button:active { transform:scale(0.95); }
.stButton > button:focus-visible, [data-testid="stFormSubmitButton"] > button:focus-visible { outline:2px solid var(--blue-focus); outline-offset:2px; }

/* result card */
.rc { background:var(--canvas); border:1px solid var(--hairline); border-radius:18px; padding:32px; margin:24px 0 8px; }
.rc-top { display:flex; justify-content:space-between; align-items:flex-start; gap:16px; flex-wrap:wrap; }
.rc-label { color:var(--muted); font-size:14px; font-weight:600; line-height:1.29; letter-spacing:-0.016em; }
.rc-score { font-size:56px; font-weight:600; line-height:1.07; letter-spacing:-0.28px; color:var(--ink); }
.badge { display:inline-flex; align-items:center; gap:8px; border-radius:9999px; padding:10px 18px; font-size:17px; font-weight:600; background:var(--parchment); color:var(--ink); border:1px solid var(--hairline); }
.badge .dot { width:10px; height:10px; border-radius:50%; background:var(--ok); }
.badge.flag .dot { background:var(--risk); }
.scale { position:relative; margin:28px 4px 56px; }
.track { height:10px; background:var(--soft); border-radius:9999px; overflow:hidden; }
.fill { height:100%; border-radius:9999px; background:var(--ok); }
.fill.flag { background:var(--risk); }
.tick { position:absolute; top:-7px; width:2px; height:24px; background:var(--ink); border-radius:2px; }
.tick-label { position:absolute; top:28px; transform:translateX(-50%); font-size:14px; color:var(--muted); white-space:nowrap; font-weight:600; }
.end-label { position:absolute; top:28px; font-size:14px; color:var(--muted); }
.rc-text { color:var(--ink); line-height:1.47; font-size:17px; letter-spacing:-0.016em; margin:4px 0 0; }
.rc-stat { margin-top:16px; background:var(--parchment); border-radius:11px; padding:14px 18px; color:var(--ink-80); font-size:14px; line-height:1.43; letter-spacing:-0.016em; }

/* factor rows */
.fa { background:var(--canvas); border:1px solid var(--hairline); border-radius:18px; padding:24px; margin:8px 0; }
.fa-head { display:flex; justify-content:space-between; color:var(--muted); font-size:14px; font-weight:600; margin-bottom:8px; }
.fr { display:grid; grid-template-columns:minmax(150px,34%) 1fr 64px; align-items:center; gap:12px; padding:10px 0; border-top:1px solid var(--parchment); }
.fr:first-of-type { border-top:none; }
.fr-name { font-size:17px; font-weight:600; color:var(--ink); line-height:1.24; letter-spacing:-0.016em; }
.fr-val { font-size:14px; color:var(--muted); font-weight:400; }
.bars { position:relative; display:grid; grid-template-columns:1fr 1fr; height:12px; }
.bars:after { content:''; position:absolute; left:50%; top:-4px; bottom:-4px; width:1px; background:#c7c7cc; }
.bl { display:flex; justify-content:flex-end; } .br { display:flex; justify-content:flex-start; }
.bar-up { background:var(--risk); height:12px; border-radius:0 6px 6px 0; }
.bar-dn { background:var(--ok); height:12px; border-radius:6px 0 0 6px; }
.fr-pts { text-align:right; font-weight:600; font-size:17px; font-variant-numeric:tabular-nums; }
.up { color:var(--risk); } .dn { color:var(--ok); }
.hint { color:var(--muted); font-size:14px; margin-top:8px; line-height:1.43; letter-spacing:-0.016em; }

/* simple horizontal bars (importance, score bands) */
.hb { background:var(--canvas); border:1px solid var(--hairline); border-radius:18px; padding:16px 24px; margin:8px 0; }
.hb-row { display:grid; grid-template-columns:minmax(150px,34%) 1fr 64px; gap:12px; align-items:center; padding:8px 0; }
.hb-name { font-size:17px; font-weight:400; color:var(--ink); letter-spacing:-0.016em; }
.hb-track { height:10px; background:var(--soft); border-radius:9999px; overflow:hidden; }
.hb-fill { height:100%; background:var(--ink); border-radius:9999px; }
.hb-num { text-align:right; font-weight:600; font-size:17px; font-variant-numeric:tabular-nums; color:var(--ink); }

[data-testid="stMetric"] { background:var(--canvas); border:1px solid var(--hairline); border-radius:18px; padding:20px 20px; }
[data-testid="stMetricLabel"] p { font-size:14px; color:var(--muted); }
[data-testid="stMetricValue"] { font-size:40px; font-weight:600; line-height:1.1; letter-spacing:0; }
[data-testid="stCaptionContainer"] p, .stCaption { font-size:14px; color:var(--muted); line-height:1.43; }

@media (max-width: 640px) {
  div.hero { padding:48px 0 40px; }
  div.hero h1.hero-title { font-size:34px; }
  div.hero p.hero-lead { font-size:19px; }
  .rc { padding:24px 20px; } .rc-score { font-size:44px; }
  .fr, .hb-row { grid-template-columns:1fr 56px; }
  .fr .bars { grid-column:1 / -1; order:3; }
  .hb-row .hb-track { grid-column:1 / -1; order:3; }
}
</style>
"""


def header_html() -> str:
    return ("<div class='hero'><div class='hero-in'><span class='pill'>Educational demo &middot; synthetic data</span>"
            "<h1 class='hero-title'>Student Academic Risk Check</h1>"
            "<p class='hero-lead'>Enter a student's details to see a risk score and the main reasons behind it, "
            "so an adviser can decide who to check in with first.</p></div></div>")


def notice_html(text: str) -> str:
    return f"<div class='notice'>{escape(text)}</div>"


def section_title(title: str, sub: str = "") -> str:
    s = f"<div class='sec-title'>{escape(title)}</div>"
    return s + (f"<div class='sec-sub'>{escape(sub)}</div>" if sub else "")


def result_card_html(score: float, threshold: float, flagged: bool, sentence: str, band_text: str | None) -> str:
    state = "flag" if flagged else ""
    pct = max(0.0, min(score, 1.0)) * 100
    tpos = max(0.0, min(threshold, 1.0)) * 100
    badge = "Flagged: suggest a check-in" if flagged else "Not flagged"
    stat = f"<div class='rc-stat'>{escape(band_text)}</div>" if band_text else ""
    return (
        f"<div class='rc {state}'>"
        f"<div class='rc-top'><div><div class='rc-label'>Risk score</div><div class='rc-score'>{score:.2f}</div></div>"
        f"<div class='badge {state}'><span class='dot'></span>{badge}</div></div>"
        f"<div class='scale'><div class='track'><div class='fill {state}' style='width:{pct:.1f}%'></div></div>"
        f"<div class='tick' style='left:{tpos:.1f}%'></div>"
        f"<div class='tick-label' style='left:{tpos:.1f}%'>Alert level {threshold:.2f}</div>"
        f"<div class='end-label' style='left:0'>0</div><div class='end-label' style='right:0'>1</div></div>"
        f"<p class='rc-text'>{escape(sentence)}</p>{stat}</div>"
    )


def factors_html(reasons: list[dict]) -> str:
    if not reasons:
        return "<div class='fa'><div class='fr-name'>No single factor moves this student's score noticeably away from a typical student's.</div></div>"
    biggest = max(abs(r["effect_points"]) for r in reasons) or 1.0
    rows = []
    for r in reasons:
        w = abs(r["effect_points"]) / biggest * 100
        up = r["effect_points"] > 0
        sign = "+" if up else ""
        left = "" if up else f"<div class='bar-dn' style='width:{w:.0f}%'></div>"
        right = f"<div class='bar-up' style='width:{w:.0f}%'></div>" if up else ""
        rows.append(
            f"<div class='fr'><div><div class='fr-name'>{escape(r['label'])}</div><div class='fr-val'>{escape(str(r['value']))}</div></div>"
            f"<div class='bars'><div class='bl'>{left}</div><div class='br'>{right}</div></div>"
            f"<div class='fr-pts {'up' if up else 'dn'}'>{sign}{r['effect_points']}</div></div>"
        )
    head = "<div class='fa-head'><span>Lowers the score</span><span>Raises the score</span></div>"
    return f"<div class='fa'>{head}{''.join(rows)}</div>"


def hbars_html(items: list[tuple[str, float, str]], max_value: float | None = None) -> str:
    """items: (name, value, printed_value). Bars scale to max_value (default: largest value)."""
    top = max_value or max((v for _, v, _ in items), default=1.0) or 1.0
    rows = "".join(
        f"<div class='hb-row'><div class='hb-name'>{escape(n)}</div>"
        f"<div class='hb-track'><div class='hb-fill' style='width:{max(v, 0) / top * 100:.0f}%'></div></div>"
        f"<div class='hb-num'>{escape(txt)}</div></div>" for n, v, txt in items)
    return f"<div class='hb'>{rows}</div>"