"""Shared DeepLens design system: CSS, FX, logo, header/footer, reusable components."""
from __future__ import annotations
import html as _h
from functools import lru_cache
import streamlit as st
import streamlit.components.v1 as components
import config

LOGO_SVG = (config.ASSETS_DIR / "logo.svg").read_text(encoding="utf-8").replace('width="256" height="256"', 'width="34" height="34"')

# Lucide-style 24px stroke icons (inline, no external requests)
ICONS = {
    "scan": '<path d="M3 7V5a2 2 0 0 1 2-2h2M17 3h2a2 2 0 0 1 2 2v2M21 17v2a2 2 0 0 1-2 2h-2M7 21H5a2 2 0 0 1-2-2v-2"/><circle cx="12" cy="11" r="3"/><path d="M7 17c1-2 3-3 5-3s4 1 5 3"/>',
    "video": '<rect x="2" y="5" width="14" height="14" rx="2"/><path d="m22 8-6 4 6 4z"/>',
    "cpu": '<rect x="5" y="5" width="14" height="14" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v4M15 1v4M9 19v4M15 19v4M1 9h4M1 15h4M19 9h4M19 15h4"/>',
    "flame": '<path d="M12 2c1 4 5 6 5 11a5 5 0 0 1-10 0c0-2 1-3 2-4 0 2 1 3 2 3 0-4-1-6 1-10z"/>',
    "flask": '<path d="M9 3h6M10 3v6L4.5 19a2 2 0 0 0 1.8 3h11.4a2 2 0 0 0 1.8-3L14 9V3"/><path d="M7.5 15h9"/>',
    "chart": '<path d="M3 3v18h18"/><path d="m7 15 4-5 3 3 5-7"/>',
    "gauge": '<path d="M12 14l4-4"/><path d="M3.3 17a10 10 0 1 1 17.4 0"/>',
    "file": '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5M12 12v5m0 0-2-2m2 2 2-2"/>',
    "shield": '<path d="M12 3 4 6v6c0 5 3.5 8 8 9 4.5-1 8-4 8-9V6z"/><path d="m9 12 2 2 4-4"/>',
    "eye": '<path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>',
    "layers": '<path d="m12 3 9 5-9 5-9-5z"/><path d="m3 13 9 5 9-5M3 17.5l9 5 9-5"/>',
    "db": '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>',
    "lock": '<rect x="4" y="11" width="16" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/>',
    "bolt": '<path d="M13 2 4 14h7l-1 8 9-12h-7z"/>',
    "code": '<path d="m8 8-5 4 5 4M16 8l5 4-5 4M14 4l-4 16"/>',
    "book": '<path d="M4 4h7a3 3 0 0 1 3 3v14a2 2 0 0 0-2-2H4zM20 4h-6M20 4v15h-6"/>',
    "mail": '<rect x="3" y="5" width="18" height="14" rx="2"/><path d="m3 7 9 6 9-6"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8h.01"/>',
    "alert": '<path d="M12 3 2 20h20z"/><path d="M12 10v4M12 17h.01"/>',
    "net": '<circle cx="6" cy="6" r="2"/><circle cx="18" cy="6" r="2"/><circle cx="12" cy="18" r="2"/><path d="m8 7 3 9M16 7l-3 9M8 6h8"/>',
    "image": '<rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="9" cy="10" r="2"/><path d="m21 16-5-5-8 8"/>',
    "upload": '<path d="M12 16V4m0 0-4 4m4-4 4 4M4 16v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3"/>',
    "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>',
}


def icon(name: str) -> str:
    return f'<div class="dl-ico"><svg viewBox="0 0 24 24" aria-hidden="true">{ICONS.get(name, ICONS["info"])}</svg></div>'


@lru_cache(maxsize=1)
def _css() -> str:
    return (config.ASSETS_DIR / "style.css").read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def _fx_js() -> str:
    return (config.ASSETS_DIR / "fx.js").read_text(encoding="utf-8")


def _html_frame(html: str, height: int) -> None:
    """Embed an HTML document in an iframe. Uses st.iframe (Streamlit >= 1.5x) and falls back to the
    older components.html on versions that predate it."""
    if hasattr(st, "iframe"):
        st.iframe(html, height=max(height, 1))
    else:  # pragma: no cover - older Streamlit
        components.html(html, height=height)


def inject_css() -> None:
    st.markdown(f"<style>{_css()}</style>", unsafe_allow_html=True)


def fx() -> None:
    """Inject particle network / card tilt / scroll-reveal into the parent page (once, idempotent)."""
    js = _fx_js()
    with st.container(key="dl-fx"):
        _html_frame(
            "<script>try{var d=window.parent.document;if(!d.getElementById('dl-fx-script')){var s=d.createElement('script');"
            "s.id='dl-fx-script';s.textContent=" + __import__("json").dumps(js) + ";d.head.appendChild(s);}}catch(e){}</script>", 1)


def splash() -> None:
    """Animated loading screen, shown once per browser session."""
    if st.session_state.get("_splash"):
        return
    st.session_state["_splash"] = True
    st.markdown(f'<div class="dl-splash"><div>{LOGO_SVG.replace("34", "84")}INITIALISING NEURAL LENS<div class="ld"><i></i></div></div></div>',
                unsafe_allow_html=True)


# ------------------------------------------------------------------ navigation
NAV = [("views/home.py", "Home"), ("views/about.py", "About Project"), ("views/features.py", "Features"),
       ("views/how_it_works.py", "How It Works"), ("views/image_scanner.py", "Image Scanner"),
       ("views/video_scanner.py", "Video Scanner"), ("views/dashboard.py", "Dashboard"),
       ("views/performance.py", "Model Performance"), ("views/mlflow_page.py", "MLflow Experiments"),
       ("views/documentation.py", "Documentation"), ("views/contact.py", "Contact")]


def header() -> None:
    with st.container(key="dl-header"):
        a, b, c = st.columns([1.15, 9.6, 1.35], vertical_alignment="center")
        with a:
            st.markdown(f'<div class="dl-brand">{LOGO_SVG}<span>DeepLens</span></div>', unsafe_allow_html=True)
        with b:
            with st.container(horizontal=True, gap="xxsmall", key="dl-nav"):
                for path, label in NAV:
                    st.page_link(path, label=label)
            with st.container(key="dl-menu"):
                with st.popover("☰  Menu", use_container_width=True):
                    for path, label in NAV:
                        st.page_link(path, label=label)
        with c:
            with st.container(key="dl-cta"):
                st.page_link("views/image_scanner.py", label="Launch Scanner")


def footer() -> None:
    st.markdown('<div class="dl-footer"></div>', unsafe_allow_html=True)
    with st.container(key="dl-footer"):
        c1, c2, c3, c4 = st.columns([2.2, 1.3, 1.3, 1.3])
        with c1:
            st.markdown(f'<div class="dl-brand">{LOGO_SVG}<span>DeepLens</span></div>'
                        f'<p style="margin-top:.6rem">{config.APP_TITLE}<br>An AI-assisted digital-forensics demo that estimates whether a face image or video '
                        f'is authentic or AI-manipulated. Results are estimates, not proof.</p>', unsafe_allow_html=True)
        with c2:
            st.markdown("<div class='dl-footer'><h5>Quick Navigation</h5></div>", unsafe_allow_html=True)
            for p, l in [("views/home.py", "Home"), ("views/about.py", "About"), ("views/features.py", "Features"), ("views/dashboard.py", "Dashboard"),
                         ("views/image_scanner.py", "Image Scanner"), ("views/video_scanner.py", "Video Scanner"), ("views/documentation.py", "Documentation")]:
                st.page_link(p, label=l)
        with c3:
            st.markdown("<div class='dl-footer'><h5>Resources</h5></div>", unsafe_allow_html=True)
            for p, l in [("views/privacy.py", "Privacy Policy"), ("views/terms.py", "Terms and Conditions"), ("views/faq.py", "FAQs"), ("views/contact.py", "Contact")]:
                st.page_link(p, label=l)
        with c4:
            st.markdown("<div class='dl-footer'><h5>Technology</h5><ul><li>PyTorch</li><li>MLflow</li><li>OpenCV</li><li>EfficientNet-B0</li><li>Computer Vision</li></ul>"
                        f"<h5 style='margin-top:1rem'>Academic</h5><p>{config.ACADEMIC_LINE}</p></div>", unsafe_allow_html=True)
    st.markdown(f'<div class="dl-copy">{config.COPYRIGHT}<br>Developed as part of the Programming for AI Project. Not affiliated with or endorsed by any institution, '
                'dataset owner or standards body.</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ components
def hero_3d(height: int = 430) -> None:
    _html_frame((config.ASSETS_DIR / "hero3d.html").read_text(encoding="utf-8"), height)


def page_hero(kicker: str, title: str, sub: str = "") -> None:
    st.markdown(f'<div class="dl-page-hero dl-reveal"><span class="dl-kicker"><i></i>{_h.escape(kicker)}</span><h1>{_h.escape(title)}</h1>'
                f'<p>{_h.escape(sub)}</p></div>', unsafe_allow_html=True)


def section(title: str, sub: str = "") -> None:
    st.markdown(f'<div class="dl-sec dl-reveal"><h3>{_h.escape(title)}</h3>' + (f'<p>{_h.escape(sub)}</p>' if sub else "") + '</div>',
                unsafe_allow_html=True)


def cards(items, min_px: int = 235, flow: bool = False) -> None:
    """items: (icon_name, title, body). Responsive CSS grid with 3D tilt + scroll reveal."""
    out = []
    for ic, t, b in items:
        out.append(f'<div class="dl-card">{icon(ic) if ic else ""}<h4>{_h.escape(t)}</h4><p>{b}</p></div>')
    cls = "dl-flow" if flow else "dl-grid"
    st.markdown(f'<div class="{cls} dl-reveal" style="--min:{min_px}px">' + "".join(out) + "</div>", unsafe_allow_html=True)


def tech_cards(items) -> None:
    """items: (abbr, name, desc, c1, c2) — monogram chips (no third-party logos)."""
    out = []
    for ab, name, desc, c1, c2 in items:
        out.append(f'<div class="dl-card"><span class="dl-chip" style="--c1:{c1};--c2:{c2}">{ab}</span><h4>{_h.escape(name)}</h4><p>{desc}</p></div>')
    st.markdown('<div class="dl-grid dl-reveal" style="--min:210px">' + "".join(out) + "</div>", unsafe_allow_html=True)


def stats(items) -> None:
    """items: (value, label). Integers animate (CSS @property counter) from 0 to the REAL value; text is shown as-is."""
    out = []
    for v, l in items:
        if isinstance(v, int) and not isinstance(v, bool):
            val = f'<div class="v" style="--target:{v}"></div>'
        else:
            val = f'<div class="v txt">{_h.escape(str(v))}</div>'
        out.append(f'<div class="dl-card dl-stat">{val}<div class="l">{_h.escape(l)}</div></div>')
    st.markdown('<div class="dl-grid" style="--min:170px">' + "".join(out) + "</div>", unsafe_allow_html=True)


def scan_visual() -> None:
    st.markdown("""<div class="dl-scan" aria-label="Illustration of facial scanning"><svg viewBox="0 0 100 130" fill="none" stroke="#22d3ee" stroke-width="1.2">
<path d="M50 6C28 6 18 26 18 52c0 24 10 46 32 46s32-22 32-46C82 26 72 6 50 6z" opacity=".8"/>
<path d="M30 48c5-4 12-4 17 0M53 48c5-4 12-4 17 0M50 54v18m-8 12c5 4 11 4 16 0" opacity=".9"/>
<path d="M18 62c-6 0-6 14 0 14M82 62c6 0 6 14 0 14" opacity=".5"/><path d="M34 98c-10 6-22 8-26 24M66 98c10 6 22 8 26 24" opacity=".4"/>
<g fill="#22d3ee" stroke="none"><circle cx="38" cy="50" r="1.6"/><circle cx="62" cy="50" r="1.6"/><circle cx="50" cy="72" r="1.6"/><circle cx="42" cy="84" r="1.6"/><circle cx="58" cy="84" r="1.6"/><circle cx="26" cy="64" r="1.3"/><circle cx="74" cy="64" r="1.3"/></g>
<g stroke="#3b82f6" stroke-width=".5" opacity=".8"><path d="M38 50 62 50 50 72zM38 50 26 64 42 84 50 72 58 84 74 64 62 50"/></g></svg>
<span class="brk tl"></span><span class="brk tr"></span><span class="brk bl"></span><span class="brk br"></span><span class="line"></span>
<span class="lab">FACE REGION LOCKED</span><span class="lab2">224 × 224</span></div>""", unsafe_allow_html=True)


def result_panel(label: str, real_p: float, fake_p: float, heading: str = "MODEL ESTIMATE", sub: str = "", meta: dict | None = None) -> None:
    """Animated REAL / FAKE result card (pop-in, scan sweep, animated probability bar)."""
    cls = label.lower()
    meta_html = "".join(f"<div><b>{_h.escape(k)}</b><span>{_h.escape(str(v))}</span></div>" for k, v in (meta or {}).items())
    st.markdown(f"""<div class="dl-result {cls} scan"><div class="tag">{_h.escape(heading)}</div><div class="big">{label}</div>
<div class="sub">{_h.escape(sub)}</div>
<div class="dl-bar" style="--p:{real_p * 100:.2f}"><div class="r"></div><div class="f"></div></div>
<div class="dl-legend"><span class="r">REAL {real_p:.1%}</span><span class="f">FAKE {fake_p:.1%}</span></div>
<div class="dl-meta">{meta_html}</div></div>""", unsafe_allow_html=True)


def warn(msg: str) -> None: st.markdown(f'<div class="dl-warn">⚠️ {msg}</div>', unsafe_allow_html=True)
def note(msg: str) -> None: st.markdown(f'<div class="dl-note">ℹ️ {msg}</div>', unsafe_allow_html=True)
def error(msg: str) -> None: st.markdown(f'<div class="dl-err">⛔ {_h.escape(msg)}</div>', unsafe_allow_html=True)


def regime_banner(regime) -> None:
    if regime != "full":
        warn(f"Current model was trained on data regime <b>'{_h.escape(str(regime))}'</b>. This is a development/sample result and must "
             "<b>NOT</b> be presented as final research performance.")


def model_not_ready(msg: str) -> None:
    st.markdown(f'<div class="dl-err"><b>Model not ready.</b> {_h.escape(msg)}<br>No predictions are shown until a trained checkpoint exists '
                '(DeepLens never substitutes random or hard-coded outputs).</div>', unsafe_allow_html=True)
    st.code("python scripts/prepare_dataset.py --regime dev_sample\npython scripts/run_experiments.py --epochs 5", language="powershell")


def style_fig(fig, height: int | None = None):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(8,18,43,.55)",
                      font=dict(family="Inter, sans-serif", color="#c9d8f2"), margin=dict(l=10, r=10, t=50, b=10),
                      colorway=["#22d3ee", "#3b82f6", "#8b5cf6", "#34d399", "#fb7185", "#f59e0b"], height=height)
    fig.update_xaxes(gridcolor="#17305e66"); fig.update_yaxes(gridcolor="#17305e66")
    return fig


def fmt(v, nd: int = 3) -> str:
    return "—" if v is None or v != v else f"{v:.{nd}f}"


def page_setup() -> None:
    """Call at the top of app.py for every run."""
    inject_css(); fx(); splash()
