"""
Minimal purple & white theme system for doclumi (Light & Dark modes).

Injects scoped CSS into Streamlit and provides HTML-escaped card helpers for:
- Brand header & hero empty state
- Groundedness / hallucination verification badges
- Source citation cards displaying dense, BM25, and rerank scores
- Document library cards
"""

from __future__ import annotations

import html
from typing import Optional

from app.schemas import SourceCitation, VerificationResult, VerificationVerdict


def get_theme_css(dark_mode: bool = False) -> str:
    """Return complete CSS stylesheet for the selected theme."""
    if dark_mode:
        bg = "#0E0B16"
        sidebar_bg = "#141020"
        surface = "#191426"
        surface_hover = "#211A33"
        border = "#2D2540"
        text = "#F3F0FA"
        muted = "#A59BBE"
        accent = "#8B5CF6"
        accent_hover = "#7C3AED"
        accent_soft = "rgba(139, 92, 246, 0.16)"
        badge_ok_bg = "rgba(16, 185, 129, 0.16)"
        badge_ok_fg = "#6EE7B7"
        badge_warn_bg = "rgba(245, 158, 11, 0.16)"
        badge_warn_fg = "#FCD34D"
        badge_bad_bg = "rgba(239, 68, 68, 0.16)"
        badge_bad_fg = "#FCA5A5"
        shadow = "0 4px 20px rgba(0, 0, 0, 0.32)"
    else:
        bg = "#FFFFFF"
        sidebar_bg = "#F8F6FC"
        surface = "#FFFFFF"
        surface_hover = "#F5F2FB"
        border = "#E8E2F4"
        text = "#1B1528"
        muted = "#6E6585"
        accent = "#7C3AED"
        accent_hover = "#6D28D9"
        accent_soft = "#F3EEFF"
        badge_ok_bg = "#ECFDF5"
        badge_ok_fg = "#047857"
        badge_warn_bg = "#FFFBEB"
        badge_warn_fg = "#B45309"
        badge_bad_bg = "#FEF2F2"
        badge_bad_fg = "#B91C1C"
        shadow = "0 2px 14px rgba(124, 58, 237, 0.06)"

    return f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    :root {{
        --dl-bg: {bg};
        --dl-sidebar: {sidebar_bg};
        --dl-surface: {surface};
        --dl-surface-hover: {surface_hover};
        --dl-border: {border};
        --dl-text: {text};
        --dl-muted: {muted};
        --dl-accent: {accent};
        --dl-accent-hover: {accent_hover};
        --dl-accent-soft: {accent_soft};
        --dl-ok-bg: {badge_ok_bg};
        --dl-ok-fg: {badge_ok_fg};
        --dl-warn-bg: {badge_warn_bg};
        --dl-warn-fg: {badge_warn_fg};
        --dl-bad-bg: {badge_bad_bg};
        --dl-bad-fg: {badge_bad_fg};
        --dl-shadow: {shadow};
    }}

    html, body, [class*="css"] {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }}

    /* Main canvas */
    .stApp {{
        background-color: var(--dl-bg);
        color: var(--dl-text);
    }}

    /* Keep Streamlit top chrome minimal */
    header[data-testid="stHeader"] {{
        background: transparent;
    }}

    /* Sidebar */
    section[data-testid="stSidebar"] {{
        background-color: var(--dl-sidebar);
        border-right: 1px solid var(--dl-border);
    }}
    section[data-testid="stSidebar"] * {{
        color: var(--dl-text);
    }}

    /* Main container spacing */
    .block-container {{
        padding-top: 1.6rem;
        padding-bottom: 4.5rem;
        max-width: 1080px;
    }}

    /* Typography */
    h1, h2, h3, h4, p, li, label, span {{
        color: var(--dl-text);
    }}

    /* Buttons */
    .stButton > button {{
        border-radius: 10px;
        border: 1px solid var(--dl-border);
        background-color: var(--dl-surface);
        color: var(--dl-text);
        font-weight: 500;
        transition: all 0.16s ease;
    }}
    .stButton > button:hover {{
        border-color: var(--dl-accent);
        background-color: var(--dl-accent-soft);
        color: var(--dl-accent);
    }}
    .stButton > button[kind="primary"] {{
        background-color: var(--dl-accent);
        border-color: var(--dl-accent);
        color: #FFFFFF !important;
    }}
    .stButton > button[kind="primary"] * {{
        color: #FFFFFF !important;
    }}
    .stButton > button[kind="primary"]:hover {{
        background-color: var(--dl-accent-hover);
        border-color: var(--dl-accent-hover);
    }}

    /* Download button */
    .stDownloadButton > button {{
        border-radius: 10px;
        border: 1px solid var(--dl-accent);
        background-color: var(--dl-accent-soft);
        color: var(--dl-accent);
        font-weight: 600;
    }}

    /* Inputs & textareas */
    .stTextInput input, .stTextArea textarea, div[data-baseweb="select"] > div {{
        background-color: var(--dl-surface) !important;
        border-color: var(--dl-border) !important;
        color: var(--dl-text) !important;
        border-radius: 10px !important;
    }}
    .stTextInput input:focus, .stTextArea textarea:focus {{
        border-color: var(--dl-accent) !important;
        box-shadow: 0 0 0 2px var(--dl-accent-soft) !important;
    }}

    /* Tabs */
    button[data-baseweb="tab"] {{
        border-radius: 10px 10px 0 0;
        color: var(--dl-muted) !important;
        font-weight: 500;
        padding: 0.5rem 1rem;
    }}
    button[data-baseweb="tab"][aria-selected="true"] {{
        color: var(--dl-accent) !important;
        font-weight: 600;
    }}
    div[data-baseweb="tab-highlight"] {{
        background-color: var(--dl-accent) !important;
    }}

    /* Chat bubbles */
    div[data-testid="stChatMessage"] {{
        background-color: var(--dl-surface);
        border: 1px solid var(--dl-border);
        border-radius: 14px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.75rem;
        box-shadow: var(--dl-shadow);
    }}

    /* File uploader */
    div[data-testid="stFileUploader"] section {{
        background-color: var(--dl-surface);
        border: 1px dashed var(--dl-border);
        border-radius: 12px;
    }}

    /* Expanders */
    div[data-testid="stExpander"] {{
        background-color: var(--dl-surface);
        border: 1px solid var(--dl-border);
        border-radius: 12px;
    }}

    /* Metrics */
    div[data-testid="stMetric"] {{
        background-color: var(--dl-surface);
        border: 1px solid var(--dl-border);
        border-radius: 12px;
        padding: 0.85rem 1rem;
        box-shadow: var(--dl-shadow);
    }}
    div[data-testid="stMetricLabel"] {{
        color: var(--dl-muted) !important;
    }}

    /* Custom doclumi Brand Header */
    .dl-brand {{
        display: flex;
        align-items: center;
        gap: 0.65rem;
        margin-bottom: 0.35rem;
    }}
    .dl-logo {{
        width: 34px;
        height: 34px;
        border-radius: 10px;
        background: linear-gradient(135deg, #7C3AED, #A78BFA);
        display: flex;
        align-items: center;
        justify-content: center;
        color: #FFFFFF;
        font-weight: 700;
        font-size: 1.05rem;
        box-shadow: 0 4px 12px rgba(124, 58, 237, 0.28);
    }}
    .dl-brand-name {{
        font-size: 1.3rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: var(--dl-text);
        line-height: 1.1;
    }}
    .dl-brand-sub {{
        font-size: 0.76rem;
        color: var(--dl-muted);
        margin-top: 1px;
    }}

    /* Hero Banner */
    .dl-hero {{
        background: linear-gradient(135deg, var(--dl-accent-soft) 0%, var(--dl-surface) 100%);
        border: 1px solid var(--dl-border);
        border-radius: 16px;
        padding: 1.6rem 1.8rem;
        margin-bottom: 1.2rem;
    }}
    .dl-hero h2 {{
        margin: 0 0 0.45rem 0;
        font-size: 1.45rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }}
    .dl-hero p {{
        margin: 0;
        color: var(--dl-muted);
        font-size: 0.94rem;
        line-height: 1.55;
    }}

    /* Status Pill */
    .dl-pill {{
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        background-color: var(--dl-accent-soft);
        color: var(--dl-accent);
        border: 1px solid var(--dl-border);
    }}
    .dl-badge-ok {{
        background-color: var(--dl-ok-bg);
        color: var(--dl-ok-fg);
        border: 1px solid transparent;
    }}
    .dl-badge-warn {{
        background-color: var(--dl-warn-bg);
        color: var(--dl-warn-fg);
        border: 1px solid transparent;
    }}
    .dl-badge-bad {{
        background-color: var(--dl-bad-bg);
        color: var(--dl-bad-fg);
        border: 1px solid transparent;
    }}

    /* Citation Cards */
    .dl-cite-card {{
        background-color: var(--dl-surface);
        border: 1px solid var(--dl-border);
        border-left: 3px solid var(--dl-accent);
        border-radius: 12px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.65rem;
    }}
    .dl-cite-header {{
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 0.5rem;
        margin-bottom: 0.4rem;
    }}
    .dl-cite-title {{
        font-size: 0.86rem;
        font-weight: 600;
        color: var(--dl-text);
    }}
    .dl-cite-meta {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.35rem;
    }}
    .dl-score-chip {{
        font-size: 0.71rem;
        font-weight: 500;
        color: var(--dl-muted);
        background-color: var(--dl-accent-soft);
        border-radius: 6px;
        padding: 0.12rem 0.45rem;
    }}
    .dl-cite-excerpt {{
        font-size: 0.82rem;
        line-height: 1.5;
        color: var(--dl-muted);
        margin: 0;
        white-space: pre-wrap;
    }}

    /* Document Cards */
    .dl-doc-card {{
        background-color: var(--dl-surface);
        border: 1px solid var(--dl-border);
        border-radius: 12px;
        padding: 0.9rem 1.05rem;
        margin-bottom: 0.6rem;
        box-shadow: var(--dl-shadow);
    }}
    .dl-doc-title {{
        font-weight: 600;
        font-size: 0.94rem;
        color: var(--dl-text);
        margin-bottom: 0.25rem;
        word-break: break-word;
    }}
    .dl-doc-sub {{
        font-size: 0.78rem;
        color: var(--dl-muted);
    }}
    </style>
    """


def render_brand_html(subtitle: str = "AI Research Assistant") -> str:
    return f"""
    <div class="dl-brand">
        <div class="dl-logo">d</div>
        <div>
            <div class="dl-brand-name">doclumi</div>
            <div class="dl-brand-sub">{html.escape(subtitle)}</div>
        </div>
    </div>
    """


def render_verification_badge_html(verification: Optional[VerificationResult]) -> str:
    if not verification or verification.verdict == VerificationVerdict.NOT_VERIFIED:
        return ""

    if verification.verdict == VerificationVerdict.SUPPORTED:
        cls = "dl-badge-ok"
        label = "Verified Grounded"
    elif verification.verdict == VerificationVerdict.PARTIALLY_SUPPORTED:
        cls = "dl-badge-warn"
        label = "Partially Grounded"
    else:
        cls = "dl-badge-bad"
        label = "Low Confidence · Review"

    score_pct = int(round(verification.groundedness_score * 100))
    cov_pct = int(round(verification.citation_coverage * 100))
    method_label = "LLM Judge + Rules" if verification.method == "hybrid_llm_judge" else "Rule Audit"
    explanation = html.escape(verification.explanation)

    return f"""
    <div style="margin: 0.35rem 0 0.55rem 0; display: flex; flex-wrap: wrap; align-items: center; gap: 0.45rem;">
        <span class="dl-pill {cls}">{label}</span>
        <span class="dl-score-chip">Groundedness: {score_pct}%</span>
        <span class="dl-score-chip">Citation Coverage: {cov_pct}%</span>
        <span class="dl-score-chip">Risk: {html.escape(verification.hallucination_risk.title())}</span>
        <span class="dl-score-chip">{method_label}</span>
    </div>
    <div style="font-size: 0.78rem; color: var(--dl-muted); margin-bottom: 0.45rem;">{explanation}</div>
    """


def render_citation_card_html(citation: SourceCitation) -> str:
    page_tag = f" · p. {citation.page}" if citation.page else ""
    title = html.escape(f"[Source {citation.index}] {citation.source_name}{page_tag}")
    excerpt_text = citation.excerpt[:460] + ("…" if len(citation.excerpt) > 460 else "")
    excerpt = html.escape(excerpt_text)

    chips = [f'<span class="dl-score-chip">Score {citation.score:.2f}</span>']
    if citation.vector_score is not None:
        chips.append(f'<span class="dl-score-chip">Dense {citation.vector_score:.2f}</span>')
    if citation.bm25_score is not None:
        chips.append(f'<span class="dl-score-chip">BM25 {citation.bm25_score:.2f}</span>')
    if citation.rerank_score is not None:
        chips.append(f'<span class="dl-score-chip">Rerank {citation.rerank_score:.2f}</span>')
    chips.append(f'<span class="dl-score-chip">{html.escape(citation.source_type.upper())}</span>')

    return f"""
    <div class="dl-cite-card">
        <div class="dl-cite-header">
            <div class="dl-cite-title">{title}</div>
            <div class="dl-cite-meta">{"".join(chips)}</div>
        </div>
        <p class="dl-cite-excerpt">{excerpt}</p>
    </div>
    """
