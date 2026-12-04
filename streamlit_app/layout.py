"""Shared layout adapted from the original dashboard."""

import streamlit as st

COLORS = {
    "accent": "#22d3ee", "warning": "#fbbf24", "card": "#121a2e",
    "border": "#243049", "border_dim": "#1c2640", "text": "#e5e7eb",
    "text_dim": "#a8b0c2", "text_mute": "#a8b0c2",
}

def inject_style():
    st.markdown(
        """
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Noto+Sans+KR:wght@400;500&display=swap" rel="stylesheet">
        <link href="https://fonts.googleapis.com/css2?family=Material+Symbols+Outlined:opsz,wght,FILL,GRAD@24,400,0,0" rel="stylesheet">

        <style>
        /* 표면 폰트: Plus Jakarta Sans(영문) → Noto Sans KR(국문) 폴백 */
        html, body, [class*="css"], .stMarkdown, .stApp {
            font-family: 'Plus Jakarta Sans', 'Noto Sans KR', system-ui, -apple-system, sans-serif;
        }

        /* 메인 컨테이너 여백 */
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1280px;
        }

        /* 제목 자간 살짝 좁혀 전문적 무게감 (레퍼런스 A 느낌) */
        h1, h2, h3 { letter-spacing: -0.5px; }

        /* expander 위 여백 (앞 요소와 간격) */
        [data-testid="stExpander"] { margin-top: 10px; }

        /* expander(한국어 설명 숨김용) 내부 글자 톤 — 작게 */
        [data-testid="stExpander"] .stMarkdown p,
        [data-testid="stExpander"] .stMarkdown li,
        [data-testid="stExpander"] .stMarkdown td,
        [data-testid="stExpander"] .stMarkdown th {
            font-size: 12px;
            line-height: 1.6;
            font-family: 'Noto Sans KR', 'Plus Jakarta Sans', sans-serif;
            color: #a8b0c2;
        }
        [data-testid="stExpander"] summary p { font-size: 12px; }
        [data-testid="stExpander"] .stMarkdown h4 { font-size: 13px; }

        /* 숫자 메트릭 가독성 (tabular-nums) */
        .metric-num { font-variant-numeric: tabular-nums; }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────
# 공통 헤더 — 상단 작은 태그 + 큰 제목 + 부제 (레퍼런스 A 감성)
#   tag_en: 위에 작게 박는 분류 라벨 (예: "S&P 500 · LSTM MODEL STUDY")
# ─────────────────────────────────────────────────────────────
def render_header(title_en: str, subtitle_en: str, icon: str = "monitoring"):
    icon_html = (
        f'<span class="material-symbols-outlined" style="font-size:30px; '
        f'color:{COLORS["accent"]}; vertical-align:-5px; margin-right:10px;">{icon}</span>'
        if icon else ""
    )
    st.markdown(
        f"""
        <div style="font-size:28px; font-weight:700; color:#f3f4f6; letter-spacing:0px;
                    line-height:1.5; padding:6px 40px 4px 0; overflow:visible; white-space:normal;">
            {icon_html}{title_en}
        </div>
        <div style="font-size:14px; color:{COLORS['text_dim']}; margin-top:4px; margin-bottom:18px;">
            {subtitle_en}
        </div>
        """,
        unsafe_allow_html=True,
    )



def section_label(label_en: str, hint_en: str = ""):
    hint_html = (
        f'<div style="font-size:13px; color:{COLORS["text_mute"]}; margin-top:2px;">{hint_en}</div>'
        if hint_en else ""
    )
    st.markdown(
        f"""
        <div style="border-left:3px solid {COLORS['accent']}; padding-left:14px; margin-top:36px; margin-bottom:18px;">
            <div style="font-size:11px; color:{COLORS['accent']}; letter-spacing:1.5px; font-weight:600;">{label_en}</div>
            {hint_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────
# 한/영 caption — 영문 표면 + 한국어는 expander 로 '숨김'
#   네 컨셉의 핵심 구현. 페이지 전반에서 재사용.
# ─────────────────────────────────────────────────────────────
def bilingual_caption(en: str, kr: str, kr_label: str = "Details (Korean)"):
    st.caption(en)
    with st.expander(kr_label):
        st.markdown(kr)



def finding_rows(rows: list):
    color_map = {"cyan": COLORS["accent"], "amber": COLORS["warning"], "neutral": "#f3f4f6"}
    inner = ""
    for i, (value, text, accent) in enumerate(rows):
        col = color_map.get(accent, "#f3f4f6")
        border = "" if i == len(rows) - 1 else f"border-bottom:0.5px solid {COLORS['border_dim']};"
        inner += (
            f'<div style="display:flex; align-items:center; gap:16px; padding:9px 0; {border}">'
            f'<span class="metric-num" style="font-size:19px; font-weight:700; color:{col}; '
            f'min-width:88px; flex-shrink:0;">{value}</span>'
            f'<span style="font-size:13px; color:{COLORS["text_dim"]}; line-height:1.45;">{text}</span>'
            f'</div>'
        )
    st.markdown(
        f'<div style="background:{COLORS["card"]}; border:0.5px solid {COLORS["border"]}; '
        f'border-radius:12px; padding:6px 18px;">{inner}</div>',
        unsafe_allow_html=True,
    )



def plotly_layout(height: int = 420, **overrides) -> dict:
    base = dict(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=COLORS["card"],
        font=dict(family="Plus Jakarta Sans, Noto Sans KR, sans-serif", color=COLORS["text"]),
        margin=dict(t=40, b=40, l=60, r=30),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    base.update(overrides)
    return base


# ─────────────────────────────────────────────────────────────
# plotly_chart 버전호환 래퍼
#   신버전 streamlit 은 width="stretch", 구버전은 use_container_width=True.
#   한 곳에서 흡수해 페이지 코드가 버전에 안 흔들리게.
