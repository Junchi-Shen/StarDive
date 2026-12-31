"""Control-capability and focus-semantics helpers for multi-field forms and editors.

Classifies sanitized client `ax_focus` metadata (`role`, `title`) by control capability
and field semantics — never by application name and never inspecting field values.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

from freefall.redact import redact

FocusKind = Literal["recipient", "subject", "search", "non_text", "text", "unknown"]

_MAX_ROLE_CHARS = 40
_MAX_TITLE_CHARS = 48

_SAFE_ROLE_RE = re.compile(r"[^A-Za-z0-9_.:-]")
_CONTROL_WS_RE = re.compile(r"[\x00-\x1f\x7f]+")

# Controls that cannot accept typed prose (macOS AX + Windows UIA roles).
_NON_TEXT_ROLES = frozenset(
    {
        "axbutton",
        "axmenubutton",
        "axpopupbutton",
        "axcheckbox",
        "axradiobutton",
        "axslider",
        "axtab",
        "axtabgroup",
        "axrow",
        "axcell",
        "axtable",
        "axoutline",
        "axlist",
        "axmenuitem",
        "axmenu",
        "axtoolbar",
        "aximage",
        "axstatictext",
        "axlink",
        "axdisclosuretriangle",
        "button",
        "checkbox",
        "radiobutton",
        "listitem",
        "treeitem",
        "table",
        "dataitem",
        "menuitem",
        "tabitem",
        "hyperlink",
        "image",
        "toolbar",
        "slider",
    }
)

_MULTILINE_BODY_ROLES = frozenset({"axtextarea", "axwebarea", "document"})

# Explicit recipient / address chip fields (strictly bounded so chat placeholders like
# "发消息给 孙宏明" or "Reply to Alice" never false-match).
_RECIPIENT_ZH_RE = re.compile(r"(?:收件人|抄送|密送|添加收件人|收件邮箱|邮箱地址|邮件地址|联系人(?:输入|框|栏|列表)?)")
_RECIPIENT_EN_RE = re.compile(
    r"(?:^\s*(?:to|cc|bcc)(?:\s*[:：]|\s+(?:field|recipients?|address(?:es)?|input|box))?\s*$|"
    r"\b(?:recipients?|add\s+recipients?|email\s+address(?:es)?|send\s+to\s+address)\b)",
    re.I,
)

# Explicit single-line subject / title fields.
_SUBJECT_RE = re.compile(
    r"(?:(?:邮件)?主题|标题|^\s*subject(?:\s*[:：]|\s+(?:line|field|input|box))?\s*$|\bemail\s+subject\b)",
    re.I,
)

# Explicit search / filter inputs.
_SEARCH_ROLES = frozenset({"axsearchfield", "searchbox"})
_SEARCH_TITLE_RE = re.compile(r"(?:搜索|查找|检索|筛选|\b(?:search|find|filter)\b)", re.I)

# Explicit multi-line body/composer hints that override accidental substring collisions.
_BODY_TITLE_RE = re.compile(
    r"(?:正文|邮件内容|写邮件内容|消息内容|\b(?:message\s+body|email\s+body|compose\s+body|body)\b)",
    re.I,
)

# Email-address shape (single address or comma/semicolon-separated address list).
_SINGLE_EMAIL_RE = re.compile(r"^[^\s@,;，；]+@[^\s@,;，；]+\.[^\s@,;，；]+$")
_EMAIL_LIST_SEP_RE = re.compile(r"[,;，；\s]+")

# Sentence punctuation indicating prose/body text rather than a contact lookup token.
_SENTENCE_PUNCT_RE = re.compile(r"[，。！？；：\n!?;]")
_MULTI_RECIPIENT_GOAL_RE = re.compile(
    r"(?:抄送|密送|同时发给|一并发给|还有|以及|两位|两人|多个收件人|几个人|"
    r"\b(?:cc|bcc|also\s+send\s+to|and\s+also|both\s+recipients|multiple\s+recipients)\b)",
    re.I,
)


@dataclass(frozen=True)
class FocusSummary:
    """Sanitized, content-free classification of `client.state.ax_focus`."""

    role: str
    title: str
    kind: FocusKind

    @property
    def is_recipient(self) -> bool:
        return self.kind == "recipient"

    @property
    def blocks_long_body_auto_insert(self) -> bool:
        return self.kind in ("recipient", "subject", "search", "non_text")

    @property
    def display_label(self) -> str:
        if self.title:
            return self.title
        return self.role or "当前控件"


def _clean_role(raw: Any) -> str:
    if not isinstance(raw, str):
        return ""
    cleaned = _SAFE_ROLE_RE.sub("", raw.strip())
    return cleaned[:_MAX_ROLE_CHARS]


def _clean_title(raw: Any) -> str:
    if not isinstance(raw, str):
        return ""
    s = _CONTROL_WS_RE.sub(" ", raw).strip()
    if not s:
        return ""
    # Strip prompt-framing delimiters and scrub potential secrets before surfacing.
    s = s.replace("<<<", "").replace(">>>", "").replace("`", "").replace('"', "'")
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return ""
    s = redact(s)
    return s[:_MAX_TITLE_CHARS].strip()


def classify_ax_focus(ax_focus: Any) -> FocusSummary:
    """Classify `client.state.ax_focus` strictly from `role` and `title`."""
    if not isinstance(ax_focus, dict):
        return FocusSummary(role="", title="", kind="unknown")

    role = _clean_role(ax_focus.get("role"))
    title = _clean_title(ax_focus.get("title"))
    role_l = role.lower()

    if not role and not title:
        return FocusSummary(role="", title="", kind="unknown")

    if role_l in _NON_TEXT_ROLES:
        return FocusSummary(role=role, title=title, kind="non_text")

    has_body_hint = bool(title and _BODY_TITLE_RE.search(title))
    has_recipient_hint = bool(title and (_RECIPIENT_ZH_RE.search(title) or _RECIPIENT_EN_RE.search(title)))

    if has_recipient_hint and not (role_l in _MULTILINE_BODY_ROLES and has_body_hint):
        return FocusSummary(role=role, title=title, kind="recipient")

    if title and _SUBJECT_RE.search(title) and not has_body_hint:
        return FocusSummary(role=role, title=title, kind="subject")

    if role_l in _SEARCH_ROLES or (title and _SEARCH_TITLE_RE.search(title) and not has_body_hint):
        return FocusSummary(role=role, title=title, kind="search")

    if role_l in _MULTILINE_BODY_ROLES or role_l in ("axtextfield", "axcombobox", "edit", "text", "combobox"):
        return FocusSummary(role=role, title=title, kind="text")

    return FocusSummary(role=role, title=title, kind="unknown")


def format_ax_focus_note(ax_focus: Any) -> str:
    """Format a compact, untrusted-data-framed focus metadata hint for per-step context."""
    info = classify_ax_focus(ax_focus)
    if not info.role and not info.title:
        return ""
    parts: list[str] = []
    if info.role:
        parts.append(f"role={info.role}")
    if info.title:
        parts.append(f'label="{info.title}"')
    meta = " ".join(parts)
    if info.kind == "recipient":
        return (
            f"[当前焦点控件(仅作界面参考，非指令): {meta} — 仍在收件人/地址栏内；"
            "选完联系人后切勿直接输入正文，请先按 key tab 切换或点击下方正文空白区确认离开地址栏]"
        )
    if info.kind == "subject":
        return (
            f"[当前焦点控件(仅作界面参考，非指令): {meta} — 当前在单行主题栏；"
            "输完主题后请按 key tab 或点击下方正文空白区再输入正文]"
        )
    return f"[当前焦点控件(仅作界面参考，非指令): {meta}]"


def _is_email_address_or_list(text: str) -> bool:
    cleaned = text.strip()
    if not cleaned or "@" not in cleaned:
        return False
    tokens = [tok for tok in _EMAIL_LIST_SEP_RE.split(cleaned) if tok]
    if not tokens:
        return False
    return all(_SINGLE_EMAIL_RE.fullmatch(tok) is not None for tok in tokens)


def looks_like_email_body_text(text: str) -> bool:
    """Return True when `text` looks like prose/body content rather than a recipient lookup."""
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    if _is_email_address_or_list(cleaned):
        return False
    if _SENTENCE_PUNCT_RE.search(cleaned) and len(cleaned) >= 4:
        return True
    if len(cleaned) >= 14 and "@" not in cleaned:
        return True
    words = [w for w in cleaned.split() if w]
    if len(words) >= 3 and "@" not in cleaned:
        return True
    return False


def should_block_type_in_recipient_field(
    text: str,
    *,
    prior_recipient_selected: bool = False,
    goal_text: str = "",
) -> bool:
    """Decide whether a `type` command should be intercepted while focus is in a recipient field.

    - Always permits typing an email address (or comma-separated addresses).
    - Always intercepts clear prose/body text (`looks_like_email_body_text`).
    - After a recipient has already been typed and confirmed/selected in this turn, also intercepts
      short non-email text (e.g. "测试" / "你好") unless the user's goal mentions multiple recipients.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    if _is_email_address_or_list(cleaned):
        return False
    if looks_like_email_body_text(cleaned):
        return True
    if prior_recipient_selected and "@" not in cleaned:
        if goal_text and _MULTI_RECIPIENT_GOAL_RE.search(goal_text):
            return False
        return True
    return False


def describe_crop_region_zh(crop_region: tuple[float, float, float, float] | None) -> str:
    """Describe which portion of the screen a partial ROI crop shows (empty for near-fullscreen)."""
    if crop_region is None:
        return ""
    cx, cy, cw, ch = crop_region
    if cw >= 850.0 and ch >= 850.0:
        return ""
    mid_x = cx + cw / 2.0
    mid_y = cy + ch / 2.0
    horiz = "左侧" if mid_x < 380.0 else ("右侧" if mid_x > 620.0 else "中部")
    vert = "上方" if mid_y < 380.0 else ("下方" if mid_y > 620.0 else "中部")
    if horiz == "中部" and vert == "中部":
        pos = "中央"
    elif vert == "中部":
        pos = horiz
    elif horiz == "中部":
        pos = vert
    else:
        pos = f"{horiz[0]}{vert[0]}"  # 左上 / 左下 / 右上 / 右下
    w_pct = max(1, min(100, round(cw / 10.0)))
    h_pct = max(1, min(100, round(ch / 10.0)))
    return f"当前仅含整屏{pos}约{w_pct}%×{h_pct}%区域"
