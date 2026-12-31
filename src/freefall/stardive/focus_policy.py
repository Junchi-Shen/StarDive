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
# "发消息给 林清河" or "Reply to Alice" never false-match).
_RECIPIENT_ZH_RE = re.compile(r"(?:收件人|抄送|密送|添加收件人|收件邮箱|邮箱地址|邮件地址|联系人(?:输入|框|栏|列表)?)")
_RECIPIENT_EN_RE = re.compile(
    r"(?:^\s*(?:to|cc|bcc)(?:\s*[:：]|(?:[_-]?|\s+)(?:field|address(?:field)?|recipients?|input|box))?\s*$|"
    r"^\s*recipients?[_-]?field\s*$|"
    r"\b(?:recipients?|add\s+recipients?|email\s+address(?:es)?|send\s+to\s+address)\b)",
    re.I,
)

# Explicit single-line subject / title fields.
_SUBJECT_RE = re.compile(
    r"(?:(?:邮件)?主题|标题|^\s*subject(?:\s*[:：]|(?:[_-]?|\s+)(?:line|field|input|box))?\s*$|"
    r"^\s*email[_-]?subject\s*$|\bemail\s+subject\b)",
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
_BODY_OR_SUBJECT_ONLY_GOAL_RE = re.compile(
    r"(?:主题|标题|正文|邮件内容|消息内容|祝词|祝福|写一[段篇封份]|"
    r"\b(?:subject|body|greeting|message\s+body|email\s+body)\b)",
    re.I,
)
_RECIPIENT_GOAL_CUE_RE = re.compile(
    r"(?:收件人|抄送|密送|联系人|发给|发送给|邮箱|地址|"
    r"\b(?:recipient|recipients|send\s+to|cc|bcc|email\s+address)\b)",
    re.I,
)
_BODY_ONLY_GOAL_RE = re.compile(
    r"(?:正文|邮件内容|消息内容|祝词|祝福|写一[段篇封份]|总结|周报|日报|"
    r"\b(?:body|greeting|summary|message\s+body|email\s+body)\b)",
    re.I,
)
_SUBJECT_GOAL_CUE_RE = re.compile(r"(?:主题|标题|\bsubject\b|\btitle\b)", re.I)

# Calendar / schedule / segmented date-time picker tasks (interaction semantics, never by app name).
_SCHEDULE_TIME_PICKER_GOAL_RE = re.compile(
    r"(?:日程|会议|预约|提醒|闹钟|日历|排期|复盘会|例会|周会|站会|"
    r"提前\s*\d+\s*(?:分钟|小时)|"
    r"(?:明天|后天|今天|下周[一二三四五六日天]?|\d+月\d+[日号])\s*(?:上午|下午|晚上|中午)?\s*\d{1,2}\s*(?:点|时|:|：)\s*(?:到|至|-|—)\s*\d{1,2}\s*(?:点|时)|"
    r"\b(?:calendar|schedule|meeting|event|appointment|reminder|alarm|date\s*picker|time\s*picker)\b)",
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
    - When `goal_text` explicitly targets subject/body/content without requesting a recipient
      (e.g. a follow-up turn "主题和正文都是新年快乐"), intercepts non-email text of any length.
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
    if goal_text and "@" not in cleaned:
        if _BODY_OR_SUBJECT_ONLY_GOAL_RE.search(goal_text) and not _RECIPIENT_GOAL_CUE_RE.search(goal_text):
            return True
    if prior_recipient_selected and "@" not in cleaned:
        if goal_text and _MULTI_RECIPIENT_GOAL_RE.search(goal_text):
            return False
        return True
    return False


def should_block_type_in_subject_field(
    text: str,
    *,
    goal_text: str = "",
) -> bool:
    """Decide whether a `type` command should be intercepted while focus is in a single-line subject field.

    Permits concise subject lines (even when a turn asks for both subject and body),
    while blocking clearly long multi-sentence body prose or body-only goals from corrupting
    the subject field.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    if len(cleaned) >= 60 and (_SENTENCE_PUNCT_RE.search(cleaned) or len(cleaned) >= 90):
        return True
    if goal_text and _BODY_ONLY_GOAL_RE.search(goal_text) and not _SUBJECT_GOAL_CUE_RE.search(goal_text):
        if len(cleaned) >= 12 or _SENTENCE_PUNCT_RE.search(cleaned):
            return True
    return False


def is_schedule_or_time_picker_goal(text: str | None) -> bool:
    """Return True when the goal involves scheduling an event, reminder, or setting a date/time picker."""
    from freefall.audio.utterance import clean_transcript

    cleaned = clean_transcript(text or "")
    if not cleaned:
        return False
    return bool(_SCHEDULE_TIME_PICKER_GOAL_RE.search(cleaned))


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


# ---------------------------------------------------------------------------
# Anti-mis-type & meta-complaint guards (content/interaction semantics only)
# ---------------------------------------------------------------------------

# Utterances that scold, insult, or report bugs about the assistant itself.
_USER_AI_COMPLAINT_RE = re.compile(
    r"(?:(?:你|这(?:个)?(?:软件|程序|助手|玩意|东西)?)(?:是什么|是不是|真是|太|好)?(?:智障|人工智障|白痴|傻逼|傻瓜|笨蛋|蠢货|废柴|垃圾|弱智|蠢死了|笨死了|瞎了)|"
    r"你有病吧|你傻吗|你蠢吗|什么破玩意|什么垃圾(?:软件|助手|东西)|真(?:是)?智障|人工智障|"
    r"你在(?:干什么|干嘛|搞什么|做什么|发什么疯|胡搞什么)|"
    r"(?:怎么|为什么|咋|居然|竟然|又)(?:自己)?(?:乱|胡乱|误)?(?:发消息|发出去|发送|发错|点错|打错|写错|输错|乱发|乱点|乱打|乱输)|"
    r"(?:^|[，,。！？\s])(?:别|不要|千万别|停下来别)?(?:乱发|胡乱发|误发|发错了|发送错了|点错了|打错了|写错了|输错了|发错人了)(?:[，,。！？!?\s]|$)|"
    r"(?:交互|命令|执行|发送)逻辑.{0,8}(?:bug|漏洞|偏差|问题|出错|失控)|"
    r"(?:程序|助手|系统).{0,6}(?:失控|乱发|自己发出去)|"
    r"把.{0,12}(?:吐槽|骂人|攻击性|不该输出).{0,8}发(?:了)?出去|"
    r"\b(?:what\s+is\s+wrong\s+with\s+you|are\s+you\s+(?:stupid|dumb|crazy|broken)|"
    r"why\s+did\s+you\s+(?:send|type|click)\s+(?:that|the\s+wrong)|stop\s+sending\s+random)\b)",
    re.I,
)

# Explicit delegation where the user intends to send/quote a message to someone else.
_EXPLICIT_DELEGATED_MESSAGE_RE = re.compile(
    r"(?:(?<!乱)(?<!误)(?<!错)(?<!别)(?<!不要)(?:帮我|替我|请)?(?:发给|发送给|回复(?:他|她|对方)|跟(?:他|她)说|告诉(?:他|她)|转告)|"
    r"(?:输入|打进|写进)(?:下面|以下|这句|这段)|"
    r"\b(?:reply\s+to\s+(?:him|her|them)|tell\s+(?:him|her|them)|send\s+(?:him|her|them)\s+['\"“]))",
    re.I,
)

# Mistake/complaint verb phrases stripped before checking for a positive replacement action.
_COMPLAINT_ERROR_PHRASE_RE = re.compile(
    r"(?:(?:怎么|为什么|咋|别|不要|千万别|居然|竟然|又)?(?:自己|自动)?(?:乱|胡乱|误)?(?:发送|发|点|打|写|输)(?:错|乱|出去了?)|"
    r"(?:别|不要|千万别|怎么|为什么).{0,6}(?:乱|胡乱)?(?:发送|发给|发消息|发出去|点击?|输入|操作)|"
    r"把.{0,12}(?:吐槽|骂人|攻击性|不该输出).{0,8}发(?:了)?出去)",
    re.I,
)

# Assistant status narration, apologies, or self-critiques that must NEVER be typed into external apps.
_AI_META_REPLY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:好的[，,。！\s]*)?(?:我)?(?:已经|已)(?:成功)?(?:将|把|帮您|帮你|为您|为你)"
        r".{0,28}(?:发送给|发给|发送到|填[写入]到|输入到|打开了|点击了|完成了|处理完成)"
    ),
    re.compile(
        r"^(?:我)?(?:已|已经)(?:成功)?(?:为您|为你|帮您|帮你)"
        r"(?:发送|提交|打开|完成|填入|整理好|处理好)"
    ),
    re.compile(
        r"^(?:已填入当前输入框|已生成正文（|检测到任务停滞|当前进度与笔记已保存|"
        r"当前处于只读模式|未通过本地安全确认|无法核实上一步是否生效|当前请求仅做说明或标注)"
    ),
    re.compile(
        r"^(?:非常|实在)?(?:抱歉|对不起|不好意思)[，,、\s]*(?:我)?(?:刚才|刚刚|未能|无法|没有找到|发错了|点错了|出错了|误发)"
    ),
    re.compile(
        r"(?:错误触发了.{0,12}(?:发送|执行)逻辑|失控的消息发送逻辑|"
        r"把不该输出的吐槽内容.{0,8}发了出去|交互逻辑本身就有.{0,6}bug|"
        r"程序自己失控乱发消息|命令执行的逻辑出了偏差|"
        r"任务运行过程中只要检测到鼠标移动就会直接被打断|"
        r"检测到任务停滞（|当前进度与笔记已保存，请指示下一步)"
    ),
    re.compile(
        r"^(?:I\s+have\s+(?:already\s+)?(?:sent|typed|opened|completed)\s+(?:the\s+)?(?:requested|summary|message)|"
        r"Sorry,\s+I\s+(?:accidentally|failed\s+to|could\s+not))",
        re.I,
    ),
)

# Read-only analysis / explanation / bug-review queries whose output belongs in the
# assistant card rather than auto-inserted into whatever chat/editor happens to be focused.
_ANALYSIS_OR_META_QUERY_RE = re.compile(
    r"(?:(?:深度|详细|全面|系统|仔细)?(?:分析|剖析|拆解|解读|解释|排查|诊断|评估|对比)|"
    r"为什么(?:会|刚才|刚刚)?(?:报错|出错|失败|乱发|发错|点错|打断|卡住|失控|停滞)|"
    r"(?:复盘|梳理|总结)一下.{0,12}(?:原因|问题|bug|报错|翻车|失控|故障)|"
    r"\b(?:analy[sz]e|analysis|explain|diagnose|debug|deep[- ]?dive|post[- ]?mortem|why\s+did)\b)",
    re.I,
)


def is_user_meta_complaint_to_ai(text: str | None) -> bool:
    """Return True when the user is scolding/insulting the assistant or complaining about an agent bug.

    Forces read-only handling so frustrated remarks directed at StarDive are never typed or sent
    into a focused external chat or editor, while preserving mid-task corrections that specify a
    replacement desktop action (e.g. "点错了，点右边那个") and explicit delegated quotes.
    """
    from freefall.audio.utterance import clean_transcript
    from freefall.stardive.intent import _NEGATED_OR_HOWTO, _WRITE_INTENT

    cleaned = clean_transcript(text or "")
    if not cleaned:
        return False
    if not _USER_AI_COMPLAINT_RE.search(cleaned):
        return False
    if _EXPLICIT_DELEGATED_MESSAGE_RE.search(cleaned):
        return False
    remaining = _COMPLAINT_ERROR_PHRASE_RE.sub(" ", cleaned)
    remaining, _ = _NEGATED_OR_HOWTO.subn(" ", remaining)
    if _WRITE_INTENT.search(remaining):
        return False
    return True


def looks_like_ai_meta_reply(text: str | None) -> bool:
    """Return True when `text` looks like an AI assistant status report, apology, or bug analysis.

    Such text belongs in StarDive's own answer card (`done`) and must never be typed into an
    external application's input field.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    return any(pat.search(cleaned) for pat in _AI_META_REPLY_PATTERNS)


def is_analysis_or_meta_query(text: str | None) -> bool:
    """Return True when a long-form query asks for explanation/analysis/debugging rather than a draft."""
    from freefall.audio.utterance import clean_transcript

    cleaned = clean_transcript(text or "")
    if not cleaned:
        return False
    return bool(_ANALYSIS_OR_META_QUERY_RE.search(cleaned))


# ---------------------------------------------------------------------------
# Dense-keypad / calculator computation semantics (cross-platform)
# ---------------------------------------------------------------------------

_CALC_COMPUTE_GOAL_RE = re.compile(
    r"(?:计算器|科学计算|根号|平方根|立方根|开方|开根号|三角函数|正弦|余弦|正切|对数|次方|幂运算|阶乘|"
    r"[√∛∜]|"
    r"\b(?:calculator|scientific\s+mode|sqrt|square\s+root|cube\s+root|factorial)\b)",
    re.I,
)
_CODE_OR_SHEET_CONTEXT_RE = re.compile(
    r"(?:python|javascript|typescript|terminal|shell|bash|zsh|excel|sheets|numbers|表格|公式|代码|脚本|终端|vscode|cursor)",
    re.I,
)
# Bare English math function names that trigger destructive single-letter hotkeys
# (e.g. s=sin, r=1/x, t=tan, c=cos, l=ln) when typed directly into desktop calculators.
_CALC_WORD_FUNC_RE = re.compile(
    r"(?:^|[^a-zA-Z])(?:sqrt|cbrt|sin|cos|tan|asin|acos|atan|sinh|cosh|tanh|log10|log2|log|ln|exp|abs|pow)(?:\s*\(|$|\s*\d)",
    re.I,
)


def is_calculator_compute_goal(text: str | None) -> bool:
    """Return True when the user requests desktop calculator / scientific math computation
    (excluding code editors, terminals, and spreadsheet formula tasks)."""
    from freefall.audio.utterance import clean_transcript

    cleaned = clean_transcript(text or "")
    if not cleaned:
        return False
    if _CODE_OR_SHEET_CONTEXT_RE.search(cleaned):
        return False
    return bool(_CALC_COMPUTE_GOAL_RE.search(cleaned))


def looks_like_calculator_word_function_type(text: str | None) -> bool:
    """Return True when `type` text contains alphabetic math function names (e.g. `sqrt(2)`)
    that desktop calculators interpret as individual single-letter scientific hotkeys."""
    cleaned = (text or "").strip()
    if not cleaned or cleaned.startswith("="):
        return False
    return bool(_CALC_WORD_FUNC_RE.search(cleaned))
