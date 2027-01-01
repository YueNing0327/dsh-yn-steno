"""Write-side anti-bloat guard for entity & event frontmatter fields (Guard #1).

Pure stdlib module with zero dependency on ``reme.direct`` or ``reme.core`` so
``WriteStep`` and ``FrontmatterUpdateStep`` remain safe in minimal environments
and free of circular imports. Kept 1:1 aligned with
``reme.direct._vendor.steno_direct.models``.
"""

from __future__ import annotations

import re
from typing import Any

MAX_ENTITIES_PER_NOTE = 5
MAX_ENTITY_LEN = 40
MAX_EV_LEN = 40

WRITE_GENERIC_ENTITY_BLOCKLIST: frozenset[str] = frozenset(
    {
        # Chinese generic nouns, work/chat fillers, and vague compounds
        "工作", "项目", "会议", "例会", "任务", "文件", "记录", "日程", "计划", "安排",
        "提醒", "待办", "事项", "方案", "报告", "总结", "备忘", "笔记", "文档", "资料",
        "信息", "数据", "内容", "细节", "问题", "情况", "状态", "进度", "结果", "原因",
        "方式", "方法", "办法", "建议", "意见", "决定", "想法", "目标", "需求", "要求",
        "偏好", "习惯", "规则", "约定", "联系", "沟通", "讨论", "聊天", "对话", "消息",
        "通知", "更新", "修改", "变更", "取消", "确认", "完成", "开始", "结束", "继续",
        "今天", "明天", "昨天", "后天", "前天", "最近", "目前", "现在", "以后", "之后",
        "之前", "本周", "下周", "上周", "本月", "下月", "今年", "明年", "去年", "每天",
        "每周", "每月", "时间", "日期", "地点", "位置", "东西", "事情", "地方", "时候",
        "自己", "我们", "你们", "他们", "大家", "用户", "助手", "系统", "团队", "公司",
        "部门", "同事", "朋友", "家人", "人员", "人物", "生活", "日常", "学习", "开发",
        "测试", "部署", "优化", "修复", "处理", "解决", "使用", "了解", "关注", "考虑",
        "选择", "推荐", "参加", "举行", "准备", "打算", "希望", "喜欢", "觉得", "知道",
        "看到", "想要", "告诉", "记得", "忘记", "听说", "好像", "感觉", "发现", "认为",
        "以为", "应该", "需要", "可以", "不能", "没有", "已经", "还是", "或者", "因为",
        "所以", "如果", "但是", "不过", "虽然", "而且", "然后", "其实", "可能", "大概",
        "刚才", "一直", "一起", "一下", "一点", "怎么", "什么", "为什么", "进行", "说话",
        "帮忙", "看看", "问问", "想想", "试试", "弄好", "搞定", "过来", "过去", "回来",
        "出去", "进去", "起来", "下来", "出来",
        "项目计划", "工作计划", "工作会议", "会议纪要", "日常工作", "工作安排", "任务清单",
        "待办事项", "个人偏好", "系统设置", "项目进度", "工作内容", "沟通记录", "会议记录",
        "个人习惯", "生活习惯", "日程安排", "时间安排", "后续计划", "下一步", "无新增",
        # English generic high-frequency nouns, verbs, and conversational fillers
        "project", "projects", "meeting", "meetings", "plan", "plans", "planning",
        "work", "works", "working", "worked", "task", "tasks", "todo", "todos",
        "item", "items", "file", "files", "doc", "docs", "document", "documents",
        "data", "info", "information", "list", "update", "updates", "updated",
        "change", "changes", "changed", "check", "checked", "reminder", "reminders",
        "schedule", "schedules", "event", "events", "appointment", "appointments",
        "note", "notes", "memo", "memos", "summary", "summaries", "report", "reports",
        "status", "detail", "details", "record", "records", "entry", "entries",
        "issue", "issues", "problem", "problems", "question", "questions",
        "idea", "ideas", "topic", "topics", "subject", "subjects", "thing", "things",
        "stuff", "matter", "matters", "time", "times", "date", "dates", "day", "days",
        "week", "weeks", "month", "months", "year", "years", "today", "tomorrow",
        "yesterday", "later", "soon", "now", "recent", "recently", "daily", "weekly",
        "monthly", "session", "sessions", "chat", "conversation", "conversations",
        "message", "messages", "user", "assistant", "system", "team", "group",
        "company", "office", "home", "life", "people", "person", "friend", "friends",
        "family", "colleague", "colleagues", "email", "call", "text", "page", "part",
        "step", "point", "place", "location", "code", "codes", "coding", "test",
        "testing", "review", "version", "order", "number", "name", "type", "level",
        "preference", "preferences", "habit", "habits", "rule", "rules",
        "decision", "decisions", "goal", "goals", "need", "needs", "needed",
        "want", "wants", "wanted", "help", "helped", "make", "made", "know", "knew",
        "think", "thought", "look", "looked", "talk", "talked", "tell", "told",
        "ask", "asked", "give", "gave", "take", "took", "come", "came", "going",
        "went", "done", "start", "started", "finish", "finished", "keep", "kept",
        "move", "moved", "try", "tried", "use", "used", "using", "read", "write",
        "wrote", "send", "sent", "still", "also", "just", "really", "actually",
        "maybe", "sure", "okay", "thanks", "please", "hello", "great", "good", "nice",
        "turn", "line", "general", "misc", "other", "none", "null", "unknown",
    }
)

_BARE_DATE_ENTITY_RE = re.compile(
    r"^(?:\d{4}[-/_]\d{1,2}(?:[-/_]\d{1,2})?|\d{1,2}[-/_]\d{1,2}|"
    r"\d{4}年(?:\d{1,2}月)?(?:\d{1,2}[日号]?)?|\d{1,2}月\d{1,2}[日号]?)$"
)
_ENTITY_STRIP_CHARS = " \t\r\n,.;:!?，。；：！？、\"'`()[]{}（）【】《》<>-_"
_MULTI_SPACE_RE = re.compile(r"\s+")
_EV_SEP_RE = re.compile(r"[\s\-/]+")


def _is_generic_entity_phrase(text: str) -> bool:
    low = text.casefold()
    if low in WRITE_GENERIC_ENTITY_BLOCKLIST:
        return True
    parts = [p for p in re.split(r"[\s_\-/]+", low) if p]
    if len(parts) >= 2 and all(p in WRITE_GENERIC_ENTITY_BLOCKLIST for p in parts):
        return True
    return False


def normalize_and_filter_entities(
    raw: Any,
    *,
    max_entities: int = MAX_ENTITIES_PER_NOTE,
    max_len: int = MAX_ENTITY_LEN,
    strict_type: bool = False,
) -> list[str]:
    """Deterministically clean, deduplicate, blocklist-filter, and cap per-note entities."""
    if raw is None:
        return []
    if strict_type:
        if type(raw) is not list:
            raise ValueError("entities/ent must be a JSON array of strings")
        candidates: list[Any] = raw
    else:
        if isinstance(raw, str):
            candidates = [part for part in re.split(r"[,;，；\n]+", raw) if part.strip()]
        elif isinstance(raw, (list, tuple, set)):
            candidates = list(raw)
        else:
            return []

    out: list[str] = []
    seen: set[str] = set()
    cap = max(0, int(max_entities))
    for item in candidates:
        if type(item) is not str:
            if strict_type:
                raise ValueError("each entity in ent/entities must be a string")
            continue
        if any(ord(ch) < 32 for ch in item):
            if strict_type:
                raise ValueError("entity must not contain control characters")
            continue
        cleaned = _MULTI_SPACE_RE.sub(" ", item).strip(_ENTITY_STRIP_CHARS)
        if not cleaned or len(cleaned) < 2 or len(cleaned) > max_len:
            continue
        if not any(ch.isalnum() for ch in cleaned):
            continue
        if cleaned.isascii() and cleaned.isdigit() and len(cleaned) <= 4:
            continue
        if _BARE_DATE_ENTITY_RE.match(cleaned):
            continue
        if _is_generic_entity_phrase(cleaned):
            continue
        key = cleaned.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(cleaned)
        if len(out) >= cap:
            break
    return out


def normalize_event_key(
    raw: Any,
    *,
    max_len: int = MAX_EV_LEN,
    strict_type: bool = False,
) -> str | None:
    """Normalize an optional canonical event key (``ev``), rejecting generic hub words."""
    if raw is None:
        return None
    if type(raw) is not str:
        if strict_type:
            raise ValueError("ev must be a string or null")
        return None
    if any(ord(ch) < 32 for ch in raw):
        if strict_type:
            raise ValueError("ev must not contain control characters")
        return None
    raw_stripped = raw.strip()
    if _BARE_DATE_ENTITY_RE.match(raw_stripped):
        return None
    norm = _EV_SEP_RE.sub("_", raw_stripped).strip("_").lower()
    if not norm or len(norm) < 2 or len(norm) > max_len:
        return None
    if not any(ch.isalnum() for ch in norm):
        return None
    if norm.isascii() and norm.isdigit():
        return None
    if _BARE_DATE_ENTITY_RE.match(norm):
        return None
    if _is_generic_entity_phrase(norm):
        return None
    return norm
