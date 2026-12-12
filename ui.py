"""HTML building blocks. All text from the data is escaped before it reaches the page."""
from html import escape

import pandas as pd

MEDAL_CLASS = {"Gold": "gold", "Silver": "silver", "Bronze": "bronze"}
MEDAL_ICON = {"Gold": "🥇", "Silver": "🥈", "Bronze": "🥉"}


def hero(title: str, subtitle: str, eyebrow: str) -> str:
    return (f'<div class="hero"><div class="snow"></div><div class="hero-content">'
            f'<div class="eyebrow">{escape(eyebrow)}</div><div class="hero-title">{escape(title)}</div>'
            f'<div class="hero-sub">{escape(subtitle)}</div></div></div>')


def page_title(text: str, subtitle: str = "") -> str:
    sub = f'<div class="page-sub">{escape(subtitle)}</div>' if subtitle else ""
    return f'<div class="page-head"><h2 class="page-title">{escape(text)}</h2>{sub}</div>'


def section_title(text: str, count=None) -> str:
    badge = f'<span class="count">{escape(str(count))}</span>' if count is not None else ""
    return f'<h3 class="section-title">{escape(text)}{badge}</h3>'


def kpi(value, label: str, icon: str) -> str:
    return (f'<div class="kpi"><span class="kpi-icon">{icon}</span><div><div class="kpi-value">{escape(str(value))}</div>'
            f'<div class="kpi-label">{escape(label)}</div></div></div>')


def kpi_row(*items: str) -> str:
    return '<div class="kpis">' + "".join(items) + "</div>"


def chip(text: str, kind: str = "") -> str:
    return f'<span class="chip {kind}">{escape(text)}</span>'


def medal_chip(medal: str, count: int | None = None) -> str:
    label = medal if count is None else f"{count} × {medal}"
    return f'<span class="chip {MEDAL_CLASS[medal]}">{MEDAL_ICON[medal]} {escape(label)}</span>'


def medal_table(table: pd.DataFrame, highlight: str | None = None) -> str:
    top = max(int(table["Total"].max()), 1)
    rows = []
    for r in table.itertuples(index=False):
        cls = f"top{r.Rank}" if r.Rank <= 3 else ""
        if highlight and r.team == highlight:
            cls += " me"
        bar = f'<div class="tbar"><div style="width:{r.Total * 100 // top}%"></div></div>'
        rows.append(
            f'<tr class="{cls}"><td class="rank">{r.Rank}</td><td class="tname">{escape(r.team)}{bar}</td>'
            f'<td class="num gold">{r.Gold}</td><td class="num silver">{r.Silver}</td><td class="num bronze">{r.Bronze}</td>'
            f'<td class="num total">{r.Total}</td></tr>')
    head = '<tr><th>#</th><th>Team</th><th class="num">🥇</th><th class="num">🥈</th><th class="num">🥉</th><th class="num">Total</th></tr>'
    return f'<table class="mtable"><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table>'


def initials(name: str) -> str:
    parts = [p for p in name.split() if p]
    return escape("".join(p[0] for p in parts[:2]).upper() or "?")


def athlete_card(name: str, team: str, sports: str, medals: int, best: str) -> str:
    multi = chip("Multi-medallist", "ice") if medals > 1 else ""
    count = medal_chip(best) if medals == 1 else medal_chip(best, medals)
    return (f'<div class="acard {MEDAL_CLASS[best]}"><div class="avatar {MEDAL_CLASS[best]}">{initials(name)}</div>'
            f'<div class="ainfo"><div class="aname" title="{escape(name, quote=True)}">{escape(name)}</div>'
            f'<div class="ameta">{escape(team)} · {escape(sports)}</div><div class="chips">{count}{multi}</div></div></div>')


def podium(rows: pd.DataFrame) -> str:
    cols = []
    for r in rows.itertuples(index=False):
        names = list(r.athlete)
        shown = ", ".join(escape(n) for n in names[:3]) + (f" +{len(names) - 3} more" if len(names) > 3 else "")
        kind = f'Team · {len(names)} athletes' if len(names) > 1 else "Individual"
        cols.append(f'<div class="pod {MEDAL_CLASS[r.medal]}"><div class="pod-icon">{MEDAL_ICON[r.medal]}</div>'
                    f'<div class="pod-medal">{escape(r.medal)}</div><div class="pod-team">{escape(r.team)}</div>'
                    f'<div class="pod-names">{shown}</div><div class="pod-kind">{kind}</div></div>')
    return '<div class="podium">' + "".join(cols) + "</div>"


def empty(message: str) -> str:
    return f'<div class="empty">{escape(message)}</div>'


def highlight(icon: str, label: str, value: str, detail: str) -> str:
    return (f'<div class="hl"><span class="hl-icon">{icon}</span><div><div class="hl-label">{escape(label)}</div>'
            f'<div class="hl-value">{escape(value)}</div></div><div class="hl-detail">{escape(detail)}</div></div>')
