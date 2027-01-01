"""终端图形界面（TUI）：基于 Python 标准库 curses 的全屏热座对战界面。

用法:
    python3 -m engine.tui --players 2 [--seed 42]
    python3 -m engine.tui --solo
"""
from __future__ import annotations

from . import seasons

import argparse
import curses
import random

from .assets import get_assets
from .engine import Game
from .ui import BaseUI


class _BufferUI(BaseUI):
    """把引擎日志收进内存，由 TUI 渲染。"""

    def __init__(self, rng: random.Random | None = None):
        self.rng = rng or random.Random()
        self.log: list[str] = []

    def say(self, text: str = "") -> None:
        for line in str(text).splitlines() or [""]:
            self.log.append(line)
        if len(self.log) > 500:
            self.log = self.log[-500:]

    def ask(self, options, prompt="请选择", allow_cancel=False):
        return 0 if options else None

    def ask_targets(self, names, count, prompt="选择目标"):
        if not names:
            return []
        idx = list(range(len(names)))
        self.rng.shuffle(idx)
        return idx[:min(count, len(names))]

    def ask_cards(self, labels, count, prompt="选择手牌"):
        if not labels or count <= 0:
            return []
        idx = list(range(len(labels)))
        self.rng.shuffle(idx)
        return idx[:min(count, len(labels))]


def _put(win, y, x, text, attr=0):
    h, w = win.getmaxyx()
    if y < 0 or y >= h or x >= w:
        return
    try:
        win.addnstr(y, x, text, max(0, w - x - 1), attr)
    except curses.error:
        pass



def _ask_energy_tui(stdscr, game, ui, team) -> int:
    """S-1「赌命」：手动选择本次行动投入几个奇异能量（本行动 +1，上限=持有+1）。"""
    avail = team.strange_energy + seasons.GAMBLE_ENERGY_PER_ACTION
    if avail <= 0:
        return 0
    _draw(stdscr, game, ui, team, f"🎲 投入几个奇异能量？0-{avail}（持有 {team.strange_energy}，本行动+1；k={team.gamble_k:.2f}；回车=0）")
    raw = _prompt(stdscr, "奇异能量> ").strip()
    if raw.isdigit() and 0 <= int(raw) <= avail:
        return int(raw)
    return 0


def _draw(stdscr, game: Game, ui: _BufferUI, team, msg: str) -> None:
    stdscr.erase()
    h, w = stdscr.getmaxyx()
    title = " ✦ 星穹牌局 TUI · SKL-32 v2 ✦ "
    _put(stdscr, 0, 0, title.center(w, "═"), curses.A_BOLD)
    y = 1
    for t in game.teams:
        mark = "▶ " if t is team else "  "
        line = f"{mark}{t.name:<8} 手牌{len(t.hand):>2}/{t.hand_limit} 护盾{t.shield_total():>2} 速度{t.speed():>2} 行动值{t.av:5.1f} 战绩点{t.sp}"
        if t.effects:
            effs = [], []
            names = []
            for e in t.effects[:8]:
                meta = game.assets.effect_by_key[e.key]
                names.append(f"{meta['name']}{e.data}")
            line += "  效果:" + ",".join(names)
        if not t.alive:
            line += "  [阵亡]"
        _put(stdscr, y, 1, line, curses.A_BOLD if t is team else 0)
        y += 1
    y += 1
    _put(stdscr, y, 1, f"── {team.name} 的手牌（{len(team.hand)} 张，上限 {team.hand_limit}，战绩点 {team.sp}，本回合普攻 {min(team.turn_basics, 1)}/1，奇异能量 {team.strange_energy}，k={team.gamble_k:.2f}）──", curses.A_BOLD)
    y += 1
    log_top = h - 10
    max_hand_rows = max(1, log_top - y)
    for i, c in enumerate(team.hand[:max_hand_rows]):
        energy = f" 能量{c.energy:.0f}/{game.energy_cap(c)}" if c.energy > 0 else ""
        extra = f" 额外普攻×{c.extra_basic}" if c.extra_basic > 0 else ""
        _put(stdscr, y, 2, f"[{i + 1:>2}] {c.name:<12} {c.elem}/{c.path} {c.stars}★{energy}{extra}")
        y += 1
    if len(team.hand) > max_hand_rows:
        _put(stdscr, y, 2, f"… 还有 {len(team.hand) - max_hand_rows} 张（输入 h 查看完整列表/状态）")
    # 日志区
    sep = h - 10
    _put(stdscr, sep, 0, "─" * (w - 1))
    log_lines = ui.log[-9:]
    for i, ln in enumerate(log_lines):
        _put(stdscr, sep + 1 + i, 1, ln)
    _put(stdscr, h - 2, 0, "─" * (w - 1))
    _put(stdscr, h - 1, 0, msg[: w - 2], curses.A_BOLD)
    stdscr.refresh()


def _prompt(stdscr, text: str) -> str:
    h, w = stdscr.getmaxyx()
    _put(stdscr, h - 1, 0, " " * (w - 1))
    _put(stdscr, h - 1, 0, text, curses.A_BOLD)
    curses.echo()
    curses.curs_set(1)
    try:
        raw = stdscr.getstr(h - 1, min(len(text), w - 2), 60).decode("utf-8", "ignore")
    except curses.error:
        raw = ""
    finally:
        curses.noecho()
        try:
            curses.curs_set(0)
        except curses.error:
            pass
    return raw.strip()


def _card_info_lines(game: Game, team, c) -> list[str]:
    kit = game.assets.kit(c.key)
    out = [f"{c.name}（{c.elem}/{c.path} {c.stars}★ 速度 {c.speed()}）"]
    basic = game.basic_option(team, c)
    if basic:
        out.append(f" 普攻 {basic.get('name', '普攻')}：{basic.get('desc', '')}")
    for name, sd in kit.get("skills", {}).items():
        if sd.get("kind") in ("skill", "enhanced_skill"):
            out.append(f" 战绩[{name}] {sd.get('name')}：{sd.get('desc', '')}")
    usd = kit.get("skills", {}).get("ult")
    if usd:
        out.append(f" 终结技 {usd.get('name')}：{usd.get('desc', '')}")
    return out


def _turn_loop(stdscr, game: Game, ui: _BufferUI, team) -> None:
    msg = "指令：a/s/u <编号> 用普攻/战绩/终结技 · i <编号> 详情 · e 结束回合 · p 全场状态 · h 重绘 · peek 偷看(狼尊E4)"
    while not game.game_over and team.alive:
        _draw(stdscr, game, ui, team, msg)
        raw = _prompt(stdscr, "> ")
        if raw in ("e", "end", "q"):
            break
        if raw in ("h", ""):
            msg = "已刷新"
            continue
        if raw == "p":
            msg = " | ".join(f"{t.name}:手牌{len(t.hand)} 护盾{t.shield_total()} 战绩点{t.sp} 速度{t.speed()}" for t in game.teams)
            _draw(stdscr, game, ui, team, msg)
            _prompt(stdscr, "（回车返回）")
            msg = "继续"
            continue
        if raw == "peek":
            if team.has_effect("FORM") and game._form_tier(team) >= 4:
                msg = " | ".join(f"{t.name}:{','.join(c.name for c in t.hand)}" for t in game.alive_enemies(team))
            else:
                msg = "只有完全体 E≥4 的狼尊才能查看敌方手牌"
            continue
        parts = raw.split()
        cmd = parts[0].lower()
        if cmd in ("i", "a", "s", "u"):
            if len(parts) < 2 or not parts[1].isdigit() or not (1 <= int(parts[1]) <= len(team.hand)):
                msg = f"用法：{cmd} <手牌编号 1-{len(team.hand)}>"
                continue
            card = team.hand[int(parts[1]) - 1]
            if cmd == "i":
                lines = _card_info_lines(game, team, card)
                for ln in lines:
                    ui.log.append("  " + ln)
                msg = "已显示详情（见日志区）"
            elif cmd == "a":
                _u = _ask_energy_tui(stdscr, game, ui, team)
                msg = "普攻成功" if game.do_basic(team, card, use_energy=_u) else "无法普攻（本回合全队仅 1 次；或该角色已行动/被封锁）"
            elif cmd == "s":
                opts = game.skill_options(team, card)
                if not opts:
                    msg = "没有可用战绩"
                    continue
                chosen = opts[0][0]
                if len(opts) > 1:
                    _draw(stdscr, game, ui, team, "选择：" + " / ".join(f"{i + 1}.{sd.get('name')}" for i, (n, sd) in enumerate(opts)))
                    sel = _prompt(stdscr, "战绩编号> ")
                    if sel.isdigit() and 1 <= int(sel) <= len(opts):
                        chosen = opts[int(sel) - 1][0]
                _u = _ask_energy_tui(stdscr, game, ui, team)
                msg = "战绩施放成功" if game.do_skill(team, card, chosen, use_energy=_u) else "战绩施放失败（战绩点/条件不足）"
            else:
                _u = _ask_energy_tui(stdscr, game, ui, team)
                msg = "终结技释放！" if game.do_ult(team, card, use_energy=_u) else "终结技尚未就绪"
            continue
        msg = "未知指令，可用：a/s/u/i/e/p/h/peek"


def _main(stdscr, names: list[str], solo: bool, seed: int | None, ai_specs: list[str] | None = None) -> None:
    curses.curs_set(0)
    rng = random.Random(seed)
    ui = _BufferUI(rng)
    if solo:
        game = Game(assets=get_assets(), ui=ui, rng=rng, enemy_count=3, human_tids=[0], player_name=names[0] if names else "你")
    else:
        ai_specs = list(ai_specs or [])
        names = [n.strip() for n in (names or [])]
        n = max(len(names), 1 + len(ai_specs), 2)
        n = min(n, 6)
        names += [""] * (n - len(names))
        ai_map: dict[int, str] = {}
        for i, sp in enumerate(ai_specs):
            if sp and sp.strip().lower() != "human":
                ai_map[i + 1] = sp.strip()
        game = Game(assets=get_assets(), ui=ui, rng=rng, enemy_count=n - 1,
                    human_tids=[], player_name=names[0] or "你")
        human_tids: list[int] = []
        from ai.registry import ai_label, make_agent_from_spec
        for i in range(n):
            t = game.teams[i]
            if i in ai_map:
                t.name = names[i] or f"AI·{ai_label(ai_map[i])}"
                game.controllers[t.tid] = make_agent_from_spec(ai_map[i], seed=(seed or 0) * 17 + i + 1)
            else:
                t.name = names[i] or ("你" if i == 0 else f"玩家{i + 1}")
                human_tids.append(t.tid)
        game.human_tids = set(human_tids)
    while not game.game_over:
        team, is_extra = game._next_actor()
        if not team.alive:
            continue
        game.current_team = team
        for t in game.teams:
            t.is_player = t is team and t.tid in game.human_tids
        team.turn_index += 1
        prev_damage = team.turn_damage
        team.turn_damage = 0
        team.turn_skills = 0
        team.turn_basics = 0
        team.stolen_this_turn = []
        for c in list(team.hand):
            c.basic_used = 0
            c.skill_used = 0
            for k in list(c.cooldowns.keys()):
                c.cooldowns[k] = max(0, c.cooldowns[k] - 1)
        ui.say(f"\n{'=' * 20} {team.name} 的回合（速度 {team.speed()}，行动值 {team.av:.1f}）{'=' * 20}")
        game._tick_turn_start_effects(team)
        if not team.alive or game.game_over:
            continue
        game.trigger_passives(team, "turn_start", inputs_extra={"TURN_DAMAGE": prev_damage})
        game._auto_skills(team)
        if not game.game_over and team.alive:
            if team.tid in game.human_tids:
                _turn_loop(stdscr, game, ui, team)
            elif team.tid in game.controllers:
                _draw(stdscr, game, ui, team, f"🤖 {team.name} 思考中…")
                stdscr.refresh()
                game.controllers[team.tid](game, team)
                if not game.game_over:
                    _draw(stdscr, game, ui, team, f"🤖 {team.name} 行动完毕，按任意键继续")
                    stdscr.refresh()
                    stdscr.getch()
        if game.game_over:
            break
        if team.alive:
            game.end_turn(team, is_extra=is_extra)
    # 结算
    stdscr.erase()
    msg = f"🏆 {game.winner.name} 获胜！" if game.winner else "对局结束（平局）"
    _put(stdscr, 1, 1, msg, curses.A_BOLD)
    _put(stdscr, 3, 1, "按任意键退出")
    stdscr.refresh()
    stdscr.getch()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="星穹牌局 TUI（curses 热座 / 可选 AI 对手）")
    ap.add_argument("--players", "-p", type=int, default=2, help="总队伍数（2-6）")
    ap.add_argument("--names", nargs="*", help="各队名字")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--solo", action="store_true", help="单人对练（其他队伍不行动）")
    ap.add_argument("--ai", default=None,
                    help="可选：给 2 号位起的队伍指定 AI，逗号分隔，如 --ai weak 或 --ai greedy,strong 或 --ai nn")
    args = ap.parse_args(argv)
    if args.solo:
        curses.wrapper(_main, args.names or ["你"], True, args.seed)
        return 0
    ai_specs = [x.strip() for x in (args.ai or "").split(",") if x.strip()]
    n = max(args.players, 1 + len(ai_specs), 2)
    n = min(n, 6)
    names = [nm.strip() for nm in (args.names or [])][:n]
    names += [""] * (n - len(names))
    from ai.registry import ai_label
    for i in range(n):
        if not names[i]:
            if i == 0:
                names[i] = "你" if ai_specs else f"玩家{i + 1}"
            elif i - 1 < len(ai_specs) and ai_specs[i - 1].lower() != "human":
                names[i] = f"AI·{ai_label(ai_specs[i - 1])}"
            else:
                names[i] = f"玩家{i + 1}"
    curses.wrapper(_main, names, False, args.seed, ai_specs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())