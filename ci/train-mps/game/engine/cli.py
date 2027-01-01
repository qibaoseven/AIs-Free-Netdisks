"""命令行界面（CLI）：单人成队 / 多人热座一人一队。

用法:
    python3 -m engine.cli                      # 交互式菜单
    python3 -m engine.cli --players 3 --seed 42
    python3 -m engine.cli --solo              # 单人对练（其他队伍不行动，只用于熟悉卡牌）
    python3 -m engine.cli --ai greedy         # 人机对战：你 vs 贪心 AI（random/weak/greedy/strong/nn）
    python3 -m engine.cli --ai strong,nn      # 你 vs 强 AI + 神经网络 AI
"""
from __future__ import annotations

from . import seasons

import argparse
import sys

from .assets import get_assets
from .engine import Game
from .ui import ConsoleUI


# ----------------------------------------------------------------------
# 回合内操作
# ----------------------------------------------------------------------

def _ask_use_energy(team) -> int:
    """S-1「赌命」：手动选择本次行动投入几个奇异能量（本行动先 +1，所以上限 = 持有 + 1）。"""
    avail = team.strange_energy + seasons.GAMBLE_ENERGY_PER_ACTION
    if avail <= 0:
        return 0
    while True:
        try:
            raw = input(f"  🎲 投入几个奇异能量？0-{avail}（持有 {team.strange_energy}，本行动+1；k={team.gamble_k:.2f}；回车=0）> ").strip()
        except (EOFError, KeyboardInterrupt):
            return 0
        if raw == "":
            return 0
        if raw.isdigit() and 0 <= int(raw) <= avail:
            return int(raw)
        print(f"  请输入 0-{avail} 的整数")


def _show_status(game: Game, team) -> None:
    print("\n" + "─" * 62)
    for line in game.status_lines(team):
        print(line)
    print(f"  ── {team.name} 的手牌（{len(team.hand)}/{team.hand_limit}，战绩点 {team.sp}，本回合普攻 {min(team.turn_basics, 1)}/1，奇异能量 {team.strange_energy}，k={team.gamble_k:.2f}）──")
    for i, c in enumerate(team.hand, 1):
        tags = []
        if c.energy > 0:
            tags.append(f"能量{c.energy:.0f}/{game.energy_cap(c)}")
        if c.extra_basic > 0:
            tags.append(f"额外普攻×{c.extra_basic}")
        if team.has_effect("FORM") and c.key == "silverwolf999":
            tags.append(f"完全体E{game._form_tier(team)}")
        print(f"  [{i:>2}] {c.name:<10} {c.elem}/{c.path} {c.stars}★  " + " ".join(tags))
    enemies = game.alive_enemies(team)
    print("  ── 其他队伍 ──")
    for t in enemies:
        print(f"      {t.name:<8} 手牌 {len(t.hand):>2} 护盾 {t.shield_total():>2} 行动值 {t.av:6.1f} 速度 {t.speed()}")


def _show_card_info(game: Game, team, idx: int) -> None:
    c = team.hand[idx]
    kit = game.assets.kit(c.key)
    print(f"\n── {c.name}（{c.elem}/{c.path} {c.stars}★ 速度 {c.speed()} 能量 {c.energy:.0f}/{game.energy_cap(c)}）──")
    basic = game.basic_option(team, c)
    if basic:
        print(f"  普攻  {basic.get('name', '普攻')}：{basic.get('desc', '')}")
    for name, sd in kit.get("skills", {}).items():
        if sd.get("kind") in ("skill", "enhanced_skill"):
            cost = sd.get("sp_cost", 1)
            print(f"  战绩  [{name}] {sd.get('name')}（耗点{cost}，充能+{sd.get('energy', 0)}%）：{sd.get('desc', '')}")
    usd = kit.get("skills", {}).get("ult")
    if usd:
        print(f"  终结技 {usd.get('name')}（需 {usd.get('energy_cost', 100)} 能量 / 条件 {usd.get('ult_cond', '—')}）：{usd.get('desc', '')}")
    for p in kit.get("passives", []):
        print(f"  被动  [{p.get('trigger')}]")
    if kit.get("note"):
        print(f"  备注  {kit['note']}")
    if c.key in game.assets.characters and game.assets.characters[c.key].get("note"):
        print(f"  来源  {game.assets.characters[c.key]['note']}")


def _has_any_action(game: Game, team) -> bool:
    for c in team.hand:
        if game.basic_option(team, c) is not None:
            return True
        if game.skill_options(team, c):
            return True
        if game.ult_ready(team, c):
            return True
    return False


def player_turn(game: Game, team) -> None:
    """当前人类队伍的回合：循环接受指令直到玩家结束回合或没有可行动作。"""
    _show_status(game, team)
    while not game.game_over and team.alive:
        if not _has_any_action(game, team):
            print("  （本回合已无可行动作，自动结束）")
            break
        try:
            raw = input(f"[{team.name}] 指令（a普攻/s战绩/u终结技/i查看/e结束/p状态/peek偷看/h手牌）> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if raw == "":
            continue
        parts = raw.split()
        cmd = parts[0].lower()
        if cmd in ("e", "end", "结束"):
            break
        if cmd in ("h", "手牌"):
            _show_status(game, team)
            continue
        if cmd in ("p", "状态"):
            for t in game.teams:
                for line in game.status_lines(t):
                    print(line)
            continue
        if cmd == "peek":
            if team.has_effect("FORM") and game._form_tier(team) >= 4:
                for t in game.alive_enemies(team):
                    print(f"  👁 {t.name}：" + ", ".join(c.name for c in t.hand))
            else:
                print("  只有完全体 E≥4 的狼尊才能查看所有敌方手牌")
            continue
        if cmd == "i":
            if len(parts) < 2 or not parts[1].isdigit() or not (1 <= int(parts[1]) <= len(team.hand)):
                print("  用法：i <手牌编号>")
                continue
            _show_card_info(game, team, int(parts[1]) - 1)
            continue
        if cmd in ("a", "atk", "普攻", "s", "skill", "战绩", "u", "ult", "终结技"):
            if len(parts) < 2 or not parts[1].isdigit():
                print(f"  用法：{cmd} <手牌编号>")
                continue
            idx = int(parts[1]) - 1
            if not (0 <= idx < len(team.hand)):
                print("  手牌编号超出范围")
                continue
            card = team.hand[idx]
            if cmd in ("a", "atk", "普攻"):
                u = _ask_use_energy(team)
                ok = game.do_basic(team, card, use_energy=u)
                if not ok:
                    print("  ✗ 无法普攻（本回合全队只能普攻 1 次；或该角色已行动/被封锁）")
            elif cmd in ("s", "skill", "战绩"):
                opts = game.skill_options(team, card)
                if not opts:
                    print("  ✗ 该角色当前没有可用战绩")
                    continue
                chosen = opts[0][0]
                if len(opts) > 1:
                    for j, (sname, sd) in enumerate(opts, 1):
                        print(f"    [{j}] {sd.get('name', sname)}（{sd.get('desc', '')}）")
                    try:
                        sel = input("  选择战绩（回车=第一个）> ").strip()
                    except (EOFError, KeyboardInterrupt):
                        sel = ""
                    if sel.isdigit() and 1 <= int(sel) <= len(opts):
                        chosen = opts[int(sel) - 1][0]
                u = _ask_use_energy(team)
                ok = game.do_skill(team, card, chosen, use_energy=u)
                if not ok:
                    print("  ✗ 战绩施放失败（战绩点/条件不足）")
            else:
                u = _ask_use_energy(team)
                ok = game.do_ult(team, card, use_energy=u)
                if not ok:
                    print("  ✗ 终结技尚未就绪")
            if game.game_over:
                return
            if team.alive:
                _show_status(game, team)
            continue
        print("  未知指令。可用：a/s/u/i/e/p/h/peek")


# ----------------------------------------------------------------------
# 入口
# ----------------------------------------------------------------------
def run_hotseat(names: list[str], seed: int | None = None, ui=None, ai_specs: list[str] | None = None,
                variant: str = "standard") -> Game:
    """热座对战：每个名字一队，默认全部由真人轮流操作（一人一队）。

    ai_specs: 可选，与 2 号位起的队伍一一对应；非空项（如 "weak" / "nn" / "nn:模型路径"）
    把该队伍交给对应的 AI 控制器（random / weak / greedy / strong / nn），其余仍是真人热座。
    """
    ai_specs = list(ai_specs or [])
    names = [n.strip() for n in names]
    n = max(len(names), 1 + len(ai_specs), 2)
    names += [""] * (n - len(names))
    ai_map: dict[int, str] = {}
    for i, sp in enumerate(ai_specs):
        if sp and sp.strip().lower() != "human":
            ai_map[i + 1] = sp.strip()
    ui = ui or ConsoleUI()
    game = Game(assets=get_assets(), ui=ui, seed=seed, enemy_count=n - 1,
                human_tids=[], player_name=names[0] or "你", variant=variant)
    human_tids: list[int] = []
    for i in range(n):
        t = game.teams[i]
        if i in ai_map:
            from ai.registry import ai_label, make_agent_from_spec
            t.name = names[i] or f"AI·{ai_label(ai_map[i])}"
            game.controllers[t.tid] = make_agent_from_spec(ai_map[i], seed=(seed or 0) * 17 + i + 1)
        else:
            t.name = names[i] or ("你" if i == 0 else f"玩家{i + 1}")
            human_tids.append(t.tid)
    game.human_tids = set(human_tids)
    _print_banner(game)
    game.play()
    _print_result(game)
    return game


def run_solo(name: str = "你", enemies: int = 3, seed: int | None = None, ui=None,
             variant: str = "standard") -> Game:
    """单人对练：只有你是人类玩家，其他队伍不行动（仅用于熟悉卡牌与技能）。"""
    ui = ui or ConsoleUI()
    game = Game(assets=get_assets(), ui=ui, seed=seed, enemy_count=enemies, human_tids=[0],
                player_name=name, variant=variant)
    _print_banner(game)
    game.play()
    _print_result(game)
    return game


def _print_banner(game: Game) -> None:
    print("=" * 62)
    print("  ✦ 星穹牌局 · SKL-32 v2 引擎 ✦")
    print(f"  队伍：{ ' | '.join(t.name for t in game.teams) }")
    print(f"  牌堆 {len(game.deck)} 张 · 每队起手 {game.start_hand} 张 · 手牌上限 {game.hand_limit} · 先手按速度排行动条")
    print("  指令：a<编号> 普攻 / s<编号> 战绩 / u<编号> 终结技 / i<编号> 技能详情 / e 结束回合")
    print("=" * 62)


def _print_result(game: Game) -> None:
    print("\n" + "═" * 62)
    if game.winner:
        print(f"  🏆 {game.winner.name} 获胜！")
    else:
        print("  对局结束（平局/达到上限）")
    print("═" * 62)


AI_CHOICES = [("1", "random", "混乱"), ("2", "weak", "弱"), ("3", "greedy", "贪心"), ("4", "strong", "强"), ("5", "nn", "神经网络")]


def _ask_ai_spec(seat: int) -> str:
    print(f"  AI 类型：1=混乱random  2=弱weak  3=贪心greedy  4=强strong  5=神经网络nn  0=真人")
    try:
        raw = input(f"  队伍{seat + 1} 由谁操作（默认 3 贪心）> ").strip()
    except (EOFError, KeyboardInterrupt):
        raw = ""
    if raw == "0":
        return ""
    for key, spec, _ in AI_CHOICES:
        if raw == key:
            return spec
    for _, spec, label in AI_CHOICES:
        if raw in (spec, label):
            return spec
    return "greedy"


def _parse_ai_arg(text: str | None) -> list[str]:
    if not text:
        return []
    return [x.strip() for x in text.split(",") if x.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="星穹牌局 CLI（单人成队 / 多人热座一人一队 / 可选 AI 对手）")
    ap.add_argument("--players", "-p", type=int, default=0, help="总队伍数（2-12），0=进入交互菜单")
    ap.add_argument("--names", nargs="*", help="各队名字（可选）")
    ap.add_argument("--seed", type=int, default=None, help="随机种子")
    ap.add_argument("--solo", action="store_true", help="单人对练模式（其他队伍不行动）")
    ap.add_argument("--ai", default=None,
                    help="可选：给 2 号位起的队伍指定 AI，用逗号分隔，如 --ai weak 或 --ai greedy,strong 或 --ai nn")
    ap.add_argument("--variant", "-V", default="standard",
                    help="规则变体：standard（原版）/ poverty（贫穷开局）")
    args = ap.parse_args(argv)
    ai_specs = _parse_ai_arg(args.ai)

    if args.solo:
        run_solo(seed=args.seed, variant=args.variant)
        return 0
    if args.players >= 2 or ai_specs:
        n = max(args.players, 1 + len(ai_specs), 2)
        n = min(n, 12)
        names = args.names or [f"玩家{i + 1}" for i in range(n)]
        run_hotseat(names[:n], seed=args.seed, ai_specs=ai_specs, variant=args.variant)
        return 0

    print("=" * 62)
    print("  ✦ 星穹牌局 · SKL-32 v2 ✦")
    print("=" * 62)
    print("  [1] 多人热座（一人一队，2–12 人轮流）")
    print("  [2] 单人对练（其他队伍不行动，熟悉卡牌）")
    print("  [3] 人机对战（你 vs 1–5 个 AI；AI 可选 random/弱/贪心/强/神经网络）")
    print("  [0] 退出")
    try:
        choice = input("请选择> ").strip()
    except (EOFError, KeyboardInterrupt):
        return 0
    if choice == "1":
        try:
            n = int(input("人数（2-12，默认 2）> ").strip() or "2")
        except (EOFError, KeyboardInterrupt, ValueError):
            n = 2
        n = max(2, min(12, n))
        names = []
        for i in range(n):
            try:
                nm = input(f"玩家{i + 1} 的名字（直接回车=玩家{i + 1}）> ").strip()
            except (EOFError, KeyboardInterrupt):
                nm = ""
            names.append(nm or f"玩家{i + 1}")
        run_hotseat(names)
    elif choice == "2":
        run_solo()
    elif choice == "3":
        try:
            n_ai = int(input("AI 对手数量（1-11，默认 1）> ").strip() or "1")
        except (EOFError, KeyboardInterrupt, ValueError):
            n_ai = 1
        n_ai = max(1, min(11, n_ai))
        specs = [_ask_ai_spec(i) for i in range(n_ai)]
        if not any(specs):
            specs = ["greedy"] * n_ai
        try:
            nm = input("你的名字（直接回车=你）> ").strip() or "你"
        except (EOFError, KeyboardInterrupt):
            nm = "你"
        run_hotseat([nm], ai_specs=specs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())