"""游戏引擎：队伍 / 行动条 / 回合 / 损牌结算 / 效果系统 / VM host。"""

from __future__ import annotations

import math
import random
import time
from typing import Any

from skl import isa
from skl.vm import VM, VMError

from . import seasons
from .variants import get_variant
from .assets import Assets, get_assets
from .models import Card, Effect, Shield, Team
from .ui import BaseUI, SilentUI

PHASE_PLAYER = "player"

try:
    import fastbuild as _fb_eng
    _fc_eng = _fb_eng.load()
except Exception:
    _fc_eng = None
if _fc_eng is not None and hasattr(_fc_eng, "list_contains"):
    _contains = _fc_eng.list_contains
else:
    def _contains(seq, obj):
        return obj in seq
PHASE_END = "end"

# 「黄金裔」：昔涟被动的额外碎片判定（全部黄金裔 + 记忆主；含昔涟自己）
HEIRS = frozenset({
    "aglaea", "tribbie", "mydei", "castorice", "anaxa", "hyacine", "cipher",
    "phainon", "cerydra", "hysilens", "evernight", "dan_heng_ter", "cyrene",
    "trail_mem",
})


class CastContext:
    """一次技能/被动执行期间的 VM host，实现 SKL-32 的 host 协议。"""

    def __init__(self, game: "Game", team: Team, caster: Card, kind: str,
                 skill_def: dict | None = None, targets: list[Team] | None = None,
                 args: list[int] | None = None, extra_bonus: int = 0):
        self.game = game
        self.team = team
        self.caster = caster
        self.kind = kind
        self.skill_def = skill_def or {}
        self.targets: list[Team] = list(targets or [])
        self.args: list[int] = list(args or [])
        self.mem = caster.mem
        self.extra_bonus = extra_bonus
        self.digit_bonus = 0
        self.last_damage = 0
        self.last_hit = 1

    # ------------------------------------------------------------------
    # host protocol
    # ------------------------------------------------------------------
    def atk(self, targets: int, m: int, n: int, k: int, pierce: bool) -> None:
        resolved = self.game.resolve_mask(self.team, self.targets, targets)
        # 嘲讽：只能攻击施放嘲讽的队伍
        taunt = self.game.taunt_source(self.team)
        if taunt is not None and resolved:
            new_res = []
            for t in resolved:
                if t is self.team:
                    new_res.append(t)
                elif taunt not in new_res:
                    new_res.append(taunt)
            resolved = new_res
        total = 0
        for t in resolved:
            dmg = self.game.apply_packet(
                self, t, m + self.digit_bonus, n + self.digit_bonus, k + self.digit_bonus, pierce=pierce)
            total += dmg
            if self.game.game_over:
                break
        self.last_damage = total
        self.mem[isa.INPUTS["LAST_DAMAGE"]] = int(total)
        # 刷新输入槽中的手牌数量（供攻击后判定使用）
        if self.team.alive:
            self.mem[isa.INPUTS["SELF_HAND"]] = len(self.team.hand)
        for i, key in enumerate(("T1_HAND", "T2_HAND", "T3_HAND")):
            t = self.targets[i] if i < len(self.targets) else None
            self.mem[isa.INPUTS[key]] = len(t.hand) if t is not None else 0

    def draw(self, targets: int, count: int) -> None:
        count = int(count)
        if count <= 0:
            return
        for t in self.game.resolve_mask(self.team, self.targets, targets):
            self.game.draw_cards(t, count)

    def trm(self, scope: int, selector: int, kind: int, value: Any) -> None:
        game = self.game
        if scope == 0:
            pool = [self.team]
        elif scope == 1:
            pool = game.alive_enemies(self.team)
        else:
            pool = [t for t in game.teams if t.alive]
        pool = [t for t in pool if t.alive]
        if not pool:
            return
        if selector == 15:
            chosen = pool
        else:
            n = max(0, int(selector))
            chosen = pool[:n] if n else []
            if n and len(chosen) < n and len(pool) == 1:
                chosen = [pool[0]] * n
        seen = []
        for t in chosen:
            if t in seen:
                continue
            seen.append(t)
            if kind == isa.TRM_IMM:
                game.grant_extra_turn(t)
                game.ui.say(f"  ⟳ {t.name} 获得立即行动")
            elif kind == isa.TRM_FPTR:
                t.av = max(0.0, t.av * float(value))
                game.ui.say(f"  ⏱ {t.name} 行动值变为 {t.av:.1f}")
            else:
                t.av = max(0.0, t.av + int(value))
                game.ui.say(f"  ⏱ {t.name} 行动值 {int(value):+d} → {t.av:.1f}")

    def eff_crt(self, targets: int, eid: int, data: int, duration: int) -> None:
        game = self.game
        meta = game.assets.effect_meta_by_id(eid)
        key = meta["key"]
        resolved = game.resolve_mask(self.team, self.targets, targets)
        if meta.get("instant"):
            for t in resolved:
                game.run_instant(self, key, t, int(data), int(duration))
            if key == "MUTATE":
                self.mem[isa.INPUTS["LAST_HIT"]] = self.last_hit
            else:
                self.last_hit = 1
                self.mem[isa.INPUTS["LAST_HIT"]] = 1
            return
        all_ok = True
        applied_any = False
        for t in resolved:
            if t is not self.team:
                if not game.hit_check(self, t, meta):
                    all_ok = False
                    game.ui.say(f"  ✗ {key} 对 {t.name} 未命中")
                    continue
            game.add_effect(t, key, int(data), int(duration), source_uid=self.caster.uid,
                            source_team=self.team.tid)
            applied_any = True
        self.last_hit = 1 if (all_ok and applied_any) else 0
        self.mem[isa.INPUTS["LAST_HIT"]] = self.last_hit

    def eff_get(self, eid: int) -> int:
        meta = self.game.assets.effect_meta_by_id(eid)
        return int(self.team.effect_sum(meta["key"]))

    def eff_clr(self, mode: int, targets: int, eid: int) -> None:
        for t in self.game.resolve_mask(self.team, self.targets, targets):
            self.game.clear_effects_on(t, mode, eid, ctx=self)

    def on_ret(self) -> None:
        pass


class Game:
    def __init__(self, assets: Assets | None = None, ui: BaseUI | None = None,
                 rng: random.Random | None = None, seed: int | None = None,
                 enemy_count: int = 3, hand_limit: int | None = None,
                 player_name: str = "你", deck_copies: int = 1,
                 human_tids: list[int] | None = None, start_hand: int | None = None,
                 variant: str = "standard"):
        self.assets = assets or get_assets()
        self.rng = rng or (random.Random(seed) if seed is not None else random.Random())
        self.ui: BaseUI = ui or SilentUI(self.rng)
        self.variant = get_variant(variant)
        if hand_limit is None:
            hand_limit = self.variant.hand_limit
        if start_hand is None:
            start_hand = self.variant.start_hand
        self.hand_limit = hand_limit
        self.start_hand = start_hand
        self.enemy_count = max(0, min(self.variant.max_teams - 1, enemy_count))
        self.uid_counter = 0
        self.deck: list[Card] = []
        self.discard_pile: list[Card] = []
        self.teams: list[Team] = []
        self.current_team: Team | None = None
        self.game_over = False
        self.winner: Team | None = None
        self.duel: dict | None = None
        self.turn_serial = 0
        self.av_clock = 0.0          # 累计流逝的行动值：每 100 行动值 = 1 轮
        self.log: list[str] = []
        self._extra_ready: list[Team] = []
        self._nested_stack: list[dict] = []      # 嵌入当前回合的「额外回合」保存的原回合状态（刻律德菈）
        self._nested_depth = 0
        self._draw_guard = 0
        self.season_id = seasons.SEASON_ID
        self.season_mechanic = seasons.MECHANIC if self.variant.gamble else None
        self.controllers: dict = {}   # tid -> callable(game, team)，非人类队伍的行动控制器（默认空 = 不行动）
        self.turn_hooks: dict = {}    # tid -> callable(game, team)，托管给外部（GUI）开回合：hook 自己负责何时 end_turn
        self.human_tids = set(human_tids) if human_tids is not None else {0}

        # 牌堆：全部角色各 copies 张；没有主动技能的 4★ 角色（只有普攻的“白板”）各 3 份，
        # 使牌堆里高阶卡密度下降、起手更不容易摸到一堆 5★（贴近真人面玩的手感）。
        keys = self.assets.char_keys
        pool: list[str] = []
        for _ in range(max(1, deck_copies)):
            for k in keys:
                pool.extend([k] * self.deck_weight(k))
        self.rng.shuffle(pool)
        self.deck = [self._new_card(k) for k in pool]

        # 队伍
        self.teams.append(Team(tid=0, name=player_name, is_player=True, hand_limit=hand_limit))
        for i in range(self.enemy_count):
            self.teams.append(Team(tid=i + 1, name=f"敌方{i + 1}", is_player=False, hand_limit=hand_limit))
        for t in self.teams:
            self.draw_cards(t, self.start_hand, silent=True)
            t.av = t.action_value()
            t.sp = self.variant.init_sp
            if self.variant.opening_shield > 0:
                t.shields.append(Shield(amount=self.variant.opening_shield,
                                       source_uid=0, turns_left=self.variant.opening_shield_turns))

    # ==================================================================
    # 基础工具
    # ==================================================================
    # ------------------------------------------------------------------
    # 赛季 S-1「赌命」
    # ------------------------------------------------------------------
    def gain_strange_energy(self, team: Team) -> None:
        """一次行动（普攻/战绩/终结技/自动战技/连携追加攻击）→ +1 奇异能量。"""
        team.strange_energy += seasons.GAMBLE_ENERGY_PER_ACTION

    def _use_strange_energy(self, team: Team, use: int) -> int:
        """S-1「赌命」：手动投入 use 个奇异能量（不超过持有量）→ 每投入 1 个 k += 1。"""
        use = max(0, min(int(use or 0), team.strange_energy))
        if use > 0:
            team.strange_energy -= use
            team.gamble_k += use
            self.ui.say(f"  🎲 {team.name} 投入 {use} 个奇异能量 → k={team.gamble_k:.2f}")
        return use

    def _gamble_times(self, src: Team) -> int:
        """S-1「赌命」：总概率 P = 20% + 3% × k（不封顶）。

        floor(P) 次必定造成伤害，小数部分按概率再造成 1 次：
        例：P = 120% → 必定 1 次 + 20% 第 2 次；P = 320% → 必定 3 次 + 20% 第 4 次。
        本次造成了伤害 → k 保留 10%；没造成伤害 → k 保留 30%。
        """
        p = self.variant.gamble_base + self.variant.gamble_k_coef * src.gamble_k
        times = int(p)
        frac = p - times
        if frac > 1e-9 and self.rng.random() < frac:
            times += 1
        k_before = src.gamble_k
        hit = times > 0
        src.gamble_k = k_before * (seasons.GAMBLE_KEEP_ON_SUCCESS if hit else seasons.GAMBLE_KEEP_ON_FAIL)
        if hit:
            self.ui.say(f"  🎲 赌命：k={k_before:.2f} → 总概率{round(p * 100)}% → 本次造成 {times} 次伤害（k 保留 10% → {src.gamble_k:.2f}）")
        else:
            self.ui.say(f"  🎲 赌命：k={k_before:.2f} → 总概率{round(p * 100)}% → 判定失败，不造成伤害（k 保留 30% → {src.gamble_k:.2f}）")
        return times

    def deck_weight(self, key: str) -> int:
        """该角色在牌堆里的份数（随变体变化）：
        没有主动技能的 4★ 角色（只有普攻的“白板”）→ variant.blank4_weight（原版 3 / 贫穷 8），
        5★ → variant.s5_weight，其余 ×1。
        """
        info = self.assets.char(key)
        stars = int(info.get("stars", 0))
        if stars == 4 and not (self.assets.kit(key).get("skills") or {}):
            return max(1, self.variant.blank4_weight)
        if stars == 5:
            return max(1, self.variant.s5_weight)
        return 1

    def _new_card(self, key: str, uid: int | None = None) -> Card:
        info = self.assets.char(key)
        self.uid_counter += 1
        card = Card(uid=uid if uid is not None else self.uid_counter,
                    key=key, name=info["name"], elem=info["type"], path=info["path"],
                    stars=int(info["stars"]))
        kit = self.assets.kit(key)
        for addr, val in kit.get("init_mem", {}).items():
            card.mem[int(addr)] = val
        return card

    def say(self, text: str) -> None:
        self.log.append(text)
        self.ui.say(text)

    def team_by_tid(self, tid: int) -> Team | None:
        for t in self.teams:
            if t.tid == tid:
                return t
        return None

    def alive_enemies(self, team: Team) -> list[Team]:
        out = []
        for t in self.teams:
            if t is team or not t.alive:
                continue
            if self.duel and team.tid in (self.duel["a"], self.duel["b"]):
                if t.tid not in (self.duel["a"], self.duel["b"]):
                    continue
            out.append(t)
        return out

    def team_label(self, t: Team) -> str:
        return f"{t.name}({len(t.hand)}张)"

    def energy_cap(self, card: Card) -> int:
        return int(self.assets.kit(card.key).get("energy_cap", 100))

    def energy_mode(self, card: Card) -> str:
        return self.assets.kit(card.key).get("energy_mode", "normal")

    def _gain_energy(self, team: Team, card: Card, amount: float) -> None:
        if amount == 0:
            return
        mode = self.energy_mode(card)
        if mode in ("none", "charge"):
            return
        spark = team.effect_sum("SPARK")
        mult = 1 + 0.05 * spark
        card.energy = min(self.energy_cap(card), card.energy + amount * mult)

    # ==================================================================
    # 牌堆 / 手牌
    # ==================================================================
    def _ensure_deck(self) -> None:
        if self.deck:
            return
        if self.discard_pile:
            self.deck = list(self.discard_pile)
            self.discard_pile.clear()
            self.rng.shuffle(self.deck)

    def draw_cards(self, team: Team, n: int, silent: bool = False) -> list[Card]:
        if not team.alive or n <= 0:
            return []
        gained: list[Card] = []
        for _ in range(int(n)):
            self._ensure_deck()
            if not self.deck:
                break
            gained.append(self.deck.pop())
        if gained:
            team.hand.extend(gained)
            if not silent:
                self.ui.say(f"  🎴 {team.name} 摸 {len(gained)} 张" +
                            (f"：{', '.join(c.name for c in gained)}" if team.is_player else ""))
            self.on_team_gain_cards(team, gained)
        return gained

    def on_team_gain_cards(self, team: Team, cards: list[Card]) -> None:
        # 遐蝶：每得/失 1 张牌 → 充能 4%
        for c in team.hand:
            if self.energy_mode(c) == "charge":
                c.energy = min(self.energy_cap(c), c.energy + 4 * len(cards))
        # 克拉拉：每获得 2 张五星角色，从牌堆抽 1 张
        n5 = sum(1 for c in cards if c.stars >= 5)
        if n5 and team.alive:
            for c in list(team.hand):
                if c.key == "clara" and self._card_has_passive(c, "on_gain_card"):
                    self.run_impl(team, c, "clara:passive_gain", [], [n5], kind="passive")
        # aura
        for c in cards:
            self.apply_aura(team, c)

    def on_team_lose_cards(self, team: Team, n: int) -> None:
        if n <= 0:
            return
        for c in team.hand:
            if self.energy_mode(c) == "charge":
                c.energy = min(self.energy_cap(c), c.energy + 4 * n)
        # 爻光「欢愉」标记：有标记者每次弃牌时，施加者摸 1 张
        for e in list(team.effects):
            if e.key == "HAPPY_Y":
                src = self.team_by_tid(e.source_team)
                if src and src.alive:
                    self.draw_cards(src, 1, silent=False)
        # 风堇：本回合每次弃牌后摸（弃牌数+1）张
        if team.has_effect("HYACINE_ULT") and team.alive:
            self.draw_cards(team, n + 1, silent=False)

    def apply_aura(self, team: Team, card: Card) -> None:
        kit = self.assets.kit(card.key)
        auras = kit.get("aura")
        if not auras or card.uid in team.aura_applied:
            return
        team.aura_applied.add(card.uid)
        for a in auras:
            self.add_effect(team, a["key"], int(a.get("data", 0)), int(a.get("duration", 0)),
                            source_uid=card.uid, source_team=team.tid)

    def _card_has_passive(self, card: Card, trigger: str) -> bool:
        kit = self.assets.kit(card.key)
        return any(p.get("trigger") == trigger for p in kit.get("passives", []))

    def _discard_cards(self, team: Team, cards: list[Card], to: str = "discard") -> None:
        removed = []
        for c in cards:
            if _contains(team.hand, c):
                team.hand.remove(c)
                removed.append(c)
        if not removed:
            return
        if to == "deck_bottom":
            self.deck[:0] = removed
        else:
            self.discard_pile.extend(removed)
        self.on_team_lose_cards(team, len(removed))

    def _random_discard(self, team: Team, count: int, to: str = "discard") -> list[Card]:
        count = min(int(count), len(team.hand))
        if count <= 0:
            return []
        idxs = self.rng.sample(range(len(team.hand)), count)
        cards = [team.hand[i] for i in idxs]
        self._discard_cards(team, cards, to=to)
        return cards

    def _choose_from_hand(self, team: Team, count: int, visible: bool, prompt: str) -> list[Card]:
        """从 team 的手牌里选 count 张。该队的控制者来做选择（玩家 → UI；AI → 启发式）。"""
        count = min(count, len(team.hand))
        if count <= 0:
            return []
        if team.is_player:
            if visible:
                labels = [c.brief() for c in team.hand]
            else:
                labels = [f"第{i + 1}张(盲选)" for i in range(len(team.hand))]
            idxs = self.ui.ask_cards(labels, count, prompt=prompt)
            idxs = [i for i in idxs if 0 <= i < len(team.hand)]
            return [team.hand[i] for i in idxs][:count]
        # AI
        ranked = sorted(range(len(team.hand)),
                        key=lambda i: (team.hand[i].stars, team.hand[i].energy))
        if visible:
            # 弃牌/给牌：给最差的
            return [team.hand[i] for i in ranked[:count]]
        return [team.hand[i] for i in ranked[:count]]

    # ==================================================================
    # 效果
    # ==================================================================
    def add_effect(self, team: Team, key: str, data: int, duration: int,
                   source_uid: int = -1, source_team: int = -1) -> Effect | None:
        meta = self.assets.effect_meta_by_key(key)
        eid = int(meta["id"])
        if team is None or not team.alive:
            return None
        if key == "SHIELD" or meta.get("instant"):
            return None
        if key == "EXTRA_BASIC":
            card = self._card_by_uid(team, source_uid)
            if card is not None:
                card.extra_basic += 1
                card.extra_basic_bonus = data
                self.ui.say(f"  ✨ {card.name} 获得一次额外普攻（增伤 {data}%）")
            return None
        if key == "DUEL":
            src = self.team_by_tid(source_team)
            if src is not None and src.alive and team.alive:
                self.duel = {"a": source_team, "b": team.tid}
                self.ui.say(f"  ⚔ {src.name} 与 {team.name} 进入绝命对峙！")
                for tm in (src, team):
                    tm.effects.append(Effect(eid=eid, key=key, data=0, duration=0,
                                             source_uid=source_uid, source_team=source_team))
            return None
        existing = [e for e in team.effects if e.key == key]
        stack_mode = meta.get("stack", "stack")
        stack_max = int(meta.get("stack_max", 0) or 0)
        av_left = None
        if meta.get("av"):
            av_left = float(meta.get("av_start", 256.0 if key == "BURN_FULL" else (240.0 if key == "LIAOLUAN" else 999.0)))
            duration = -1
        if stack_mode == "refresh" and existing:
            e = existing[0]
            e.data = data
            if e.av_left is None and duration > 0:
                e.duration = max(e.duration if e.duration > 0 else 0, duration)
            e.source_uid = source_uid
            e.source_team = source_team
            return e
        if stack_mode == "stack" and stack_max > 0 and len(existing) >= stack_max:
            # 叠满：刷新所有层的持续时间
            for e in existing:
                if duration > 0:
                    e.duration = max(e.duration, duration)
            return existing[0]
        eff = Effect(eid=eid, key=key, data=data, duration=duration,
                     source_uid=source_uid, source_team=source_team, av_left=av_left)
        team.effects.append(eff)
        return eff

    def hit_check(self, ctx: CastContext, target: Team, meta: dict) -> bool:
        # 卡芙卡被动：必定免疫负面效果，并回 20 点能量
        if meta.get("kind") == "debuff":
            for c in target.hand:
                if c.key == "kafka" and self._card_has_passive(c, "kafka_immune"):
                    c.energy = min(self.energy_cap(c), c.energy + 20)
                    self.ui.say(f"  🛡 卡芙卡免疫了负面效果并 +20% 能量")
                    return False
        base = int(meta.get("base_prob", 100))
        hit = ctx.team.effect_sum("HIT_UP")
        res = target.effect_sum("RES_UP")
        p = max(0, min(100, base + hit - res))
        return self.rng.randrange(1000) < p * 10

    def clear_effects_on(self, team: Team, mode: int, eid: int, ctx: CastContext | None = None) -> list[Effect]:
        removed: list[Effect] = []
        if eid:
            for e in list(team.effects):
                if e.eid == eid:
                    team.effects.remove(e)
                    removed.append(e)
            return removed
        kinds = {0: {"buff"}, 1: {"debuff"}, 2: {"buff", "debuff", "special"}, 3: {"debuff"}}[mode]
        candidates = [e for e in team.effects if self.assets.effect_by_key[e.key].get("kind") in kinds]
        if not candidates:
            return []
        if mode == 3:  # LIST：清一个负面效果
            if team.is_player and ctx is not None and ctx.team.is_player:
                opts = [f"{self.assets.effect_by_key[e.key]['name']}(data={e.data})" for e in candidates]
                idx = self.ui.ask(opts, prompt="选择要清除的负面效果")
                pick = candidates[idx if idx is not None else 0]
            else:
                pick = candidates[0]
            team.effects.remove(pick)
            removed.append(pick)
            return removed
        for e in candidates:
            team.effects.remove(e)
            removed.append(e)
        return removed

    def _absorb_shield(self, team: Team, amount: int) -> int:
        absorbed = 0
        while amount > 0 and team.shields:
            sh = team.shields[0]
            take = min(sh.amount, amount)
            sh.amount -= take
            amount -= take
            absorbed += take
            if sh.amount <= 0:
                team.shields.pop(0)
        return absorbed

    # ==================================================================
    # 损牌结算
    # ==================================================================
    def damage_bonus_pct(self, src: Team, tgt: Team, ctx: CastContext) -> int:
        pct = 0
        for e in src.effects:
            k = e.key
            if k in ("DMG_UP", "RM_UP", "HUOHUO_UP", "LUOCHA_UP", "EXTRA_TURN_UP", "HERTA_UP"):
                pct += e.data
            elif k == "AVENT_UP20":
                pct += 20
            elif k == "AVENT_UP50":
                pct += 50
            elif k == "AVENT_WIN":
                pct += 9999
            elif k == "AVENT_LOSE":
                pct -= 6000
            elif k == "SPARK":
                pct += 10 * e.data
            elif k == "BURN_FULL":
                pct += 50
            elif k == "DUEL":
                pct += 50
            elif k == "VIBES":
                pct += 5 * e.data
            elif k == "AFTERFLARE":
                pct += 10 * e.data
            elif k == "HEARTHLORN" and ctx.kind in ("skill", "enhanced_skill", "ult"):
                pct += e.data
        for e in tgt.effects:
            if e.key in ("VULN", "HYS_VULN"):
                pct += e.data
            elif e.key == "HAPPY_T":
                pct += 10 * e.data
            elif e.key in ("FINALITY", "PEARL_MARK"):
                pct += e.data
            elif e.key == "BASIC_VULN" and ctx.kind in ("basic", "enhanced_basic"):
                pct += e.data
        if ctx.kind in ("basic", "enhanced_basic"):
            pct += src.effect_sum("BASIC_UP") + ctx.extra_bonus
        return pct

    @staticmethod
    def _scale_digits(m: int, n: int, k: int, new_total: int) -> tuple[int, int, int]:
        total = m + n + k
        if total <= 0:
            return 0, new_total, 0
        if new_total == total:
            return m, n, k
        ratio = new_total / total
        vals = [int(math.floor(v * ratio)) for v in (m, n, k)]
        rem = new_total - sum(vals)
        order = [i for i, v in enumerate((m, n, k)) if v > 0] or [0]
        i = 0
        while rem > 0:
            vals[order[i % len(order)]] += 1
            rem -= 1
            i += 1
        while rem < 0:
            for j in order:
                if vals[j] > 0 and rem < 0:
                    vals[j] -= 1
                    rem += 1
        return vals[0], vals[1], vals[2]

    def apply_packet(self, ctx: CastContext, tgt: Team, m: int, n: int, k: int,
                     pierce: bool = False) -> int:
        if not tgt.alive or self.game_over:
            return 0
        src = ctx.team
        caster = ctx.caster
        mi, ni, ki = int(m), int(n), int(k)
        heals = [-x if x < 0 else 0 for x in (mi, ni, ki)]   # 负段 = 反向给目标随机补牌
        m, n, k = max(0, mi), max(0, ni), max(0, ki)
        base_total = m + n + k
        if base_total <= 0:
            for h in heals:
                if h > 0:
                    self.draw_cards(tgt, h)
                    self.ui.say(f"  ✚ {tgt.name} 被补回 {h} 张牌")
            return 0

        modified = ctx.kind in ("basic", "enhanced_basic", "skill", "enhanced_skill", "ult", "auto")
        if modified:
            pct = self.damage_bonus_pct(src, tgt, ctx)
            mult = max(0.0, 1 + pct / 100.0)
            flat = src.effect_sum("BASIC_FLAT") if ctx.kind in ("basic", "enhanced_basic") else 0
            new_total = int(math.floor(base_total * mult + 1e-9)) + flat
            m, n, k = self._scale_digits(m, n, k, new_total)
            if base_total and flat and ctx.kind in ("basic", "enhanced_basic") and m + n + k == 0:
                n = flat
        sw = tgt.effect_sum("SW_AMP")
        if sw:
            m += sw
            n += sw
            k += sw
        new_total = m + n + k
        if new_total <= 0:
            return 0
        # ── 赛季 S-1「赌命」：按总概率 20%+3%·k 判定本次攻击造成几次伤害 ──
        if self.season_mechanic == seasons.MECHANIC:
            times = self._gamble_times(src)
            if times <= 0:
                return 0
            if times > 1:
                m, n, k = m * times, n * times, k * times
                new_total = m + n + k
        absorbed = 0
        if not pierce:
            absorbed = self._absorb_shield(tgt, new_total)
            rem = new_total - absorbed
            if absorbed:
                m, n, k = self._scale_digits(m, n, k, rem)

        removed_cards: list[Card] = []
        for h in heals:
            if h > 0:
                self.draw_cards(tgt, h)
                self.ui.say(f"  ✚ {tgt.name} 被补回 {h} 张牌")
        # m：系统随机弃
        cnt = min(m, len(tgt.hand))
        if cnt > 0:
            idxs = sorted(self.rng.sample(range(len(tgt.hand)), cnt), reverse=True)
            cards = [tgt.hand[i] for i in idxs]
            self._discard_cards(tgt, cards, to="discard")
            removed_cards.extend(cards)
        # n：目标自己选 n 张弃掉
        cnt = min(n, len(tgt.hand))
        if cnt > 0:
            who = "己方" if tgt.is_player else f"{tgt.name}选择弃牌"
            cards = self._choose_from_hand(tgt, cnt, visible=True, prompt=f"{tgt.name} 自选 {cnt} 张弃掉")
            self._discard_cards(tgt, cards, to="discard")
            removed_cards.extend(cards)
        # k：施放者盲选 k 张拿过来
        cnt = min(k, len(tgt.hand))
        if cnt > 0:
            if src.is_player:
                labels = [f"第{i + 1}张(盲选)" for i in range(len(tgt.hand))]
                idxs = self.ui.ask_cards(labels, cnt, prompt=f"从 {tgt.name} 盲选 {cnt} 张加入手牌")
                idxs = [i for i in idxs if 0 <= i < len(tgt.hand)]
                cards = [tgt.hand[i] for i in idxs][:cnt]
            else:
                idxs = sorted(self.rng.sample(range(len(tgt.hand)), cnt), reverse=True)
                cards = [tgt.hand[i] for i in idxs]
            stolen = []
            for c in cards:
                if c in tgt.hand:
                    tgt.hand.remove(c)
                    stolen.append(c)
            if stolen:
                self.on_team_lose_cards(tgt, len(stolen))
                src.hand.extend(stolen)
                src.stolen_this_turn.append((tgt.tid, len(stolen)))
                self.on_team_gain_cards(src, stolen)
                removed_cards.extend(stolen)
                if src.is_player:
                    self.ui.say(f"  🫳 你从 {tgt.name} 拿到：{', '.join(c.name for c in stolen)}")
                else:
                    self.ui.say(f"  🫳 {src.name} 从 {tgt.name} 拿走 {len(stolen)} 张牌")

        actual = absorbed + len(removed_cards)
        if modified and actual > 0:
            src.turn_damage += actual

        # 白厄 火种副作用
        spark = src.effect_sum("SPARK")
        if spark > 0 and actual > 0 and src.alive:
            self_hurt = (actual * spark) // 50
            if self_hurt > 0:
                self.ui.say(f"  🔥 火种反噬：{src.name} 自损 {self_hurt} 张")
                self._random_discard(src, self_hurt)

        self.ui.say(f"  ⚔ {src.name}→{tgt.name} 损牌 (护盾吸收{absorbed}，实际{actual})")

        if tgt.hand:
            pass
        else:
            self._handle_death(tgt, killer_team=src, killer_card=caster, removed_cards=removed_cards)
        return actual

    # ==================================================================
    # 死亡 / 胜负
    # ==================================================================
    def _try_bailu_revive(self, dead: Team) -> bool:
        """白露：作为手牌在场时，复活首个阵亡的队伍；随后把所有白露移出游戏（手牌/牌堆/弃牌堆）。"""
        for holder in list(self.teams):
            for c in list(holder.hand):
                kit = self.assets.kit(c.key)
                if not any(p.get("trigger") == "on_team_death" for p in kit.get("passives", [])):
                    continue
                n = 10 if dead is holder else 7
                for t in self.teams:
                    t.hand[:] = [x for x in t.hand if x.key != "bailu"]
                    t.limbo[:] = [x for x in t.limbo if x.key != "bailu"]
                    t.limbo_return[:] = [x for x in t.limbo_return if x.key != "bailu"]
                self.deck[:] = [x for x in self.deck if x.key != "bailu"]
                self.discard_pile[:] = [x for x in self.discard_pile if x.key != "bailu"]
                dead.alive = True
                dead.av = dead.action_value()
                self.draw_cards(dead, n, silent=False)
                self.ui.say(f"  ✨ 白露在 {holder.name} 手牌中触发：复活 {dead.name}（获得 {n} 张牌），白露移出游戏")
                return True
        return False

    def _handle_death(self, tgt: Team, killer_team: Team | None = None,
                      killer_card: Card | None = None, removed_cards: list[Card] | None = None) -> None:
        if not tgt.alive:
            return
        # 白露：手牌在场时复活首个阵亡队伍
        if self._try_bailu_revive(tgt):
            return
        # 不死徒：复活一次
        if removed_cards:
            for c in removed_cards:
                kit = self.assets.kit(c.key)
                if kit.get("revive") and c.mem[0] == 0:
                    c.mem[0] = 1
                    if c in self.discard_pile:
                        self.discard_pile.remove(c)
                    tgt.hand.append(c)
                    self.draw_cards(tgt, int(kit["revive"]), silent=False)
                    self.ui.say(f"  ♻ {tgt.name} 的 {c.name} 触发「复活」！")
                    return
        # 吉尔伽美什：场上任意队伍死亡时，随机获取其 20% 手牌（遗牌）
        self._gilgamesh_on_death(tgt, removed_cards)
        # 正常死亡
        tgt.alive = False
        for c in tgt.hand:
            self.deck.insert(0, c)
        tgt.hand.clear()
        tgt.shields.clear()
        tgt.effects.clear()
        self.ui.say(f"💀 {tgt.name} 手牌归零，阵亡！")
        if self.current_team is tgt:
            pass

        if killer_team is not None and killer_team.alive:
            # on_kill 被动
            for c in list(killer_team.hand):
                kit = self.assets.kit(c.key)
                for p in kit.get("passives", []):
                    if p.get("trigger") == "on_kill":
                        self.run_impl(killer_team, c, p["impl"], [], [1 if c is killer_card else 0], kind="passive")
            # 流萤 4.2 强化：击杀延长完全燃烧 30%（每场最多 3 次）
            if killer_card is not None and killer_card.key == "firefly":
                bf = [e for e in killer_team.effects if e.key == "BURN_FULL"]
                used = killer_card.mem[1]
                if bf and bf[0].av_left and used < 3:
                    bf[0].av_left *= 1.3
                    killer_card.mem[1] = used + 1
                    self.ui.say("  🔥 完全燃烧延长 30%")
            # 狼尊完全体 e>=1：每让一人手牌<=0，形态时长 +1 回合
            for e in killer_team.effects:
                if e.key == "FORM" and e.data >= 1:
                    e.duration += 1
                    self.ui.say("  ⚡ 完全体形态时长 +1 回合")

        # 绝命对峙结算
        if self.duel and tgt.tid in (self.duel["a"], self.duel["b"]):
            other_tid = self.duel["b"] if tgt.tid == self.duel["a"] else self.duel["a"]
            winner = self.team_by_tid(other_tid)
            for tid in (self.duel["a"], self.duel["b"]):
                tm = self.team_by_tid(tid)
                if tm:
                    tm.clear_effects("DUEL")
            self.duel = None
            if winner and winner.alive:
                # 波提欧：获胜后永久 15% 增伤（最多 3 层）
                cnt = sum(1 for e in winner.effects if e.key == "DMG_UP" and e.extra.get("duel_win"))
                if cnt < 3:
                    eff = self.add_effect(winner, "DMG_UP", 15, 0)
                    if eff:
                        eff.extra["duel_win"] = True
                self.ui.say(f"  ⚔ 绝命对峙结束，{winner.name} 获胜！")

        self._check_game_over()

    def _gilgamesh_on_death(self, dead: Team, removed_cards: list[Card] | None = None) -> None:
        """吉尔伽美什被动：任意队伍死亡时，随机获取其 20% 手牌。

        死者阵亡时手牌通常已清空，可拿的「遗牌」= 仍在其手里的牌 + 本次致死被弃进弃牌堆的牌。
        """
        pool = list(dead.hand) + [c for c in (removed_cards or []) if _contains(self.discard_pile, c)]
        if not pool:
            return
        k = len(pool) // 5
        if k <= 0:
            return
        for holder in self.teams:
            if not holder.alive or holder is dead:
                continue
            if not any(c.key == "gilgamesh" and self._card_has_passive(c, "on_any_death") for c in holder.hand):
                continue
            avail = [c for c in pool if c in dead.hand or c in self.discard_pile]
            if not avail:
                break
            pick = self.rng.sample(avail, min(k, len(avail)))
            got = []
            for c in pick:
                if c in dead.hand:
                    dead.hand.remove(c)
                elif c in self.discard_pile:
                    self.discard_pile.remove(c)
                holder.hand.append(c)
                got.append(c)
            if got:
                self.on_team_gain_cards(holder, got)
                self.ui.say(f"  👑 吉尔伽美什从 {dead.name} 的遗牌中随机获取 {len(got)} 张（20%）")

    def _check_game_over(self) -> None:
        alive = [t for t in self.teams if t.alive]
        if len(alive) <= 1:
            self.game_over = True
            self.winner = alive[0] if alive else None

    # ==================================================================
    # 即时效果（instant effect handlers）
    # ==================================================================
    def run_instant(self, ctx: CastContext, key: str, tgt: Team, data: int, duration: int) -> None:
        src = ctx.team
        caster = ctx.caster
        if key == "SHIELD":
            if tgt.alive:
                tgt.shields.append(Shield(amount=int(data), source_uid=caster.uid))
                self.ui.say(f"  🛡 {tgt.name} 获得 {data} 护盾")
        elif key == "SHIELD_TOPUP":
            cur = tgt.shield_total()
            if cur < data:
                tgt.shields.append(Shield(amount=data - cur, source_uid=caster.uid))
                self.ui.say(f"  🛡 {tgt.name} 护盾补足至 {data}（+{data - cur}）")
            else:
                self.ui.say(f"  🛡 {tgt.name} 当前护盾 {cur} ≥ {data}，补足无效")
        elif key == "CONSUME_SHIELD":
            total = tgt.shield_total()
            tgt.shields.clear()
            self.ui.say(f"  🛡 {tgt.name} 消耗了 {total} 点护盾")
        elif key == "KILL":
            self.ui.say(f"  ☠ {tgt.name} 被即死！")
            self._handle_death(tgt, killer_team=src, killer_card=caster, removed_cards=list(tgt.hand))
        elif key == "PURGE_SELF":
            cards = [c for c in tgt.hand if c is not caster]
            self._discard_cards(tgt, cards, to="discard")
            self.ui.say(f"  🗑 {tgt.name} 弃掉除 {caster.name} 外的 {len(cards)} 张手牌")
        elif key == "RECLAIM":
            got = []
            for _ in range(min(int(data), len(self.discard_pile))):
                c = self.rng.choice(self.discard_pile)
                self.discard_pile.remove(c)
                got.append(c)
            if got:
                tgt.hand.extend(got)
                self.ui.say(f"  ♻ {tgt.name} 从弃牌堆回收 {len(got)} 张")
                self.on_team_gain_cards(tgt, got)
        elif key == "ENERGY_UP":
            caster.energy = min(self.energy_cap(caster), caster.energy + data)
        elif key == "BS_DRAW5":
            # 黑天鹅：回合开始额外摸 1 张；五星保留，非五星弃掉重摸，直到摸到五星
            guard = 0
            while guard < 500:
                guard += 1
                self._ensure_deck()
                if not self.deck:
                    break
                c = self.deck.pop()
                if c.stars >= 5:
                    tgt.hand.append(c)
                    self.on_team_gain_cards(tgt, [c])
                    self.ui.say(f"  🦢 {tgt.name} 占卜：摸到五星 {c.name}，保留")
                    break
                self.discard_pile.append(c)
                self.ui.say(f"  🦢 {tgt.name} 占卜：摸到 {c.name}（{c.stars}★），弃掉重摸")
        elif key == "MUTATE":
            meta = self.assets.effect_meta_by_key(key)
            if not self.hit_check(ctx, tgt, meta):
                ctx.last_hit = 0
                ctx.mem[isa.INPUTS["LAST_HIT"]] = 0
                self.ui.say(f"  ✗ 手牌改造未命中（{tgt.name}）")
                return
            ctx.last_hit = 1
            self._mutate_hand(tgt, int(data))
        elif key == "REVEAL":
            if src.is_player and tgt.hand:
                n = min(int(data), len(tgt.hand))
                sample = self.rng.sample(tgt.hand, n)
                self.ui.say(f"  👁 {tgt.name} 手牌展示：" + ", ".join(c.brief() for c in sample))
            elif src.is_player:
                self.ui.say(f"  👁 {tgt.name} 没有手牌")
        elif key == "FUGUE_OUT":
            n = min(int(data), len(tgt.hand))
            for _ in range(n):
                c = self.rng.choice(tgt.hand)
                tgt.hand.remove(c)
                tgt.limbo_return.append(c)
            if n:
                self.on_team_lose_cards(tgt, n)
                self.ui.say(f"  🌫 {tgt.name} 的 {n} 张手牌被暂时移出（到其回合结束时归还）")
        elif key == "TOPAZ_STEAL5":
            pool = [c for c in tgt.hand if c.stars >= 5]
            if not pool:
                self.ui.say(f"  {tgt.name} 没有五星角色可交")
                return
            if tgt.is_player:
                idx = self.ui.ask([c.brief() for c in pool], prompt="选择一张五星角色交给对方")
                pick = pool[idx if idx is not None else 0]
            else:
                pick = self.rng.choice(pool)
            tgt.hand.remove(pick)
            self.on_team_lose_cards(tgt, 1)
            src.hand.append(pick)
            self.on_team_gain_cards(src, [pick])
            self.ui.say(f"  💰 {tgt.name} 交给 {src.name}：{pick.name}")
        elif key == "JIAOQIU_DISCARD5":
            pool = [c for c in tgt.hand if c.stars >= 5]
            if not pool:
                self.ui.say(f"  {tgt.name} 没有五星角色可弃")
                return
            if tgt.is_player:
                idx = self.ui.ask([c.brief() for c in pool], prompt="选择一张五星角色弃掉")
                pick = pool[idx if idx is not None else 0]
            else:
                pick = self.rng.choice(pool)
            self._discard_cards(tgt, [pick], to="discard")
            self.ui.say(f"  🔥 {tgt.name} 弃掉五星角色：{pick.name}")
        elif key == "CLEANSE_HIT":
            removed = [e for e in tgt.effects if self.assets.effect_by_key[e.key].get("kind") == "debuff"]
            by_source: dict[int, int] = {}
            for e in removed:
                if e.source_team >= 0:
                    by_source[e.source_team] = by_source.get(e.source_team, 0) + 1
                tgt.effects.remove(e)
            self.ui.say(f"  ✨ {tgt.name} 清除了 {len(removed)} 层负面效果")
            for tid, cnt in by_source.items():
                st = self.team_by_tid(tid)
                if st and st.alive and st is not src:
                    for _ in range(cnt):
                        self.apply_packet(ctx, st, 1, 0, 0)
        elif key == "HAPPY_T_ULT":
            for t in self.alive_enemies(src):
                stacks = t.effect_sum("HAPPY_T")
                if stacks > 0:
                    self.draw_cards(src, stacks)
                    ctx_atk = CastContext(self, src, caster, "ult", targets=[t])
                    self.apply_packet(ctx_atk, t, 0, stacks, 0)
        elif key == "OMEN_ULT":
            for t in self.alive_enemies(src):
                had = t.effect_sum("OMEN")
                self.add_effect(t, "OMEN", 1, 0, source_uid=caster.uid, source_team=src.tid)
                now = t.effect_sum("OMEN")
                if had >= 1:
                    ctx_atk = CastContext(self, src, caster, "ult", targets=[t])
                    self.apply_packet(ctx_atk, t, 0, now, 0)
        elif key == "CIPHER_ULT":
            for t in self.alive_enemies(src):
                stacks = t.effect_sum("PATRON")
                if stacks <= 0:
                    continue
                ctx_atk = CastContext(self, src, caster, "ult", targets=[t])
                # −⌊N/2⌋+0+N：负段给其随机补牌，再盲拿 N 张
                self.apply_packet(ctx_atk, t, -(stacks // 2), 0, stacks, pierce=True)
                self.draw_cards(src, 1)
        elif key == "SW999_ULT":
            n = int(len(src.hand) * 0.6)
            if n <= 0:
                self.ui.say("  手牌太少，狼尊终结技没有造成伤害")
                return
            for t in list(self.alive_enemies(src)):
                before = list(t.hand)
                ctx_atk = CastContext(self, src, caster, "ult", targets=[t])
                self.apply_packet(ctx_atk, t, n, 0, 0)
                if not t.alive:
                    # 窃取该队剩余（被本次弃掉的）手牌
                    stolen = [c for c in before if c in self.discard_pile]
                    for c in stolen:
                        self.discard_pile.remove(c)
                    if stolen:
                        src.hand.extend(stolen)
                        self.on_team_gain_cards(src, stolen)
                        self.ui.say(f"  🫳 狼尊窃取了 {t.name} 的 {len(stolen)} 张手牌")
        elif key == "EVANESCIA_ULT":
            for tid, cnt in list(src.stolen_this_turn):
                t = self.team_by_tid(tid)
                if t and t.alive:
                    for _ in range(cnt):
                        ctx_atk = CastContext(self, src, caster, "ult", targets=[t])
                        self.apply_packet(ctx_atk, t, 0, 1, 0)
        elif key == "WELT_BOUNCE":
            enemies = self.alive_enemies(src)
            for _ in range(int(data)):
                enemies = [t for t in enemies if t.alive]
                if not enemies:
                    break
                t = self.rng.choice(enemies)
                ctx_atk = CastContext(self, src, caster, "skill", targets=[t])
                self.apply_packet(ctx_atk, t, 0, 1, 0)
            # apply_packet 记为 skill 但 turn_damage 已累加
        elif key == "BAILU_REVIVE":
            dead = [t for t in self.teams if not t.alive and t is not src]
            if not dead:
                self.ui.say("  没有可复活的队伍")
                return
            if src.is_player:
                idx = self.ui.ask([f"{t.name}({'己方' if not t.is_player and t.tid == 0 else ('敌方' if t.is_player else '友方')})" for t in dead],
                                  prompt="选择复活的队伍")
                pick = dead[idx if idx is not None else 0]
            else:
                pick = dead[0]
            ally = pick is src
            n = 10 if ally else 7
            pick.alive = True
            pick.av = pick.action_value()
            self.draw_cards(pick, n, silent=False)
            self.ui.say(f"  ✨ 白露复活了 {pick.name}（获得 {n} 张牌）")
        elif key == "DOCTOR_ULT":
            if not tgt.alive or not tgt.hand:
                return
            if src.is_player:
                self.ui.say("  👁 目标手牌：" + "  ".join(f"[{i + 1}] {c.brief()}" for i, c in enumerate(tgt.hand)))
                labels = [c.brief() for c in tgt.hand]
                idx = self.ui.ask(labels, prompt="选择一张加入你的手牌")
                pick = tgt.hand[idx if idx is not None and 0 <= idx < len(tgt.hand) else 0]
            else:
                pick = max(tgt.hand, key=lambda c: (c.stars, c.energy))
            tgt.hand.remove(pick)
            self.on_team_lose_cards(tgt, 1)
            src.hand.append(pick)
            self.on_team_gain_cards(src, [pick])
            self.ui.say(f"  🤲 真理医生拿走：{pick.name}")
            if tgt.hand:
                if src.is_player:
                    labels = [c.brief() for c in tgt.hand]
                    idx = self.ui.ask(labels, prompt="再选择目标一张弃掉")
                    pick2 = tgt.hand[idx if idx is not None and 0 <= idx < len(tgt.hand) else 0]
                else:
                    pick2 = self.rng.choice(tgt.hand)
                self._discard_cards(tgt, [pick2], to="discard")
                self.ui.say(f"  🗑 弃掉：{pick2.name}")
            if not tgt.hand:
                self._handle_death(tgt, killer_team=src, killer_card=caster)
        elif key == "SWORD_ULT":
            stacks = src.effect_sum("SWORD_HEART")
            src.clear_effects("SWORD_HEART")
            if stacks <= 0:
                self.ui.say("  ⚔ 没有剑心可爆发")
                return
            for _ in range(stacks):
                enemies = [t for t in self.alive_enemies(src) if t.alive]
                if not enemies:
                    break
                t = self.rng.choice(enemies)
                ctx_atk = CastContext(self, src, caster, "ult", targets=[t])
                self.ui.say(f"  ⚔ 剑心爆发：对 {t.name} 2+0+0")
                self.apply_packet(ctx_atk, t, 2, 0, 0)
            if src.alive:
                src.shields.append(Shield(amount=2 * stacks, source_uid=caster.uid))
                self.ui.say(f"  🛡 云璃获得 {2 * stacks} 护盾")
        elif key == "GEM_BURST":
            stacks = src.effect_sum("GEM_ENERGY")
            src.clear_effects("GEM_ENERGY")
            if stacks <= 0:
                self.ui.say("  💎 没有宝石能量")
                return
            for _ in range(stacks):
                enemies = [t for t in self.alive_enemies(src) if t.alive]
                if not enemies:
                    break
                t = self.rng.choice(enemies)
                ctx_atk = CastContext(self, src, caster, "ult", targets=[t])
                self.ui.say(f"  💎 宝石轰炸：对 {t.name} 2+0+0")
                self.apply_packet(ctx_atk, t, 2, 0, 0)
        elif key == "RIN_BOUNCE":
            n = int(data)
            if n <= 0:
                return
            acc: dict[int, list[float]] = {}
            for _ in range(n):
                enemies = [t for t in self.alive_enemies(src) if t.alive]
                if not enemies:
                    break
                t = self.rng.choice(enemies)
                a = acc.setdefault(t.tid, [0.0, 0.0])
                a[0] += 0.3 + 0.0
                a[1] += 0.1
            for tid, (mf, kf) in acc.items():
                t = self.team_by_tid(tid)
                if not (t and t.alive):
                    continue
                total = int(math.ceil(mf + kf - 1e-9))
                if total <= 0:
                    continue
                m_int = min(total, int(round(total * 0.75)))
                k_int = total - m_int
                ctx_atk = CastContext(self, src, caster, ctx.kind, targets=[t])
                self.apply_packet(ctx_atk, t, m_int, 0, k_int)
        elif key == "RIN_ULT":
            t1 = ctx.targets[0] if ctx.targets else None
            if t1 is not None and t1.alive:
                ctx_atk = CastContext(self, src, caster, "ult", targets=[t1])
                self.apply_packet(ctx_atk, t1, 0, 4, 1)
            for t in list(self.alive_enemies(src)):
                if t is t1 or not t.alive:
                    continue
                ctx_atk = CastContext(self, src, caster, "ult", targets=[t])
                self.apply_packet(ctx_atk, t, 0, 0, 1)
        elif key == "GIL_EXTRA":
            if any(c.key == "saber" for c in src.hand):
                for t in list(ctx.targets):
                    if t is not None and t.alive:
                        ctx_atk = CastContext(self, src, caster, ctx.kind, targets=[t])
                        self.ui.say(f"  👑 Saber 在场：额外对 {t.name} 造成 2+0+1")
                        self.apply_packet(ctx_atk, t, 2, 0, 1)
        elif key == "TEAM_ENERGY":
            if tgt.alive:
                for c in tgt.hand:
                    if self.energy_mode(c) not in ("none", "charge"):
                        c.energy = min(self.energy_cap(c), c.energy + int(data))
                self.ui.say(f"  🔋 {tgt.name} 全队获得 {int(data)} 点能量")
        else:
            self.ui.say(f"  [未实现的即时效果 {key}]")

    def _mutate_hand(self, tgt: Team, count: int) -> None:
        count = min(count, len(tgt.hand))
        for _ in range(count):
            old = self.rng.choice(tgt.hand)
            new_key = self.rng.choice(self.assets.char_keys)
            new_card = self._new_card(new_key)
            idx = tgt.hand.index(old)
            tgt.hand[idx] = new_card
            tgt.aura_applied.discard(old.uid)
            self.apply_aura(tgt, new_card)
            if tgt.is_player:
                self.ui.say(f"  🎲 你的一张手牌被改为 {new_card.name}")
        if count:
            self.ui.say(f"  🎲 {tgt.name} 的 {count} 张手牌被随机替换")

    # ==================================================================
    # 回合 / 行动
    # ==================================================================
    def grant_extra_turn(self, team: Team) -> None:
        if not team.alive:
            return
        team.extra_turns += 1
        if team not in self._extra_ready:
            self._extra_ready.append(team)

    def taunt_source(self, team: Team) -> Team | None:
        for e in team.effects:
            if e.key == "TAUNT":
                src = self.team_by_tid(e.source_team)
                if src and src.alive:
                    return src
        return None

    def resolve_mask(self, team: Team, targets: list[Team], mask: int) -> list[Team]:
        if mask == 0:
            return []
        if mask == isa.ALL:
            return [team] + self.alive_enemies(team)
        if mask == isa.AEM:
            return self.alive_enemies(team)
        out: list[Team] = []
        if mask & isa.SELF:
            out.append(team)
        for i in range(3):
            if mask & (1 << (i + 1)):
                if i < len(targets) and targets[i] is not None and targets[i] not in out:
                    out.append(targets[i])
        return out

    def run_impl(self, team: Team, caster: Card, impl: str, targets: list[Team], args: list[int],
                 kind: str = "skill", skill_def: dict | None = None,
                 extra_bonus: int = 0, inputs_extra: dict[str, int] | None = None,
                 digit_bonus: int = 0) -> CastContext:
        ctx = CastContext(self, team, caster, kind, skill_def, targets, args, extra_bonus)
        ctx.digit_bonus = digit_bonus
        code_info = self.assets.impl_code(impl)
        if code_info is None:
            self.ui.say(f"  [缺少实现 {impl}]")
            return ctx
        code, _ = code_info
        mem = caster.mem
        I = isa.INPUTS
        mem[I["SELF_HAND"]] = len(team.hand)
        for i, key in enumerate(("T1_HAND", "T2_HAND", "T3_HAND")):
            t = targets[i] if i < len(targets) else None
            mem[I[key]] = len(t.hand) if t is not None else 0
        mem[I["SELF_SHIELD"]] = team.shield_total()
        mem[I["SELF_ENERGY"]] = int(caster.energy)
        mem[I["ENEMY_COUNT"]] = len(self.alive_enemies(team))
        mem[I["TURN_SKILLS"]] = team.turn_skills
        mem[I["TURN_DAMAGE"]] = team.turn_damage
        for i in range(4):
            mem[I[f"ARG{i}"]] = int(args[i]) if i < len(args) else 0
        mem[I["SELF_SP"]] = team.sp
        mem[I["LAST_DAMAGE"]] = 0
        mem[I["LAST_HIT"]] = 0
        if inputs_extra:
            for k, v in inputs_extra.items():
                mem[I[k]] = int(v)
        vm = VM(mem=mem, host=ctx, rng=self.rng)
        try:
            vm.run(code, 0)
        except VMError as exc:
            self.ui.say(f"  [VM 错误 {impl}] {exc}")
        return ctx

    def trigger_passives(self, team: Team, trigger: str, args: list[int] | None = None,
                         inputs_extra: dict[str, int] | None = None) -> None:
        for c in list(team.hand):
            if not _contains(team.hand, c):
                continue
            kit = self.assets.kit(c.key)
            for p in kit.get("passives", []):
                if p.get("trigger") == trigger and p.get("impl"):
                    self.run_impl(team, c, p["impl"], [], args or [], kind="passive",
                                  inputs_extra=inputs_extra)

    def current_round(self) -> int:
        """轮次：每 100 行动值算一轮（从 0 开始）。"""
        return int(self.av_clock // 100 + 1e-9)

    def _trigger_other_turn_start(self, cur_team: Team) -> None:
        """其他队伍回合开始时，触发其手牌里带 other_turn_start 的被动（翡翠）。"""
        rnd = self.current_round()
        for t in self.teams:
            if t is cur_team or not t.alive:
                continue
            for c in list(t.hand):
                if not _contains(t.hand, c):
                    continue
                kit = self.assets.kit(c.key)
                for p in kit.get("passives", []):
                    if p.get("trigger") == "other_turn_start" and p.get("impl"):
                        self.run_impl(t, c, p["impl"], [], [rnd], kind="passive")

    def _tick_turn_start_effects(self, team: Team) -> None:
        # 卡芙卡 雷持续伤害
        for e in list(team.effects):
            if e.key == "KAFKA_DOT":
                src_team = self.team_by_tid(e.source_team)
                if src_team and src_team.alive:
                    ctx = CastContext(self, src_team, self._card_by_uid(src_team, e.source_uid) or src_team.hand[0],
                                      kind="dot", targets=[team])
                    self.ui.say("  ⚡ 雷持续伤害触发")
                    self.apply_packet(ctx, team, 1, 0, 0, pierce=True)
                    if not team.alive:
                        return
        # 黑天鹅 奥迹：每层回合开始自弃 1 张
        stacks = team.effect_sum("OMEN")
        if stacks > 0 and team.alive:
            n = min(stacks, len(team.hand))
            if n > 0:
                if team.is_player:
                    cards = self._choose_from_hand(team, n, True, f"奥迹：自选 {n} 张弃掉")
                else:
                    cards = self._choose_from_hand(team, n, True, "")
                self._discard_cards(team, cards, to="discard")
                self.ui.say(f"  🦢 奥迹发作：{team.name} 自弃 {len(cards)} 张")
                if not team.hand:
                    self._handle_death(team, removed_cards=cards)

    def _card_by_uid(self, team: Team, uid: int) -> Card | None:
        for c in team.hand:
            if c.uid == uid:
                return c
        return None

    def _auto_skills(self, team: Team) -> None:
        """希儿自动战技：敌方手牌≤3时自动对其用战绩（不耗点不回能），每回合1次。"""
        for c in list(team.hand):
            kit = self.assets.kit(c.key)
            auto = kit.get("auto_skill")
            if not auto or c.uid in team.used_auto_skill:
                continue
            if team.has_effect("LOCK5") and c.stars >= 5:
                continue
            low = [t for t in self.alive_enemies(team) if len(t.hand) <= auto.get("threshold", 3)]
            if not low:
                continue
            team.used_auto_skill.add(c.uid)
            tgt = low[0] if not team.is_player else low[0]
            self.ui.say(f"  ⚙ {c.name} 触发自动战技 → {tgt.name}")
            self.gain_strange_energy(team)   # 赛季 S-1「赌命」：一次行动 +1
            self.run_impl(team, c, auto["impl"], [tgt], [], kind="auto")

    # ------------------------------------------------------------------
    def skill_options(self, team: Team, card: Card, recast: bool = False) -> list[tuple[str, dict]]:
        """返回该角色当前可用的 (skill_name, def) 列表（仅战绩类，不含普攻/终结技）。

        recast=True：刻律德菈军工满 6 的「重放一次战绩」——忽略本回合已用次数与冷却。
        """
        kit = self.assets.kit(card.key)
        skills = kit.get("skills", {})
        out: list[tuple[str, dict]] = []
        if team.has_effect("LOCK5") and card.stars >= 5:
            return out
        for name, sd in skills.items():
            if sd.get("kind") not in ("skill", "enhanced_skill"):
                continue
            if not self._req_ok(team, sd):
                continue
            if not recast and card.cooldowns.get(name, 0) > 0:
                continue
            cost = sd.get("sp_cost", 1)
            min_cost = min(cost) if isinstance(cost, list) else cost
            if team.sp < min_cost:
                continue
            uses = int(sd.get("uses_per_turn", 1))
            if team.has_effect("FORM") and card.key == "silverwolf999" and self._form_tier(team) >= 2 and name == "skill":
                uses = 3
            if not recast and card.skill_used >= uses:
                continue
            out.append((name, sd))
        return out

    def recast_options(self, team: Team) -> list[tuple[Card, str, dict]]:
        """刻律德菈被动：军工=6 时，可让本回合已使用过战绩的己方角色重放一次战绩。"""
        if team.effect_sum("JUNGONG") < 6:
            return []
        out: list[tuple[Card, str, dict]] = []
        for c in team.hand:
            if c.skill_used <= 0:
                continue
            for sname, sd in self.skill_options(team, c, recast=True):
                out.append((c, sname, sd))
        return out

    def _form_tier(self, team: Team) -> int:
        for e in team.effects:
            if e.key == "FORM":
                return int(e.data)
        return 0

    def basic_option(self, team: Team, card: Card) -> dict | None:
        if team.has_effect("LOCK5") and card.stars >= 5:
            return None
        limit = 1
        if team.has_effect("FORM") and card.key == "silverwolf999" and self._form_tier(team) >= 2:
            limit = 2
        if card.extra_basic > 0:
            pass
        elif card.basic_used >= limit:
            return None
        # 每回合全队只能普攻 1 次（防止一回合 10 张牌全普攻直接打空对面）；
        # 例外：带「额外普攻」的角色、以及狼尊完全体（E≥2）自带的第 2 次普攻。
        if team.turn_basics >= 1 and card.extra_basic <= 0 and not (
                card.key == "silverwolf999" and limit >= 2 and card.basic_used >= 1):
            return None
        kit = self.assets.kit(card.key)
        skills = kit.get("skills", {})
        if "enhanced_basic" in skills and self._req_ok(team, skills["enhanced_basic"]):
            return skills["enhanced_basic"]
        return skills.get("basic") or self.assets.standard["basic"]

    def _req_ok(self, team: Team, sd: dict) -> bool:
        req = sd.get("requires_effect")
        if req and not team.has_effect(req):
            return False
        blk = sd.get("blocked_by_effect")
        if blk and team.has_effect(blk):
            return False
        mn = sd.get("requires_effect_min")
        if mn and team.effect_sum(mn["effect"]) < int(mn["min"]):
            return False
        return True

    def ult_ready(self, team: Team, card: Card) -> bool:
        sd = self.assets.kit(card.key).get("skills", {}).get("ult")
        if not sd:
            return False
        if team.has_effect("LOCK5") and card.stars >= 5:
            return False
        blk = sd.get("blocked_by_effect")
        if blk and team.has_effect(blk):
            return False
        first = sd.get("ult_cond_first")
        if first and int(card.mem[0x7F]) == 0:
            return team.effect_sum(first["effect"]) >= int(first["min"])
        cond = sd.get("ult_cond")
        if cond:
            return team.effect_sum(cond["effect"]) >= int(cond["min"])
        return card.energy >= int(sd.get("energy_cost", 100)) - 1e-9

    def choose_enemy_targets(self, team: Team, needs: int) -> list[Team]:
        if needs <= 0:
            return []
        enemies = self.alive_enemies(team)
        if not enemies:
            return []
        taunt = self.taunt_source(team)
        if taunt is not None:
            enemies = [taunt]
        names = [self.team_label(t) for t in enemies]
        idxs = self.ui.ask_targets(names, needs, prompt=f"{team.name} 选择敌方目标")
        return [enemies[i] for i in idxs]

    def choose_any_targets(self, team: Team, needs: int) -> list[Team]:
        """可以是自己 + 敌方的目标选择（克拉拉战绩）。"""
        if needs <= 0:
            return []
        pool = [team] + self.alive_enemies(team)
        taunt = self.taunt_source(team)
        if taunt is not None:
            pool = [team, taunt]
        names = [self.team_label(t) for t in pool]
        idxs = self.ui.ask_targets(names, needs, prompt=f"{team.name} 选择目标（可为自己）")
        return [pool[i] for i in idxs]

    def _alloc_total(self, alloc: dict, team: Team, card: Card, args: list[int]) -> int:
        total = 0
        if "from_effect" in alloc:
            total = team.effect_sum(alloc["from_effect"])
        elif "from_mem" in alloc:
            total = int(card.mem[int(alloc["from_mem"])])
        elif "from_arg" in alloc:
            idx = int(alloc["from_arg"])
            total = int(args[idx]) if idx < len(args) else 0
        total = total * int(alloc.get("mul", 1)) + int(alloc.get("plus", 0))
        return max(0, total)

    def _resolve_args(self, team: Team, card: Card, sd: dict, targets: list[Team],
                      args: list[int] | None) -> list[int]:
        if args:
            return list(args)
        out: list[int] = []
        for a in sd.get("args") or []:
            if "choices" in a:
                choices = list(a["choices"])
                if team.is_player:
                    idx = self.ui.ask([str(c) for c in choices], prompt=a.get("prompt", "参数"))
                    out.append(int(choices[idx if idx is not None else 0]))
                else:
                    out.append(int(a.get("ai", choices[0])))
                continue
            lo = int(a.get("min", 0))
            hi = int(a.get("max", lo))
            if "from_target_hand" in a:
                ti = int(a["from_target_hand"])
                hi = len(targets[ti].hand) if ti < len(targets) and targets[ti] is not None else 0
            if team.is_player:
                opts = [str(i) for i in range(lo, hi + 1)]
                idx = self.ui.ask(opts, prompt=a.get("prompt", "参数"))
                out.append(int(opts[idx if idx is not None else 0]))
            else:
                default = a.get("ai", lo)
                out.append(int(max(lo, min(hi, int(default)))))
        alloc = sd.get("alloc")
        if alloc:
            total = self._alloc_total(alloc, team, card, out)
            slots = int(alloc.get("slots", 3))
            if team.is_player:
                remain = total
                for i in range(slots):
                    if i == slots - 1:
                        out.append(remain)
                        break
                    opts = [str(v) for v in range(0, remain + 1)]
                    label = self.team_label(targets[i]) if i < len(targets) and targets[i] is not None else f"T{i + 1}"
                    idx = self.ui.ask(opts, prompt=f"分配伤害给 {label}（总 {total}，剩余 {remain}）")
                    v = int(opts[idx if idx is not None else 0])
                    out.append(v)
                    remain -= v
            else:
                out.extend([total] + [0] * (slots - 1))
        return out

    def _consume_effect(self, team: Team, consume: dict | None) -> None:
        if not consume:
            return
        effs = [e for e in team.effects if e.key == consume["effect"]]
        for _ in range(int(consume.get("amount", 1))):
            if effs:
                team.effects.remove(effs.pop())

    def do_basic(self, team: Team, card: Card, targets: list[Team] | None = None,
                 use_energy: int = 0) -> bool:
        sd = self.basic_option(team, card)
        if sd is None:
            return False
        kit = self.assets.kit(card.key)
        skills = kit.get("skills", {})
        kind = "basic"
        if "enhanced_basic" in skills and self._req_ok(team, skills["enhanced_basic"]) and sd is skills.get("enhanced_basic"):
            kind = "enhanced_basic"
        impl = sd["impl"]
        if card.key == "sparxie" and team.has_effect("CARNIVAL"):
            impl = "std:basic_carnival3" if team.has_effect("CARNIVAL_PLUS") else "std:basic_carnival2"
        extra_bonus = 0
        if card.extra_basic > 0 and card.basic_used >= 1:
            card.extra_basic -= 1
            extra_bonus = card.extra_basic_bonus
            card.extra_basic_bonus = 0
        needs = int(sd.get("needs", 1))
        if targets is None:
            targets = self.choose_enemy_targets(team, needs)
        if not targets and needs > 0:
            return False
        self.gain_strange_energy(team)   # 赛季 S-1「赌命」：一次行动 +1
        self._use_strange_energy(team, use_energy)
        self._consume_effect(team, sd.get("consume"))
        old_sp = team.sp
        team.sp = min(5, team.sp + 1)
        self._gain_energy(team, card, 6)
        before = team.turn_damage
        digit_bonus = 0
        if card.key == "silverwolf999" and team.has_effect("FORM"):
            digit_bonus = 2
        self.run_impl(team, card, impl, targets, [], kind=kind, skill_def=sd,
                      extra_bonus=extra_bonus, digit_bonus=digit_bonus)
        dealt = team.turn_damage - before
        if dealt > 0:
            for p in kit.get("passives", []):
                if p.get("trigger") == "on_damage":
                    self.run_impl(team, card, p["impl"], targets, [dealt], kind="passive")
        # 普攻附伤（耀嘉音）/ 鲨牙布
        bonus_add = team.effect_sum("BASIC_ADD")
        shark = 1 if team.has_effect("SHARKBOO") else 0
        if (bonus_add or shark) and targets and team.alive:
            t0 = targets[0]
            if t0.alive:
                ctx2 = CastContext(self, team, card, "dot", targets=[t0])
                if bonus_add:
                    self.ui.say(f"  ✦ 普攻附加伤害 0+{bonus_add}+0")
                    self.apply_packet(ctx2, t0, 0, bonus_add, 0)
                if shark and t0.alive:
                    self.ui.say("  🦈 鲨牙布协助攻击 0+1+0")
                    self.apply_packet(ctx2, t0, 0, 1, 0)
        card.basic_used += 1
        team.turn_basics += 1
        self.ui.say(f"  🃏 {card.name} 普攻 → {', '.join(t.name for t in targets)}")
        delta_sp = team.sp - old_sp
        if delta_sp:
            self.trigger_passives(team, "on_sp_change", [delta_sp])
        if team.alive and not self.game_over:
            self.trigger_passives(team, "on_ally_action", [1 if card.key in HEIRS else 0])
        return True

    def do_skill(self, team: Team, card: Card, skill_name: str = "skill",
                 targets: list[Team] | None = None, args: list[int] | None = None,
                 use_energy: int = 0, recast: bool = False) -> bool:
        sd = self.assets.kit(card.key).get("skills", {}).get(skill_name)
        if sd is None:
            return False
        if team.has_effect("LOCK5") and card.stars >= 5:
            return False
        if not self._req_ok(team, sd):
            return False
        if recast and team.effect_sum("JUNGONG") < 6:
            return False
        if not recast and card.cooldowns.get(skill_name, 0) > 0:
            return False
        uses = int(sd.get("uses_per_turn", 1))
        if team.has_effect("FORM") and card.key == "silverwolf999" and self._form_tier(team) >= 2 and skill_name == "skill":
            uses = 3
        if not recast and card.skill_used >= uses:
            return False
        needs = int(sd.get("needs", 1 if sd.get("kind") == "skill" else 0))
        if targets is None:
            if sd.get("target_self"):
                targets = self.choose_any_targets(team, needs)
            else:
                targets = self.choose_enemy_targets(team, needs)
        if needs > 0 and not targets:
            return False
        args = self._resolve_args(team, card, sd, targets or [], args)
        cost = sd.get("sp_cost", 1)
        if isinstance(cost, list):
            if args and args[0] in cost:
                cost_val = int(args[0])
            else:
                cost_val = int(cost[0])
                args = [cost_val] + list(args)
        else:
            cost_val = int(cost)
        if team.sp < cost_val:
            return False
        old_sp = team.sp
        team.sp -= cost_val
        self.gain_strange_energy(team)   # 赛季 S-1「赌命」：一次行动 +1
        self._use_strange_energy(team, use_energy)
        self._gain_energy(team, card, sd.get("energy", 0))
        self._consume_effect(team, sd.get("consume"))
        before = team.turn_damage
        digit_bonus = 3 if (card.key == "silverwolf999" and team.has_effect("FORM")) else 0
        self.run_impl(team, card, sd["impl"], targets or [], args, kind=sd.get("kind", "skill"),
                      skill_def=sd, digit_bonus=digit_bonus)
        card.skill_used += 1
        team.turn_skills += 1
        if team.has_effect("CARNIVAL") and team.alive:
            card.extra_basic += 1
        if sd.get("cooldown"):
            card.cooldowns[skill_name] = int(sd["cooldown"])
        dealt = team.turn_damage - before
        if dealt > 0:
            for p in self.assets.kit(card.key).get("passives", []):
                if p.get("trigger") == "on_damage":
                    self.run_impl(team, card, p["impl"], targets or [], [dealt], kind="passive")
        self.ui.say(f"  ⚡ {card.name} 使用「{sd.get('name', skill_name)}」 → {', '.join(t.name for t in targets) if targets else '—'}")
        delta_sp = team.sp - old_sp
        if delta_sp and team.alive:
            self.trigger_passives(team, "on_sp_change", [delta_sp])
        if recast and team.alive:
            team.clear_effects("JUNGONG")
            self.ui.say("  ⚔ 军工清空（重放战绩）")
        if team.alive and not self.game_over:
            self.trigger_passives(team, "on_ally_action", [1 if card.key in HEIRS else 0])
        return True

    def do_ult(self, team: Team, card: Card, targets: list[Team] | None = None,
               args: list[int] | None = None, use_energy: int = 0) -> bool:
        sd = self.assets.kit(card.key).get("skills", {}).get("ult")
        if sd is None or not self.ult_ready(team, card):
            return False
        needs = int(sd.get("needs", 0))
        if targets is None:
            targets = self.choose_enemy_targets(team, needs)
        if needs > 0 and not targets:
            return False
        args = self._resolve_args(team, card, sd, targets or [], args)
        energy_before = card.energy
        pre_extra_turns = team.extra_turns
        pre_in_extra_ready = team in self._extra_ready
        self.gain_strange_energy(team)   # 赛季 S-1「赌命」：一次行动 +1
        self._use_strange_energy(team, use_energy)
        self.run_impl(team, card, sd["impl"], targets, args, kind="ult", skill_def=sd)
        mode = self.energy_mode(card)
        if mode == "normal":
            card.energy = float(sd.get("energy_after", 5))
        elif mode == "charge":
            card.energy = 0.0
        # 狼尊 e=5：从牌堆抽取所有五星角色 + 永久无需弃牌
        if card.key == "silverwolf999":
            e = int(energy_before // 100)
            if e >= 5:
                take = [c for c in self.deck if c.stars >= 5]
                if take:
                    self.deck = [c for c in self.deck if c.stars < 5]
                    team.hand.extend(take)
                    self.on_team_gain_cards(team, take)
                    self.ui.say(f"  ⭐ 狼尊从牌堆抽取了 {len(take)} 张五星角色")
                team.no_discard = True
                self.ui.say("  ⭐ 狼尊：此后回合结束永久无需弃牌")
        self.ui.say(f"  🌟 {card.name} 释放终结技「{sd.get('name', '终结技')}」")
        # 连携攻击（艾莲×耀嘉音、流萤•末光×开拓者•终末）
        chain = self.assets.kit(card.key).get("chain")
        if chain and team.alive and not self.game_over:
            partner = next((c for c in team.hand if c.key == chain["partner"] and c is not card), None)
            if partner is not None:
                self.ui.say(f"  ⛓ {card.name} 与 {partner.name} 触发连携攻击！")
                self.gain_strange_energy(team)   # 赛季 S-1「赌命」：追加攻击也算一次行动
                self.run_impl(team, card, chain["impl"], [], [], kind="ult")
        # 刻律德菈：终结技的额外回合是「嵌在当前回合中间」的——立即完整地打一个额外回合，
        # 打完回到原回合，原回合已用过的行动额度原样恢复。这里撤销 trm IMM 排队的额外回合，改走嵌套执行。
        if (card.key == "cerydra" and team.alive and not self.game_over
                and team.extra_turns > pre_extra_turns):
            team.extra_turns -= 1
            if not pre_in_extra_ready and team in self._extra_ready:
                self._extra_ready.remove(team)
            self._run_nested_extra_turn(team)
        return True

    # ------------------------------------------------------------------
    # 刻律德菈：嵌入当前回合的额外回合
    # ------------------------------------------------------------------
    def _save_turn_state(self, team: Team) -> dict:
        return {
            "turn_skills": team.turn_skills,
            "turn_basics": team.turn_basics,
            "turn_damage": team.turn_damage,
            "stolen": list(team.stolen_this_turn),
            "cards": {c.uid: (c.basic_used, c.skill_used, c.action_count, dict(c.cooldowns)) for c in team.hand},
        }

    def _restore_turn_state(self, team: Team, st: dict) -> None:
        team.turn_skills = st["turn_skills"]
        team.turn_basics = st["turn_basics"]
        team.turn_damage = st["turn_damage"]
        team.stolen_this_turn = list(st["stolen"])
        for c in team.hand:
            old = st["cards"].get(c.uid)
            if old is not None:
                c.basic_used, c.skill_used, c.action_count, cd = old
                c.cooldowns = dict(cd)
            else:
                c.basic_used = 0
                c.skill_used = 0
                c.action_count = 0

    def _begin_nested_extra_turn(self, team: Team) -> None:
        self._nested_stack.append(self._save_turn_state(team))
        team.turn_skills = 0
        team.turn_basics = 0
        team.stolen_this_turn = []
        for c in list(team.hand):
            c.basic_used = 0
            c.skill_used = 0
            c.action_count = 0
        self.ui.say(f"\n───── {team.name} 的额外回合（嵌入当前回合，增伤 +100%）─────")
        self._trigger_other_turn_start(team)
        self._tick_turn_start_effects(team)
        if team.alive and not self.game_over:
            self.trigger_passives(team, "turn_start", inputs_extra={"TURN_DAMAGE": team.turn_damage})
        if team.alive and not self.game_over:
            self._auto_skills(team)

    def _end_nested_extra_turn(self, team: Team) -> None:
        team.clear_effects("EXTRA_TURN_UP")
        if team.limbo_return:
            team.hand.extend(team.limbo_return)
            team.limbo_return.clear()
        if self._nested_stack:
            st = self._nested_stack.pop()
            if team.alive:
                self._restore_turn_state(team, st)
        self._nested_depth = 0
        self.ui.say(f"  ↩ {team.name} 的额外回合结束，回到原回合")
        if team.alive and not team.hand:
            self._handle_death(team)

    def _run_nested_extra_turn(self, team: Team) -> None:
        # 嵌套层里不再二次嵌套（防止递归失控），退回排队式额外回合
        if self._nested_depth >= 1 or len(self._nested_stack) >= 1:
            self.grant_extra_turn(team)
            return
        self._nested_depth = 1
        self._begin_nested_extra_turn(team)
        if not team.alive or self.game_over:
            self._end_nested_extra_turn(team)
            return
        if team.tid in self.turn_hooks:
            # 事件驱动（GUI）：交回 hook，玩家点「结束回合」时调用 finish_nested_extra_turn
            self.turn_hooks[team.tid](self, team)
            return
        try:
            if team.tid in self.human_tids:
                from .cli import player_turn
                player_turn(self, team)
            elif team.tid in self.controllers:
                self.controllers[team.tid](self, team)
        finally:
            if self._nested_depth:
                self._end_nested_extra_turn(team)

    def finish_nested_extra_turn(self, team: Team) -> None:
        """事件驱动端（GUI）结束嵌入的额外回合后调用：恢复原回合状态并继续原回合。"""
        if not self._nested_stack:
            return
        self._end_nested_extra_turn(team)
        if team.alive and not self.game_over and team.tid in self.turn_hooks:
            self.turn_hooks[team.tid](self, team)

    # ------------------------------------------------------------------
    def end_turn(self, team: Team, is_extra: bool = False) -> None:
        # 归还原暂移手牌
        if team.limbo_return:
            team.hand.extend(team.limbo_return)
            self.ui.say(f"  ↩ {team.name} 收回暂移的 {len(team.limbo_return)} 张牌")
            team.limbo_return.clear()
        # 姬子•启行：星穹列车撞击
        for e in [e for e in team.effects if e.key == "ASTRAL_TRAIN"]:
            if not team.alive or self.game_over:
                break
            src_card = self._card_by_uid(team, e.source_uid) or (team.hand[0] if team.hand else None)
            if src_card is not None:
                ctx_tr = CastContext(self, team, src_card, "dot", targets=[])
                self.ui.say("  🚄 星穹列车撞击！")
                for t in list(self.alive_enemies(team)):
                    self.apply_packet(ctx_tr, t, max(1, e.data), 0, 0)
        self.trigger_passives(team, "turn_end")
        # 弃牌到上限
        limit = max(0, team.hand_limit - team.effect_sum("HAND_CUT"))
        if not team.no_discard and len(team.hand) > limit:
            excess = len(team.hand) - limit
            if team.is_player:
                cards = self._choose_from_hand(team, excess, True, f"手牌超限，弃 {excess} 张到牌堆底")
            else:
                ranked = sorted(team.hand, key=lambda c: (c.stars, c.energy))
                cards = ranked[:excess]
            self._discard_cards(team, cards, to="deck_bottom")
            self.ui.say(f"  🗃 {team.name} 超限弃牌 {len(cards)} 张（牌堆底）")
        # 星期日
        for e in [e for e in team.effects if e.key == "SUNDAY_READY"]:
            team.effects.remove(e)
            self.grant_extra_turn(team)
            self.add_effect(team, "DMG_UP", e.data, 1, source_uid=e.source_uid, source_team=e.source_team)
            self.ui.say(f"  🕊 星期日效果：{team.name} 回合结束后立即行动，增伤 {e.data}%")
        if is_extra:
            team.clear_effects("EXTRA_TURN_UP")
        # 持续时间 tick（按拥有者回合）
        for e in list(team.effects):
            if e.duration > 0:
                e.duration -= 1
                if e.duration <= 0:
                    team.effects.remove(e)
        # 护盾时限：每个护盾自创建起 2 回合（按拥有者自己的回合计，同效果持续回合规则）
        for sh in list(team.shields):
            sh.turns_left -= 1
            if sh.turns_left <= 0:
                team.shields.remove(sh)
                self.ui.say(f"  🛡 {team.name} 的一枚护盾到期消失（{sh.amount} 点）")
        # 行动条
        if not is_extra:
            team.av = team.action_value()
        elif team.extra_turns == 0:
            team.av = team.action_value()
        if not team.hand:
            self._handle_death(team)

    def _advance_time(self, delta: float) -> None:
        if delta <= 0:
            return
        self.av_clock += delta
        for t in self.teams:
            if not t.alive:
                continue
            if self.duel and t.tid not in (self.duel["a"], self.duel["b"]):
                continue
            t.av -= delta
            for e in list(t.effects):
                if e.av_left is not None:
                    e.av_left -= delta
                    if e.av_left <= 0:
                        self._expire_av_effect(t, e)

    def _expire_av_effect(self, team: Team, eff: Effect) -> None:
        if eff not in team.effects:
            return
        team.effects.remove(eff)
        self.ui.say(f"  ⏳ {team.name} 的「{self.assets.effect_by_key[eff.key]['name']}」结束")
        if eff.key == "BURN_FULL":
            c = self._card_by_uid(team, eff.source_uid)
            if c is not None and team.alive:
                c.energy = min(self.energy_cap(c), c.energy + 30)
                self.ui.say(f"  🔥 完全燃烧结束，{c.name} 恢复 30% 能量")
        elif eff.key == "LIEYANG":
            team.clear_effects("SPARK")
            self.ui.say(f"  🌅 {team.name} 的烈阳结束，火种清零")

    def _next_actor(self) -> tuple[Team, bool]:
        while self._extra_ready:
            t = self._extra_ready.pop(0)
            if t.alive and t.extra_turns > 0:
                t.extra_turns -= 1
                return t, True
        # 正常按行动值
        if self.duel:
            cands = [t for t in self.teams if t.alive and t.tid in (self.duel["a"], self.duel["b"])]
        else:
            cands = [t for t in self.teams if t.alive]
        if not cands:
            return self.teams[0], False
        delta = min(t.av for t in cands)
        if delta > 0:
            self._advance_time(delta)
        cands.sort(key=lambda t: (round(t.av, 6), -t.speed(), t.tid))
        return cands[0], False

    # ==================================================================
    # 主循环
    # ==================================================================
    def play(self, max_turns: int = 2000) -> Team | None:
        turns = 0
        while not self.game_over and turns < max_turns:
            team, is_extra = self._next_actor()
            if not team.alive:
                continue
            turns += 1
            self.take_turn(team, is_extra=is_extra)
        if not self.game_over:
            self.ui.say("达到最大回合数，平局。")
        return self.winner

    def take_turn(self, team: Team, is_extra: bool = False) -> None:
        self.current_team = team
        for t in self.teams:
            t.is_player = t is team and t.tid in self.human_tids
        # 跳过回合（卡芙卡）：消耗「跳过回合」效果，整个回合略过
        if team.has_effect("TURN_SKIP"):
            team.clear_effects("TURN_SKIP")
            self.ui.say(f"\n⏭ {team.name} 的回合被跳过！")
            self._after_turn(team, is_extra)
            return
        team.turn_index += 1
        prev_damage = team.turn_damage
        team.turn_damage = 0
        team.turn_skills = 0
        team.turn_basics = 0
        team.stolen_this_turn = []
        for c in list(team.hand):
            c.basic_used = 0
            c.skill_used = 0
            c.action_count = 0
            for k in list(c.cooldowns.keys()):
                c.cooldowns[k] = max(0, c.cooldowns[k] - 1)
        if is_extra:
            self.ui.say(f"\n───── {team.name} 的额外回合 ─────")
        else:
            self.ui.say(f"\n═════ {team.name} 的回合（速度 {team.speed()}，行动值 {team.av:.1f}，战绩点 {team.sp}）═════")
        # 其他队伍回合开始时触发的被动（翡翠）
        self._trigger_other_turn_start(team)
        self._tick_turn_start_effects(team)
        if not team.alive or self.game_over:
            self._after_turn(team, is_extra)
            return
        self.trigger_passives(team, "turn_start", inputs_extra={"TURN_DAMAGE": prev_damage})
        self._auto_skills(team)
        if not self.game_over and team.alive:
            if team.tid in self.turn_hooks:
                # 外部托管（如 GUI）：把回合交给 hook，由它决定何时调用 end_turn
                self.turn_hooks[team.tid](self, team)
                return
            if team.tid in self.human_tids:
                from .cli import player_turn
                player_turn(self, team)
            elif team.tid in self.controllers:
                self.controllers[team.tid](self, team)
            # 否则：该队伍没有行动控制器 → 直接结束回合（核心层不内置任何电脑决策）
        if self.game_over:
            return
        self._after_turn(team, is_extra)

    def _after_turn(self, team: Team, is_extra: bool) -> None:
        if team.alive:
            self.end_turn(team, is_extra=is_extra)
        elif not is_extra:
            pass

    # ==================================================================
    # 辅助
    # ==================================================================
    def status_lines(self, team: Team) -> list[str]:
        lines = []
        effs = []
        for e in team.effects:
            meta = self.assets.effect_by_key[e.key]
            dur = ""
            if e.av_left is not None:
                dur = f"({e.av_left:.0f}行动值)"
            elif e.duration == 0:
                dur = "(永久)"
            elif e.duration > 0:
                dur = f"({e.duration}回合)"
            effs.append(f"{meta['name']}{e.data}{dur}")
        sh = team.shield_total()
        lines.append(f"  {team.name}: 手牌{len(team.hand)}/{team.hand_limit}{' 护盾'+str(sh) if sh else ''}"
                     f" 速度{team.speed()} 行动值{team.av:.1f} 奇异能量{team.strange_energy}(k={team.gamble_k:.2f})"
                     f"{' [阵亡]' if not team.alive else ''}")
        if effs:
            lines.append("    效果: " + " | ".join(effs))
        return lines


# ---------------------------------------------------------------------------
# C 加速：Game 里的高频方法全部换成 _fastclone 的 C 方法描述符（_fastclone.c）
# 描述符直接挂在类上（无 Python 包装层），调用即进 C；原 Python 版保留为 *_py 供对拍/回退
# ---------------------------------------------------------------------------
try:
    import fastbuild as _fb
    _fc_game = _fb.load()
except Exception:
    _fc_game = None
if _fc_game is not None and hasattr(_fc_game, "gm_energy_cap"):
    _fc_game.set_isa(isa.SELF, isa.AEM, isa.ALL)
    if hasattr(_fc_game, "set_effect_type"):
        _fc_game.set_effect_type(Effect)
    if not issubclass(Game, _fc_game.GameMixin):
        Game.__bases__ = (_fc_game.GameMixin,)
    _energy_cap_py = Game.energy_cap
    _energy_mode_py = Game.energy_mode
    _ult_ready_py = Game.ult_ready
    _so_py = Game.skill_options
    _bo_py = Game.basic_option
    _ro_py = Game.recast_options
    _trig_py = Game.trigger_passives
    _tos_py = Game._trigger_other_turn_start
    _ae_py = Game.alive_enemies
    _tbt_py = Game.team_by_tid
    _ts_py = Game.taunt_source
    _rm_py = Game.resolve_mask
    Game.energy_cap = _fc_game.gm_energy_cap
    Game.energy_mode = _fc_game.gm_energy_mode
    Game.ult_ready = _fc_game.gm_ult_ready
    Game.skill_options = _fc_game.gm_skill_options
    Game.basic_option = _fc_game.gm_basic_option
    Game.recast_options = _fc_game.gm_recast_options
    Game.trigger_passives = _fc_game.gm_trigger_passives
    Game._trigger_other_turn_start = _fc_game.gm__trigger_other_turn_start
    Game.alive_enemies = _fc_game.gm_alive_enemies
    Game.team_by_tid = _fc_game.gm_team_by_tid
    Game.taunt_source = _fc_game.gm_taunt_source
    Game.resolve_mask = _fc_game.gm_resolve_mask
    _otgc_py = Game.on_team_gain_cards
    Game.on_team_gain_cards = _fc_game.gm_on_team_gain_cards

    # ---- 第九部分：引擎热点（抽牌/弃牌/光环/伤害结算/apply_packet）----
    _apply_packet_py = Game.apply_packet
    _draw_cards_py = Game.draw_cards
    _ensure_deck_py = Game._ensure_deck
    _discard_cards_py = Game._discard_cards
    _random_discard_py = Game._random_discard
    _otlc_py = Game.on_team_lose_cards
    _apply_aura_py = Game.apply_aura
    _absorb_shield_py = Game._absorb_shield
    _damage_bonus_pct_py = Game.damage_bonus_pct
    Game.apply_packet = _fc_game.gm_apply_packet
    Game.draw_cards = _fc_game.gm_draw_cards
    Game._ensure_deck = _fc_game.gm__ensure_deck
    Game._discard_cards = _fc_game.gm__discard_cards
    Game._random_discard = _fc_game.gm__random_discard
    Game.on_team_lose_cards = _fc_game.gm_on_team_lose_cards
    Game.apply_aura = _fc_game.gm_apply_aura
    Game._absorb_shield = _fc_game.gm__absorb_shield
    Game.damage_bonus_pct = _fc_game.gm_damage_bonus_pct
    _add_effect_py = Game.add_effect
    _hit_check_py = Game.hit_check
    Game.add_effect = _fc_game.gm_add_effect
    Game.hit_check = _fc_game.gm_hit_check

    # ---- run_impl 与 CastContext host 方法的 C 版 ----
    _fc_game.set_runtime(CastContext, VM, VMError, isa.INPUTS)
    _fc_game.set_trm(isa.TRM_IMM, isa.TRM_FPTR)
    _run_impl_py = Game.run_impl
    Game.run_impl = _fc_game.gm_run_impl
    if not issubclass(CastContext, _fc_game.CtxMixin):
        CastContext.__bases__ = (_fc_game.CtxMixin,)
    _ctx_init_py = CastContext.__init__
    CastContext.__init__ = _fc_game.cx_init
    _ctx_atk_py = CastContext.atk
    _ctx_draw_py = CastContext.draw
    _ctx_trm_py = CastContext.trm
    _ctx_eff_crt_py = CastContext.eff_crt
    _ctx_eff_get_py = CastContext.eff_get
    _ctx_eff_clr_py = CastContext.eff_clr
    _ctx_on_ret_py = CastContext.on_ret
    _new_card_py = Game._new_card
    Game._new_card = _fc_game.gm_new_card
    CastContext.atk = _fc_game.cx_atk
    CastContext.draw = _fc_game.cx_draw
    CastContext.trm = _fc_game.cx_trm
    CastContext.eff_crt = _fc_game.cx_eff_crt
    CastContext.eff_get = _fc_game.cx_eff_get
    CastContext.eff_clr = _fc_game.cx_eff_clr
    CastContext.on_ret = _fc_game.cx_on_ret

    # ---- 第十一部分：Game 调度层（回合/行动/死亡/目标选择/参数解析/主循环）----
    _say_py = Game.say
    _team_label_py = Game.team_label
    _card_has_passive_py = Game._card_has_passive
    _req_ok_py = Game._req_ok
    _card_by_uid_py = Game._card_by_uid
    _choose_from_hand_py = Game._choose_from_hand
    _choose_enemy_targets_py = Game.choose_enemy_targets
    _choose_any_targets_py = Game.choose_any_targets
    _alloc_total_py = Game._alloc_total
    _resolve_args_py = Game._resolve_args
    _consume_effect_py = Game._consume_effect
    _gain_strange_energy_py = Game.gain_strange_energy
    _use_strange_energy_py = Game._use_strange_energy
    _gamble_times_py = Game._gamble_times
    _deck_weight_py = Game.deck_weight
    _gain_energy_py = Game._gain_energy
    _current_round_py = Game.current_round
    _handle_death_py = Game._handle_death
    _gilgamesh_on_death_py = Game._gilgamesh_on_death
    _try_bailu_revive_py = Game._try_bailu_revive
    _check_game_over_py = Game._check_game_over
    _mutate_hand_py = Game._mutate_hand
    _grant_extra_turn_py = Game.grant_extra_turn
    _save_turn_state_py = Game._save_turn_state
    _restore_turn_state_py = Game._restore_turn_state
    _begin_nested_extra_turn_py = Game._begin_nested_extra_turn
    _end_nested_extra_turn_py = Game._end_nested_extra_turn
    _run_nested_extra_turn_py = Game._run_nested_extra_turn
    _finish_nested_extra_turn_py = Game.finish_nested_extra_turn
    _form_tier_py = Game._form_tier
    _tick_turn_start_effects_py = Game._tick_turn_start_effects
    _auto_skills_py = Game._auto_skills
    _clear_effects_on_py = Game.clear_effects_on
    _do_basic_py = Game.do_basic
    _do_skill_py = Game.do_skill
    _do_ult_py = Game.do_ult
    _end_turn_py = Game.end_turn
    _advance_time_py = Game._advance_time
    _expire_av_effect_py = Game._expire_av_effect
    _next_actor_py = Game._next_actor
    _play_py = Game.play
    _take_turn_py = Game.take_turn
    _after_turn_py = Game._after_turn
    Game.say = _fc_game.gm_say
    Game.team_label = _fc_game.gm_team_label
    Game._card_has_passive = _fc_game.gm__card_has_passive
    Game._req_ok = _fc_game.gm__req_ok
    Game._card_by_uid = _fc_game.gm__card_by_uid
    Game._choose_from_hand = _fc_game.gm__choose_from_hand
    Game.choose_enemy_targets = _fc_game.gm_choose_enemy_targets
    Game.choose_any_targets = _fc_game.gm_choose_any_targets
    Game._alloc_total = _fc_game.gm__alloc_total
    Game._resolve_args = _fc_game.gm__resolve_args
    Game._consume_effect = _fc_game.gm__consume_effect
    Game.gain_strange_energy = _fc_game.gm_gain_strange_energy
    Game._use_strange_energy = _fc_game.gm__use_strange_energy
    Game._gamble_times = _fc_game.gm__gamble_times
    Game.deck_weight = _fc_game.gm_deck_weight
    Game._gain_energy = _fc_game.gm__gain_energy
    Game.current_round = _fc_game.gm_current_round
    Game._handle_death = _fc_game.gm__handle_death
    Game._gilgamesh_on_death = _fc_game.gm__gilgamesh_on_death
    Game._try_bailu_revive = _fc_game.gm__try_bailu_revive
    Game._check_game_over = _fc_game.gm__check_game_over
    Game._mutate_hand = _fc_game.gm__mutate_hand
    Game.grant_extra_turn = _fc_game.gm_grant_extra_turn
    Game._save_turn_state = _fc_game.gm__save_turn_state
    Game._restore_turn_state = _fc_game.gm__restore_turn_state
    Game._begin_nested_extra_turn = _fc_game.gm__begin_nested_extra_turn
    Game._end_nested_extra_turn = _fc_game.gm__end_nested_extra_turn
    Game._run_nested_extra_turn = _fc_game.gm__run_nested_extra_turn
    Game.finish_nested_extra_turn = _fc_game.gm_finish_nested_extra_turn
    Game._form_tier = _fc_game.gm__form_tier
    Game._tick_turn_start_effects = _fc_game.gm__tick_turn_start_effects
    Game._auto_skills = _fc_game.gm__auto_skills
    Game.clear_effects_on = _fc_game.gm_clear_effects_on
    Game.do_basic = _fc_game.gm_do_basic
    Game.do_skill = _fc_game.gm_do_skill
    Game.do_ult = _fc_game.gm_do_ult
    Game.end_turn = _fc_game.gm_end_turn
    Game._advance_time = _fc_game.gm__advance_time
    Game._expire_av_effect = _fc_game.gm__expire_av_effect
    Game._next_actor = _fc_game.gm__next_actor
    Game.play = _fc_game.gm_play
    Game.take_turn = _fc_game.gm_take_turn
    Game._after_turn = _fc_game.gm__after_turn

    # ---- 第十二部分：run_instant / status_lines / _scale_digits ----
    _run_instant_py = Game.run_instant
    Game.run_instant = _fc_game.gm_run_instant
    _status_lines_py = Game.status_lines
    Game.status_lines = _fc_game.gm_status_lines
    _scale_digits_py = Game._scale_digits
    Game._scale_digits = staticmethod(_fc_game.scale_digits_static)

    # ---- 第十三部分：Game.__init__ ----
    _game_init_py = Game.__init__
    Game.__init__ = _fc_game.gm_game_init
