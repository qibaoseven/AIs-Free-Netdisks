"""星穹牌局 · Tkinter 立绘卡牌 GUI。

灵魂：手牌是「9:22 竖版立绘卡牌」——每张牌就是一张角色立绘（assets/cards/<key>.png，
由 tools/fetch_card_art.py 从官方立绘裁出来）。点牌 → 选动作 → 选目标 → 出牌。

用法：
    python3 -m engine.gui
    python3 -m engine.gui --variant poverty --players 4 --ai strong --seed 42
"""
from __future__ import annotations

import argparse
import random
import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from PIL import Image, ImageDraw, ImageFont, ImageTk

from engine.assets import get_assets
from engine.engine import Game
from engine.ui import BaseUI
from engine.variants import VARIANTS, get_variant

ROOT = Path(__file__).resolve().parent.parent
CARD_DIR = ROOT / "assets" / "cards"
CARD_W, CARD_H = 108, 264          # 9:22 显示尺寸
BOSS_BG = "#0f1118"
PANEL_BG = "#171a24"
CARD_BG = "#1d2130"
ACCENT = "#ffd65a"
TEXT = "#e8eaf2"
MUTED = "#8b93a7"

FONT_FILE = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"

CJK_FAMILY = "Noto Sans CJK SC"


def _pick_font_family(root):
    """挑一个系统里存在的中文字体族（Linux: Noto/文泉驿；macOS: PingFang；Windows: 微软雅黑）。"""
    global CJK_FAMILY
    try:
        from tkinter import font as tkfont
        fams = set(tkfont.families(root))
    except Exception:
        return
    for name in ("Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC", "Hiragino Sans GB",
                 "Microsoft YaHei", "WenQuanYi Micro Hei", "Heiti SC", "SimHei"):
        if name in fams:
            CJK_FAMILY = name
            return


def F(size: int, weight: str = "normal"):
    return (CJK_FAMILY, size, weight) if weight != "normal" else (CJK_FAMILY, size)


AI_CHOICES = [
    ("弱", "weak"), ("贪心", "greedy"), ("强", "strong"),
    ("大师", "master"), ("推演", "rollout"), ("穷AI(神经网络+搜索)", "poverty"), ("穷NN(纯神经网络)", "poverty_nn"), ("神经网络", "nn"),
]


# ----------------------------------------------------------------------
# UI 适配：引擎的日志收进内存；人类需要选牌/选目标的地方由 GUI 负责（这里只做兜底）
# ----------------------------------------------------------------------
class _BufUI(BaseUI):
    def __init__(self):
        self.rng = random.Random(0)
        self.log: list[str] = []

    def say(self, text: str = "") -> None:
        for line in str(text).splitlines() or [""]:
            self.log.append(line)
        if len(self.log) > 800:
            self.log = self.log[-800:]

    def ask(self, options, prompt="请选择", allow_cancel=False):
        return 0 if options else None

    def ask_targets(self, names, count, prompt="选择目标"):
        return list(range(min(count, len(names))))

    def ask_cards(self, labels, count, prompt="选择手牌"):
        """超限弃牌等：按（星级, 能量）最低的弃。"""
        if not labels or count <= 0:
            return []
        def val(lbl: str):
            stars = 5 if "5★" in lbl else (4 if "4★" in lbl else 3)
            e = 0.0
            if "能量" in lbl:
                try:
                    e = float(lbl.split("能量")[1].split("%")[0])
                except Exception:
                    e = 0.0
            return (stars, e)
        order = sorted(range(len(labels)), key=lambda i: val(labels[i]))
        return order[:min(count, len(labels))]


# ----------------------------------------------------------------------
# 卡图缓存（9:22 立绘卡；缺图现场画一张占位）
# ----------------------------------------------------------------------
class CardArt:
    def __init__(self):
        self.cache: dict[tuple, ImageTk.PhotoImage] = {}
        self.missing: set[str] = set()

    def photo(self, key: str, name: str, elem: str, stars: int, w: int = CARD_W, h: int = CARD_H):
        ck = (key, w, h)
        if ck in self.cache:
            return self.cache[ck]
        p = CARD_DIR / f"{key}.png"
        if p.exists():
            im = Image.open(p).convert("RGB")
        else:
            self.missing.add(key)
            im = Image.new("RGB", (360, 880), (22, 24, 34))
            d = ImageDraw.Draw(im)
            for y in range(880):
                t = y / 880
                d.line([(0, y), (360, y)], fill=(int(40 + 60 * (1 - t)), int(45 + 50 * (1 - t)), int(80 + 90 * (1 - t))))
            font = ImageFont.truetype(FONT_FILE, 110) if Path(FONT_FILE).exists() else None
            d.text((180, 380), name[:1], font=font, fill=(255, 255, 255), anchor="mm")
            font2 = ImageFont.truetype(FONT_FILE, 44) if Path(FONT_FILE).exists() else None
            d.text((180, 560), name[:6], font=font2, fill=(255, 255, 255), anchor="mm")
        im = im.resize((w, h), Image.LANCZOS)
        ph = ImageTk.PhotoImage(im)
        self.cache[ck] = ph
        return ph


# ----------------------------------------------------------------------
# 主窗口
# ----------------------------------------------------------------------
class CardGameApp(tk.Tk):
    def __init__(self, opts=None):
        super().__init__()
        self.title("✦ 星穹牌局 · 立绘卡牌 ✦")
        self.configure(bg=BOSS_BG)
        self.geometry("1440x900")
        self.minsize(1180, 760)
        self.opts = opts
        self.opt_pick = _pick_font_family(self)
        self.art = CardArt()
        self.game: Game | None = None
        self.me = None
        self.ui = None
        self.human_uid: int | None = None
        self.human_action_taken = False
        self.waiting_human = False
        self._human_is_extra = False
        self._log_shown = 0
        self._turn_guard = 0
        self._max_turns = 4000
        self._last_hand_sig = None
        self._anim_running = False
        self._build_start_screen()

    # ------------------------------------------------------------------
    # 起始界面
    # ------------------------------------------------------------------
    def _build_start_screen(self):
        if getattr(self, "game_frame", None) is not None:
            self.game_frame.destroy()
            self.game_frame = None
        self.start_frame = tk.Frame(self, bg=BOSS_BG)
        self.start_frame.pack(fill="both", expand=True)
        tk.Label(self.start_frame, text="✦ 星穹牌局 ✦", font=F(42, "bold"),
                 fg=ACCENT, bg=BOSS_BG).pack(pady=(60, 6))
        tk.Label(self.start_frame, text="立绘卡牌 · SKL-32 引擎", font=F(16),
                 fg=MUTED, bg=BOSS_BG).pack()
        box = tk.Frame(self.start_frame, bg=PANEL_BG, highlightthickness=1, highlightbackground="#2c3347")
        box.pack(pady=28, ipadx=28, ipady=18)

        def row(r, text, widget):
            tk.Label(box, text=text, bg=PANEL_BG, fg=TEXT, font=F(13)).grid(
                row=r, column=0, sticky="e", padx=(10, 14), pady=8)
            widget.grid(row=r, column=1, sticky="w", padx=(0, 16), pady=8)

        self.var_var = tk.StringVar(value=(self.opts.variant if self.opts else "poverty"))
        vf = tk.Frame(box, bg=PANEL_BG)
        for vid, v in VARIANTS.items():
            tk.Radiobutton(vf, text=f"{v.name}（{v.desc}）", value=vid, variable=self.var_var,
                           bg=PANEL_BG, fg=TEXT, selectcolor="#2a3047", activebackground=PANEL_BG,
                           activeforeground=TEXT, font=F(11), anchor="w",
                           wraplength=620, justify="left").pack(anchor="w")
        row(0, "规则变体", vf)

        self.players_var = tk.IntVar(value=(self.opts.players if self.opts else 4))
        row(1, "总队伍数", tk.Spinbox(box, from_=2, to=12, textvariable=self.players_var, width=6,
                                     font=F(13), bg="#242a3d", fg=TEXT,
                                     buttonbackground="#2a3047", relief="flat"))

        self.ai_var = tk.StringVar(value=(self.opts.ai if self.opts else "strong"))
        cb = ttk.Combobox(box, textvariable=self.ai_var, state="readonly", width=18,
                          values=[x[0] for x in AI_CHOICES])
        cb.set(next((lbl for lbl, spec in AI_CHOICES if spec == self.ai_var.get()), AI_CHOICES[2][0]))
        self.ai_cb = cb
        row(2, "对手 AI", cb)

        self.seed_var = tk.StringVar(value=str(self.opts.seed) if self.opts and self.opts.seed is not None else "")
        row(3, "随机种子（留空随机）", tk.Entry(box, textvariable=self.seed_var, width=14, font=F(12),
                                             bg="#242a3d", fg=TEXT, insertbackground=TEXT, relief="flat"))

        tk.Button(box, text="开  始  对  局", command=self._start, font=F(16, "bold"),
                  bg=ACCENT, fg="#1a1a1a", activebackground="#ffe27a", relief="flat", padx=30, pady=8).grid(
            row=4, column=0, columnspan=2, pady=(16, 4))

        # 预览三张立绘卡
        pv = tk.Frame(self.start_frame, bg=BOSS_BG)
        pv.pack(pady=6)
        chars = get_assets()
        self._preview_imgs = []
        for key in ("firefly", "silverwolf", "kafka"):
            if key in chars.char_keys:
                info = chars.char(key)
                ph = self.art.photo(key, info["name"], info.get("type", ""), int(info.get("stars", 5)), 150, 366)
                self._preview_imgs.append(ph)
                tk.Label(pv, image=ph, bg=BOSS_BG, bd=0).pack(side="left", padx=12)

    # ------------------------------------------------------------------
    # 开局
    # ------------------------------------------------------------------
    def _start(self):
        ai_label = self.ai_cb.get()
        ai_spec = next((spec for lbl, spec in AI_CHOICES if lbl == ai_label), "strong")
        n = max(2, min(12, int(self.players_var.get())))
        seed_txt = self.seed_var.get().strip()
        seed = int(seed_txt) if seed_txt.isdigit() else random.randrange(1 << 30)
        variant = self.var_var.get()
        self.start_frame.destroy()

        self.ui = _BufUI()
        game = Game(assets=get_assets(), ui=self.ui, seed=seed, enemy_count=n - 1,
                    human_tids=[0], player_name="你", variant=variant)
        from ai.registry import ai_label as _lbl, make_agent_from_spec
        for i in range(1, n):
            t = game.teams[i]
            t.name = f"AI{i}·{_lbl(ai_spec)}"
            t.is_player = False
            game.controllers[t.tid] = make_agent_from_spec(ai_spec, seed=seed * 31 + i)
        game.turn_hooks[0] = self._on_human_turn_start
        self.game = game
        self.me = game.teams[0]
        self.human_uid = None
        self._log_shown = 0
        self._turn_guard = 0
        self._build_game_screen()
        self._refresh()
        self.after(60, self._advance)

    # ------------------------------------------------------------------
    # 游戏界面骨架
    # ------------------------------------------------------------------
    def _build_game_screen(self):
        if getattr(self, "game_frame", None) is not None:
            self.game_frame.destroy()
        f = tk.Frame(self, bg=BOSS_BG)
        f.pack(fill="both", expand=True)
        self.game_frame = f

        top = tk.Frame(f, bg=BOSS_BG)
        top.pack(fill="x", padx=10, pady=(8, 4))
        self.top_label = tk.Label(top, text="", bg=BOSS_BG, fg=ACCENT, font=F(15, "bold"))
        self.top_label.pack(side="left")
        tk.Button(top, text="新的一局", command=self._new_game, font=F(11),
                  bg="#2a3047", fg=TEXT, relief="flat", padx=10).pack(side="right", padx=4)
        self.end_btn = tk.Button(top, text="结 束 回 合 ⏎", command=self._human_end_turn,
                                 font=F(12, "bold"), bg="#3b7dff", fg="white",
                                 activebackground="#5a92ff", relief="flat", padx=14, pady=2)
        self.end_btn.pack(side="right", padx=4)

        body = tk.Frame(f, bg=BOSS_BG)
        body.pack(fill="both", expand=True, padx=10, pady=4)
        left = tk.Frame(body, bg=BOSS_BG)
        left.pack(side="left", fill="both", expand=True)
        right = tk.Frame(body, bg=PANEL_BG, width=420)
        right.pack(side="right", fill="y", padx=(8, 0))
        right.pack_propagate(False)

        # 队伍列表（可滚动）
        self.teams_canvas = tk.Canvas(left, bg=BOSS_BG, highlightthickness=0, height=220)
        self.teams_canvas.pack(fill="x")
        self.teams_inner = tk.Frame(self.teams_canvas, bg=BOSS_BG)
        self.teams_canvas.create_window((0, 0), window=self.teams_inner, anchor="nw")
        self.teams_inner.bind("<Configure>", lambda e: self.teams_canvas.configure(scrollregion=self.teams_canvas.bbox("all")))

        # 行动区（选中牌后出现按钮）
        self.action_frame = tk.Frame(left, bg=PANEL_BG, height=74)
        self.action_frame.pack(fill="x", pady=(6, 0))

        # 手牌区
        tk.Label(left, text=" 你 的 手 牌（点一张牌查看可用动作）", bg=BOSS_BG, fg=MUTED, anchor="w",
                 font=F(11)).pack(fill="x")
        hand_wrap = tk.Frame(left, bg=BOSS_BG)
        hand_wrap.pack(fill="both", expand=True)
        self.hand_canvas = tk.Canvas(hand_wrap, bg=BOSS_BG, highlightthickness=0, height=CARD_H + 16)
        self.hand_canvas.pack(side="left", fill="both", expand=True)
        sb = ttk.Scrollbar(hand_wrap, orient="horizontal", command=self.hand_canvas.xview)
        sb.pack(side="bottom", fill="x")
        self.hand_canvas.configure(xscrollcommand=sb.set)
        self.hand_inner = tk.Frame(self.hand_canvas, bg=BOSS_BG)
        self.hand_canvas.create_window((0, 0), window=self.hand_inner, anchor="nw")
        self.hand_inner.bind("<Configure>", lambda e: self.hand_canvas.configure(scrollregion=self.hand_canvas.bbox("all")))
        self.hand_canvas.bind("<MouseWheel>", self._wheel_hand)
        self.hand_canvas.bind("<Button-4>", lambda e: self.hand_canvas.xview_scroll(-2, "units"))
        self.hand_canvas.bind("<Button-5>", lambda e: self.hand_canvas.xview_scroll(2, "units"))

        # 右：日志
        tk.Label(right, text=" 战 斗 日 志", bg=PANEL_BG, fg=ACCENT, anchor="w",
                 font=F(12, "bold")).pack(fill="x", padx=4, pady=(6, 2))
        log_wrap = tk.Frame(right, bg=PANEL_BG)
        log_wrap.pack(fill="both", expand=True)
        self.log_text = tk.Text(log_wrap, bg="#10131c", fg=TEXT, relief="flat", wrap="word",
                                font=F(10), state="disabled", padx=6, pady=4)
        self.log_text.pack(side="left", fill="both", expand=True)
        lsb = ttk.Scrollbar(log_wrap, orient="vertical", command=self.log_text.yview)
        lsb.pack(side="right", fill="y")
        self.log_text.configure(yscrollcommand=lsb.set)
        self.log_text.tag_configure("hit", foreground="#ff7b7b")
        self.log_text.tag_configure("turn", foreground=ACCENT)

        self.status = tk.Label(f, text="", bg="#1b2030", fg=TEXT, anchor="w",
                               font=F(11), padx=10, pady=3)
        self.status.pack(fill="x", side="bottom")

    def _wheel_hand(self, e):
        self.hand_canvas.xview_scroll(int(-1 * (e.delta / 60)), "units")

    def _new_game(self):
        if getattr(self, "game_frame", None) is not None:
            self.game_frame.destroy()
            self.game_frame = None
        self.game = None
        self._build_start_screen()

    # ------------------------------------------------------------------
    # 游戏循环（人类回合由 hook 暂停，其余 AI 回合逐个推进）
    # ------------------------------------------------------------------
    def _advance(self):
        g = self.game
        if g is None:
            return
        if g.game_over or self._turn_guard >= self._max_turns:
            if not g.game_over:
                self.ui.say("达到最大回合数，平局。")
            self._refresh()
            self._show_finish()
            return
        team, is_extra = g._next_actor()
        if not team.alive:
            self.after(2, self._advance)
            return
        self._turn_guard += 1
        self.waiting_human = False
        if team.tid == 0:
            self._human_is_extra = is_extra
            g.take_turn(team, is_extra=is_extra)   # 触发 turn_hook → 置 waiting_human
            self._refresh()
            if not self.waiting_human and not g.game_over:
                self.after(20, self._advance)
            return
        # AI 回合
        self.status.configure(text=f"⏳ {team.name} 行动中…")
        self.update_idletasks()
        g.take_turn(team, is_extra=is_extra)
        self._refresh()
        self.after(4, self._advance)

    def _on_human_turn_start(self, game: Game, team):
        self.waiting_human = True
        self.human_uid = None
        self.human_action_taken = False
        label = "额外回合" if self._human_is_extra else "你的回合"
        self.status.configure(text=f"🎴 {label}：点手牌 → 选动作 → 选目标；打完点「结束回合」")

    def _human_end_turn(self):
        g = self.game
        if g is None or g.game_over or not self.waiting_human:
            return
        team = self.me
        self.waiting_human = False
        self.human_uid = None
        g.end_turn(team, is_extra=self._human_is_extra)
        self._refresh()
        if g.game_over:
            self._show_finish()
            return
        self.status.configure(text="")
        self.after(10, self._advance)

    def _show_finish(self):
        g = self.game
        if g.game_over and g.winner is not None:
            who = "🏆 你赢了！" if g.winner.tid == 0 else f"💀 {g.winner.name} 获胜"
        else:
            who = "🤝 平局"
        self.status.configure(text=who)
        self.top_label.configure(text=f"{who}")

    # ------------------------------------------------------------------
    # 人类行动
    # ------------------------------------------------------------------
    def _select_card(self, uid: int):
        if not self.waiting_human:
            return
        self.human_uid = None if self.human_uid == uid else uid
        self._refresh_actions()
        self._refresh_hand(force=True)

    def _card_by_uid(self, uid):
        for c in self.me.hand:
            if c.uid == uid:
                return c
        return None

    def _refresh_actions(self):
        for w in self.action_frame.winfo_children():
            w.destroy()
        if not self.waiting_human or self.human_uid is None:
            tk.Label(self.action_frame, text="  ", bg=PANEL_BG).pack()
            return
        g = self.game
        team = self.me
        card = self._card_by_uid(self.human_uid)
        if card is None:
            return
        kit = g.assets.kit(card.key)
        # 牌面信息
        info = tk.Frame(self.action_frame, bg=PANEL_BG)
        info.pack(side="left", padx=8, pady=4)
        cap = g.energy_cap(card)
        tk.Label(info, text=f"{card.name}  {card.elem}/{card.path} {card.stars}★  速度{card.speed()}  "
                            f"能量 {card.energy:.0f}/{cap}  已普攻{card.basic_used} 已战绩{card.skill_used}",
                 bg=PANEL_BG, fg=TEXT, anchor="w", font=F(11)).pack(anchor="w")
        desc = []
        for sname, sd in kit.get("skills", {}).items():
            desc.append(f"{sd.get('name', sname)}：{sd.get('desc', '')}")
        tk.Label(info, text=" ｜ ".join(desc)[:150] or "（白板：只有普攻）", bg=PANEL_BG, fg=MUTED, anchor="w",
                 font=F(9)).pack(anchor="w")

        btns = tk.Frame(self.action_frame, bg=PANEL_BG)
        btns.pack(side="left", padx=10)
        if g.basic_option(team, card) is not None:
            tk.Button(btns, text="普攻", command=lambda: self._do_family(card, "basic", ""),
                      bg="#3f8f5f", fg="white", relief="flat", font=F(11, "bold"), padx=10).pack(side="left", padx=3)
        for sname, sd in g.skill_options(team, card):
            tk.Button(btns, text=f"战绩·{sd.get('name', sname)}", command=lambda sn=sname: self._do_family(card, "skill", sn),
                      bg="#9a6d2a", fg="white", relief="flat", font=F(11, "bold"), padx=10).pack(side="left", padx=3)
        if g.ult_ready(team, card):
            tk.Button(btns, text="终结技", command=lambda: self._do_family(card, "ult", "ult"),
                      bg="#7a3fb0", fg="white", relief="flat", font=F(11, "bold"), padx=10).pack(side="left", padx=3)
        # 奇异能量投入
        tk.Label(btns, text="投入奇能", bg=PANEL_BG, fg=MUTED, font=F(10)).pack(side="left", padx=(14, 2))
        self.energy_var = tk.IntVar(value=0)
        tk.Spinbox(btns, from_=0, to=max(0, int(team.strange_energy) + 1), width=3, textvariable=self.energy_var,
                   font=F(11), bg="#242a3d", fg=TEXT, buttonbackground="#2a3047", relief="flat").pack(side="left")

    def _family_sd(self, card, kind: str, sname: str):
        g, team = self.game, self.me
        kit = g.assets.kit(card.key)
        if kind == "basic":
            return g.basic_option(team, card) or {}
        if kind == "ult":
            return kit.get("skills", {}).get("ult", {})
        for sn, sd in g.skill_options(team, card):
            if sn == sname:
                return sd
        return None

    def _do_family(self, card, kind: str, sname: str):
        if not self.waiting_human:
            return
        from ai.env import action_args_variants, target_combos
        g, team = self.game, self.me
        sd = self._family_sd(card, kind, sname)
        if not sd:
            return
        needs = int(sd.get("needs", 1 if kind == "basic" else 0))
        combos = target_combos(g, team, needs) if needs > 0 else [()]
        if not combos:
            self.status.configure(text="没有可选目标")
            return
        variants: list[tuple[tuple, tuple]] = []
        for combo in combos[:24]:
            tg = [g.team_by_tid(t) for t in combo]
            if kind == "basic":
                variants.append((combo, ()))
            else:
                for args in action_args_variants(g, team, card, sd, tg)[:8]:
                    variants.append((combo, args))
        if len(variants) == 1:
            self._fire(card, kind, sname, variants[0][0], variants[0][1])
        else:
            self._ask_variant(card, kind, sname, variants)

    def _ask_variant(self, card, kind, sname, variants):
        g = self.game
        dlg = tk.Toplevel(self)
        dlg.title("选择目标 / 参数")
        dlg.configure(bg=PANEL_BG)
        dlg.transient(self)
        try:
            self.update_idletasks()
            w, h = 520, 420
            x = self.winfo_rootx() + max(0, (self.winfo_width() - w) // 2)
            y = self.winfo_rooty() + max(0, (self.winfo_height() - h) // 2)
            dlg.geometry(f"{w}x{h}+{x}+{y}")
        except Exception:
            pass
        tk.Label(dlg, text=f"{card.name} · {sname or kind}：选择具体目标/参数", bg=PANEL_BG, fg=ACCENT,
                 font=F(12, "bold")).pack(padx=12, pady=8)
        lb = tk.Listbox(dlg, width=48, height=min(16, max(3, len(variants))), bg="#10131c", fg=TEXT,
                        font=F(11), activestyle="none", selectbackground="#3b7dff")
        lb.pack(padx=12, pady=4, fill="both", expand=True)
        for combo, args in variants:
            names = "+".join(g.team_by_tid(t).name for t in combo) if combo else "—"
            lb.insert("end", f"目标：{names}" + (f"   参数：{args}" if args else ""))
        lb.selection_set(0)

        def ok():
            sel = lb.curselection()
            idx = sel[0] if sel else 0
            combo, args = variants[idx]
            dlg.destroy()
            self._fire(card, kind, sname, combo, args)

        tk.Button(dlg, text="确定出牌", command=ok, bg=ACCENT, fg="#1a1a1a", relief="flat",
                  font=F(12, "bold"), padx=18, pady=4).pack(pady=8)
        lb.bind("<Double-Button-1>", lambda e: ok())
        dlg.grab_set()
        self.wait_window(dlg)

    def _fire(self, card, kind, sname, combo, args):
        from ai.env import Action, execute_action
        g, team = self.game, self.me
        try:
            ue = int(self.energy_var.get())
        except Exception:
            ue = 0
        act = Action(kind=kind, card_uid=card.uid, skill_name=(sname or ""), targets=tuple(combo),
                     args=tuple(args), label="", use_energy=ue)
        ok = execute_action(g, team, act)
        if not ok:
            self.status.configure(text="⚠ 这个动作现在放不出来（条件不满足）")
            return
        self.human_action_taken = True
        self.human_uid = None
        self._refresh()
        if g.game_over:
            self._show_finish()
            return
        self.status.configure(text="已出牌。可以继续出牌，或点「结束回合」。")

    # ------------------------------------------------------------------
    # 刷新界面
    # ------------------------------------------------------------------
    def _refresh(self):
        g = self.game
        if g is None:
            return
        cur = g.current_team
        v = g.variant
        self.top_label.configure(
            text=f"变体：{v.name}   回合 {self._turn_guard}   {'▶ ' + (cur.name if cur else '') + ' 行动' if cur else ''}")
        self._refresh_teams()
        self._refresh_hand(force=self._hand_sig() != self._last_hand_sig)
        self._refresh_actions()
        self._refresh_log()

    def _hand_sig(self):
        return tuple(c.uid for c in self.me.hand) if self.me else ()

    def _refresh_teams(self):
        for w in self.teams_inner.winfo_children():
            w.destroy()
        g = self.game
        cur = g.current_team
        for t in g.teams:
            alive = t.alive
            bg = "#1b2334" if t is cur else BOSS_BG
            fr = tk.Frame(self.teams_inner, bg=bg, highlightthickness=1,
                          highlightbackground=("#3b7dff" if t is cur else "#2c3347"))
            fr.pack(fill="x", pady=1, padx=2)
            mark = "▶" if t is cur else (" " if alive else "✝")
            name_col = ACCENT if t.tid == 0 else TEXT
            tk.Label(fr, text=f"{mark} {t.name}", bg=bg, fg=name_col, width=14, anchor="w",
                     font=F(11, "bold")).pack(side="left")
            tk.Label(fr, text=f"手牌 {len(t.hand):>2}/{t.hand_limit}", bg=bg, fg=TEXT, width=11, anchor="w",
                     font=F(10)).pack(side="left")
            sh = t.shield_total()
            tk.Label(fr, text=("盾" + str(sh)) if sh else "　", bg=bg, fg="#7fd6ff", width=4, anchor="w",
                     font=F(10)).pack(side="left")
            tk.Label(fr, text="战绩" + str(t.sp), bg=bg, fg="#ffb84d",
                     width=6, anchor="w", font=F(10)).pack(side="left")
            tk.Label(fr, text=f"速{t.speed():>2} 行动值{t.av:>6.1f}", bg=bg, fg=MUTED, width=17, anchor="w",
                     font=F(10)).pack(side="left")
            tk.Label(fr, text=f"奇能{t.strange_energy} k={t.gamble_k:.2f}", bg=bg, fg="#c8a0ff", width=15, anchor="w",
                     font=F(10)).pack(side="left")
            eff_txt = []
            for e in t.effects[:5]:
                meta = g.assets.effect_by_key.get(e.key, {})
                eff_txt.append(f"{meta.get('name', e.key)}{e.data}")
            tk.Label(fr, text=("阵亡" if not alive else " ".join(eff_txt))[:34], bg=bg, fg="#ff9a9a", anchor="w",
                     font=F(9)).pack(side="left", padx=4)

    def _refresh_hand(self, force=False):
        if not force and self._hand_sig() == self._last_hand_sig:
            # 只刷新选中态
            pass
        self._last_hand_sig = self._hand_sig()
        for w in self.hand_inner.winfo_children():
            w.destroy()
        if self.me is None:
            return
        for c in self.me.hand:
            sel = (c.uid == self.human_uid)
            fr = tk.Frame(self.hand_inner, bg=("#2a3550" if sel else CARD_BG),
                          highlightthickness=3, highlightbackground=(ACCENT if sel else "#2c3347"))
            fr.pack(side="left", padx=4, pady=4)
            ph = self.art.photo(c.key, c.name, c.elem, c.stars)
            lbl = tk.Label(fr, image=ph, bg=CARD_BG, bd=0)
            lbl.image = ph
            lbl.pack()
            cap = self.game.energy_cap(c)
            txt = f"{c.name}" + (f" ⚡{c.energy:.0f}/{cap}" if c.energy > 0 else "")
            nl = tk.Label(fr, text=txt[:13], bg=("#2a3550" if sel else CARD_BG), fg=(ACCENT if sel else TEXT),
                          font=F(10))
            nl.pack()
            for wgt in (fr, lbl, nl):
                wgt.bind("<Button-1>", lambda e, uid=c.uid: self._select_card(uid))

    def _refresh_log(self):
        lines = self.ui.log if self.ui else []
        if self._log_shown > len(lines):
            self._log_shown = 0
            self.log_text.configure(state="normal")
            self.log_text.delete("1.0", "end")
            self.log_text.configure(state="disabled")
        new = lines[self._log_shown:]
        if not new:
            return
        self.log_text.configure(state="normal")
        for ln in new:
            tag = "turn" if ("的回合" in ln or "额外回合" in ln) else ("hit" if "损牌" in ln or "赌命" in ln else "")
            self.log_text.insert("end", ln + "\n", tag)
        self.log_text.configure(state="disabled")
        self.log_text.see("end")
        self._log_shown = len(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="星穹牌局 Tkinter 立绘卡牌 GUI")
    ap.add_argument("--variant", default="poverty", help="规则变体 standard / poverty")
    ap.add_argument("--players", type=int, default=4, help="总队伍数 2-12")
    ap.add_argument("--ai", default="strong", help="对手 AI 规格（weak/greedy/strong/master/rollout/poverty/nn）")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--autostart", action="store_true", help="跳过开始菜单直接开局（调试用）")
    args = ap.parse_args(argv)
    app = CardGameApp(args)
    if args.autostart:
        app.after(100, app._start)
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())