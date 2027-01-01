"""交互层：ConsoleUI 给真人玩家用；SilentUI / AutoUI 给 AI、测试、随机推演用。"""

from __future__ import annotations

import random
import sys


class UIError(Exception):
    pass


class BaseUI:
    def say(self, text: str = "") -> None:  # 日志
        pass

    def ask(self, options: list[str], prompt: str = "请选择", allow_cancel: bool = False) -> int | None:
        return 0 if options else None

    def ask_targets(self, names: list[str], count: int, prompt: str = "选择目标") -> list[int]:
        """从 names 里不重复地选 min(count, len(names)) 个（R22：人少时只选那么多）。"""
        if not names:
            return []
        return list(range(min(count, len(names))))

    def ask_cards(self, labels: list[str], count: int, prompt: str = "选择手牌") -> list[int]:
        """从 labels（长度=手牌数）里选 count 个不重复下标。"""
        if not labels or count <= 0:
            return []
        return list(range(min(count, len(labels))))


class SilentUI(BaseUI):
    """不打印任何东西。"""

    def __init__(self, rng: random.Random | None = None):
        self.rng = rng or random.Random(0)
        self.log: list[str] = []

    def say(self, text: str = "") -> None:
        self.log.append(text)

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


class ConsoleUI(BaseUI):
    def __init__(self, rng: random.Random | None = None):
        self.rng = rng or random.Random()

    def say(self, text: str = "") -> None:
        print(text)
        sys.stdout.flush()

    def _read(self, prompt: str) -> str:
        try:
            return input(prompt)
        except (EOFError, KeyboardInterrupt):
            return ""

    def ask(self, options, prompt="请选择", allow_cancel=False):
        if not options:
            return None
        for i, opt in enumerate(options, 1):
            print(f"  [{i}] {opt}")
        hint = "（直接回车=取消）" if allow_cancel else ""
        while True:
            raw = self._read(f"{prompt}{hint}> ").strip()
            if raw == "" and allow_cancel:
                return None
            if raw == "":
                return 0
            try:
                idx = int(raw) - 1
            except ValueError:
                print("请输入编号数字")
                continue
            if 0 <= idx < len(options):
                return idx
            print(f"编号需在 1-{len(options)} 之间")

    def ask_targets(self, names, count, prompt="选择目标"):
        """不重复选择；目标不足时只选 len(names) 个（R22）。"""
        if not names:
            return []
        count = min(count, len(names))
        if count >= len(names):
            # 全选即可，不必逐个询问
            return list(range(len(names)))
        chosen: list[int] = []
        for k in range(count):
            avail = [i for i in range(len(names)) if i not in chosen]
            print(f"  可选目标：" + "  ".join(f"[{i + 1}] {names[i]}" for i in avail))
            while True:
                raw = self._read(f"{prompt}（第 {k + 1}/{count} 个，输入编号，回车=随机）> ").strip()
                if raw == "":
                    chosen.append(self.rng.choice(avail))
                    break
                try:
                    idx = int(raw) - 1
                except ValueError:
                    print("请输入编号数字")
                    continue
                if idx in chosen:
                    print("该目标已选过")
                    continue
                if 0 <= idx < len(names):
                    chosen.append(idx)
                    break
                print(f"编号需在 1-{len(names)} 之间")
        return chosen

    def ask_cards(self, labels, count, prompt="选择手牌"):
        if not labels or count <= 0:
            return []
        count = min(count, len(labels))
        print("  手牌：" + "  ".join(f"[{i + 1}] {lbl}" for i, lbl in enumerate(labels)))
        chosen: list[int] = []
        while len(chosen) < count:
            need = count - len(chosen)
            raw = self._read(f"{prompt}（还需 {need} 张，输入编号，可空格分隔多个，回车=随机补足）> ").strip()
            if raw == "":
                pool = [i for i in range(len(labels)) if i not in chosen]
                self.rng.shuffle(pool)
                chosen.extend(pool[:need])
                break
            parts = raw.replace(",", " ").split()
            ok = True
            for p in parts:
                try:
                    idx = int(p) - 1
                except ValueError:
                    print(f"「{p}」不是数字编号")
                    ok = False
                    break
                if not 0 <= idx < len(labels):
                    print(f"编号 {p} 超出范围 1-{len(labels)}")
                    ok = False
                    break
                if idx in chosen:
                    print(f"编号 {p} 已选过")
                    ok = False
                    break
                chosen.append(idx)
            if ok and len(chosen) < count:
                continue
        return chosen[:count]


class AutoUI(SilentUI):
    """测试用：输出收集到 log，不阻塞。"""
    pass