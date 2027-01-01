"""SKL-32 v2 汇编器。

把现代语法的 ``.skl`` 汇编文本编译成 32 位定长指令序列。

语法速览::

    ; 行注释（; 或 //）
    .equ MAX = 5              ; 常量（也支持 .def）
    .func basic               ; 定义一个函数（块），入口名 = basic
    loop:                     ; 标签
        atk T1, 0+1+0         ; 损牌包 m+n+k
        draw SELF, 1          ; 摸牌
        trm SELF, ALL, IMM    ; 立即行动
        eff.crt T1, VULN, 30, 2
        add r0, #1, r0        ; 伪指令：立即数加法 → addi
        jz &r0, loop          ; 条件跳转（内存值为 0 则跳）
        mov #0, r0
        ret
    .end

操作数约定：
  * 目标掩码：SELF / T1 / T2 / T3 / AEM（敌方全体）/ ALL（含自己）/ 0-15，
    可用 ``|`` 组合，例如 ``T1|T3``。
  * 立即数写作 ``#5`` 或直接写数字；指针写作 ``&addr``（整数内存） / ``@addr``（浮点内存）。
  * 标签可作跳转目标，汇编器自动算相对 PC 的偏移。
  * 效果名由 ``data/effects.json`` 自动载入（也可以直接写 0-63 的数字）。
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from . import isa
from .isa import SklError

ROOT = Path(__file__).resolve().parent.parent

# 内置符号（大小写不敏感）
_BUILTIN_SYMBOLS: dict[str, int] = {
    **isa.TARGET_SYMBOLS,
    **isa.INPUTS,
    **isa.TRM_SCOPE,
    **isa.CLR_MODES,
    "PERM": 0,
}


def load_effect_symbols(path: str | os.PathLike | None = None) -> dict[str, int]:
    """从 effects.json 读取「效果 KEY → id」映射。"""
    p = Path(path) if path else ROOT / "data" / "effects.json"
    if not p.exists():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    out: dict[str, int] = {}
    items = data.values() if isinstance(data, dict) else data
    for item in items:
        if isinstance(item, dict) and "key" in item and "id" in item:
            out[str(item["key"]).upper()] = int(item["id"])
    return out


def _strip_comment(line: str) -> str:
    for token in (";", "//"):
        idx = line.find(token)
        if idx != -1:
            line = line[:idx]
    return line.strip()


def _split_operands(text: str) -> list[str]:
    if not text.strip():
        return []
    return [part.strip() for part in text.split(",")]


class _FuncBuilder:
    def __init__(self, name: str, filename: str):
        self.name = name
        self.filename = filename
        self.words: list[int | None] = []
        self.labels: dict[str, int] = {}
        # (index, kind, label, extra)
        self.fixups: list[tuple[int, str, str, tuple]] = []


class Assembler:
    def __init__(self, effects: dict[str, int] | None = None):
        self.effects = {k.upper(): v for k, v in (effects or {}).items()}
        self.equ: dict[str, int] = {}
        self.funcs: dict[str, list[int]] = {}

    # ---------------- symbol helpers ----------------
    def _sym(self, name: str) -> int | None:
        key = name.strip().upper()
        if key in self.equ:
            return self.equ[key]
        if key in self.effects:
            return self.effects[key]
        if key in _BUILTIN_SYMBOLS:
            return _BUILTIN_SYMBOLS[key]
        return None

    def _num(self, token: str) -> int:
        token = token.strip()
        try:
            return int(token, 0)
        except ValueError:
            pass
        val = self._sym(token)
        if val is not None:
            return val
        raise SklError(f"unknown symbol or bad number: {token!r}")

    def _addr(self, token: str) -> int:
        token = token.strip()
        if token.startswith("&") or token.startswith("@"):
            token = token[1:].strip()
        v = self._num(token)
        if not 0 <= v <= 255:
            raise SklError(f"address out of range 0-255: {token!r} -> {v}")
        return v

    def _is_imm(self, token: str) -> bool:
        t = token.strip()
        if t.startswith("#"):
            return True
        try:
            int(t, 0)
            return True
        except ValueError:
            return False

    def _imm(self, token: str) -> int:
        t = token.strip()
        if t.startswith("#"):
            t = t[1:].strip()
        return self._num(t)

    def _targets(self, token: str) -> int:
        token = token.strip()
        if not token:
            raise SklError("missing targets operand")
        parts = [p.strip() for p in token.replace("|", " ").split() if p.strip()]
        mask = 0
        for p in parts:
            key = p.upper()
            if key in isa.TARGET_SYMBOLS:
                mask |= isa.TARGET_SYMBOLS[key]
            elif key in self.equ:
                mask |= self.equ[key]
            else:
                try:
                    mask |= int(p, 0)
                except ValueError as exc:
                    raise SklError(f"bad target {p!r}") from exc
        if not 0 <= mask <= 15:
            raise SklError(f"target mask out of range: {token!r}")
        return mask

    def _effect(self, token: str) -> int:
        t = token.strip()
        key = t.upper()
        if key in self.effects:
            return self.effects[key]
        if key in self.equ:
            return self.equ[key]
        try:
            v = int(t, 0)
        except ValueError as exc:
            raise SklError(f"unknown effect {t!r} (not found in effects.json)") from exc
        if not 0 <= v <= isa.MAX_EFF_ID:
            raise SklError(f"effect id out of range: {v}")
        return v

    # ---------------- line compiler ----------------
    def _compile_line(self, mnemonic: str, operands: list[str], fb: _FuncBuilder, lineno: int) -> int | None:
        m = mnemonic.lower()
        idx = len(fb.words)

        def need(n: int):
            if len(operands) < n:
                raise SklError(f"line {lineno}: {m} expects {n} operands, got {len(operands)}")

        if m in ("atk", "atkp"):
            need(2)
            targets = self._targets(operands[0])
            pierce = m == "atkp" or any(
                o.strip().lower() in ("pierce", "p", "穿透") for o in operands[2:]
            )
            val = operands[1].strip()
            if val.startswith("&"):
                return isa.enc_atk(targets, ptr_addr=self._addr(val), pierce=pierce)
            if val.startswith("@"):
                raise SklError(f"line {lineno}: atk packet pointer must use &")
            parts = [p.strip() for p in val.split("+")]
            if len(parts) != 3:
                raise SklError(f"line {lineno}: atk value must be m+n+k or &addr, got {val!r}")
            m_, n_, k_ = (self._num(p) for p in parts)
            return isa.enc_atk(targets, m_, n_, k_, pierce=pierce)

        if m == "draw":
            need(2)
            targets = self._targets(operands[0])
            val = operands[1].strip()
            if val.startswith("&"):
                return isa.enc_draw(targets, ptr_addr=self._addr(val))
            return isa.enc_draw(targets, count=self._num(val))

        if m == "trm":
            need(3)
            scope_key = operands[0].strip().upper()
            scope = isa.TRM_SCOPE[scope_key] if scope_key in isa.TRM_SCOPE else self._num(operands[0])
            sel_tok = operands[1].strip()
            selector = 15 if sel_tok.upper() == "ALL" else self._num(sel_tok)
            val = operands[2].strip()
            if val.upper() == "IMM":
                return isa.enc_trm(scope, selector, isa.TRM_IMM, 0)
            if val.startswith("&"):
                return isa.enc_trm(scope, selector, isa.TRM_IPTR, self._addr(val))
            if val.startswith("@"):
                return isa.enc_trm(scope, selector, isa.TRM_FPTR, self._addr(val))
            return isa.enc_trm(scope, selector, isa.TRM_LIT, self._num(val))

        if m in ("eff.crt", "effcrt", "crt"):
            need(2)
            targets = self._targets(operands[0])
            eid = self._effect(operands[1])
            data_tok = operands[2].strip() if len(operands) > 2 and operands[2].strip() else "0"
            dur_tok = operands[3].strip() if len(operands) > 3 and operands[3].strip() else "0"
            duration = self._num(dur_tok)
            if data_tok.startswith("&"):
                return isa.enc_eff_crt(targets, eid, duration=duration, data_addr=self._addr(data_tok))
            return isa.enc_eff_crt(targets, eid, data=self._num(data_tok), duration=duration)

        if m in ("eff.get", "effget", "get"):
            need(2)
            return isa.enc_eff_get(self._effect(operands[0]), self._addr(operands[1]))

        if m in ("eff.clr", "effclr", "clr"):
            need(2)
            mode_key = operands[0].strip().upper()
            mode = isa.CLR_MODES[mode_key] if mode_key in isa.CLR_MODES else self._num(operands[0])
            targets = self._targets(operands[1])
            eid = self._effect(operands[2]) if len(operands) > 2 and operands[2].strip() else 0
            return isa.enc_eff_clr(mode, targets, eid)

        if m == "jz":
            need(2)
            cond_tok = operands[0].strip()
            is_ptr = cond_tok.startswith("&")
            cond = self._addr(cond_tok) if is_ptr else self._num(cond_tok) & 0xFF
            fb.fixups.append((idx, "jz", operands[1].strip(), (is_ptr, cond)))
            fb.words.append(None)
            return None

        if m == "jmp":
            need(1)
            fb.fixups.append((idx, "jmp", operands[0].strip(), ()))
            fb.words.append(None)
            return None

        if m in isa.ALU_BY_NAME:
            need(3)
            opcode = isa.ALU_BY_NAME[m]
            a_tok, b_tok, d_tok = operands[0].strip(), operands[1].strip(), operands[2].strip()
            a = self._addr(a_tok)
            dst = self._addr(d_tok)
            if b_tok.startswith("#"):
                imm = self._imm(b_tok)
                if opcode == isa.ADD:
                    return isa.enc_addi(a, imm, dst)
                if opcode == isa.SUB:
                    return isa.enc_addi(a, -imm, dst)
                raise SklError(
                    f"line {lineno}: '{m}' 的第 2 操作数不能是立即数（仅 add/sub 支持 #imm）；"
                    f"请先用 mov #{imm}, <tmp> 再执行 {m}"
                )
            b = self._addr(b_tok)
            return isa.enc_alu(opcode, a, b, dst)

        if m == "mov":
            need(2)
            src_tok, dst_tok = operands[0].strip(), operands[1].strip()
            if src_tok.startswith("#"):
                return isa.enc_movi(self._imm(src_tok), self._addr(dst_tok))
            return isa.enc_movr(self._addr(src_tok), self._addr(dst_tok))

        if m == "addi":
            need(3)
            return isa.enc_addi(self._addr(operands[0]), self._imm(operands[1]), self._addr(operands[2]))

        if m == "floor":
            need(2)
            return isa.enc_floor(self._addr(operands[0]), self._addr(operands[1]))

        if m == "rand":
            need(1)
            return isa.enc_rand(self._addr(operands[0]))

        if m == "ret":
            return isa.enc_ret()

        if m == "nop":
            return isa.enc_nop()

        if m == "word":
            need(1)
            return self._num(operands[0]) & 0xFFFFFFFF

        raise SklError(f"line {lineno}: unknown instruction {mnemonic!r}")

    # ---------------- public API ----------------
    def assemble(self, source: str, filename: str = "<string>") -> dict[str, list[int]]:
        self.equ = {}
        self.funcs = {}
        order: list[_FuncBuilder] = []
        current: _FuncBuilder | None = None

        for lineno, raw in enumerate(source.splitlines(), start=1):
            line = _strip_comment(raw)
            if not line:
                continue
            try:
                while True:
                    head, sep, rest = line.partition(":")
                    if sep and head.strip() and " " not in head.strip() and not head.strip().startswith("."):
                        if current is None:
                            raise SklError(f"line {lineno}: label outside of .func")
                        label = head.strip()
                        if label in current.labels:
                            raise SklError(f"line {lineno}: duplicate label {label!r}")
                        current.labels[label] = len(current.words)
                        line = rest.strip()
                        if not line:
                            break
                        continue
                    break
                if not line:
                    continue

                if line.startswith("."):
                    parts = line.split(None, 1)
                    directive = parts[0].lower()
                    arg = parts[1].strip() if len(parts) > 1 else ""
                    if directive in (".equ", ".def", ".set"):
                        normalized = arg.replace("=", ",")
                        name, _, val = normalized.partition(",")
                        if not val:
                            bits = normalized.split()
                            if len(bits) >= 2:
                                name, val = bits[0], bits[1]
                        self.equ[name.strip().upper()] = self._num(val.strip())
                        continue
                    if directive in (".func", ".block", ".entry"):
                        if current is not None:
                            self._finish(current, order)
                        fname = arg.strip().split(",")[0].strip()
                        if not fname:
                            raise SklError(f"line {lineno}: .func needs a name")
                        if any(f.name == fname for f in order):
                            raise SklError(f"line {lineno}: duplicate function {fname!r}")
                        current = _FuncBuilder(fname, filename)
                        continue
                    if directive == ".end":
                        if current is not None:
                            self._finish(current, order)
                            current = None
                        continue
                    if directive == ".word":
                        if current is None:
                            raise SklError(f"line {lineno}: .word outside of .func")
                        for tok in arg.split(","):
                            current.words.append(self._num(tok) & 0xFFFFFFFF)
                        continue
                    raise SklError(f"line {lineno}: unknown directive {directive!r}")

                if current is None:
                    raise SklError(f"line {lineno}: instruction outside of .func")

                parts = line.split(None, 1)
                mnemonic = parts[0]
                operands = _split_operands(parts[1] if len(parts) > 1 else "")
                word = self._compile_line(mnemonic, operands, current, lineno)
                if word is not None:
                    current.words.append(word)
            except SklError as exc:
                msg = str(exc)
                if not msg.startswith("line "):
                    msg = f"line {lineno}: {msg}"
                raise SklError(f"{filename}: {msg}") from None

        if current is not None:
            self._finish(current, order)

        return {name: list(words) for name, words in self.funcs.items()}

    def _finish(self, fb: _FuncBuilder, order: list[_FuncBuilder]) -> None:
        order.append(fb)
        for idx, kind, label, extra in fb.fixups:
            if label not in fb.labels:
                raise SklError(f"{fb.filename}: {fb.name}: unknown label {label!r}")
            offset = fb.labels[label] - idx
            if kind == "jz":
                is_ptr, cond = extra
                fb.words[idx] = isa.enc_jz(is_ptr, cond, offset)
            else:
                fb.words[idx] = isa.enc_jmp(offset)
        self.funcs[fb.name] = [w if w is not None else 0 for w in fb.words]


def assemble(source: str, filename: str = "<string>", effects: dict[str, int] | None = None) -> dict[str, list[int]]:
    if effects is None:
        effects = load_effect_symbols()
    return Assembler(effects).assemble(source, filename=filename)


def assemble_file(path: str | os.PathLike, effects: dict[str, int] | None = None) -> dict[str, list[int]]:
    p = Path(path)
    if effects is None:
        effects = load_effect_symbols()
    return assemble(p.read_text(encoding="utf-8"), filename=str(p), effects=effects)