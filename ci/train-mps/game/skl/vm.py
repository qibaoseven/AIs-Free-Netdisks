"""SKL-32 v2 运行器（虚拟机）。

VM 本身不关心游戏规则：它只负责取指、算数、读写 256 格内存，并把「出牌 / 摸牌 / 行动值 /
效果」这些事通过 ``host`` 回调交给引擎（``engine``）。同一份 VM 也可以挂一个模拟 host
做单元测试或离线推演。
"""

from __future__ import annotations

import math
import random
import struct
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from . import isa
from .isa import SklError


class VMError(SklError):
    """运行期错误（非法指令、越界、步数超限、除零等）。"""


try:                      # C 加速解释循环（_fastclone.c → fastbuild.load()）；不可用则用下面的纯 Python 版
    import fastbuild as _fastbuild
    _FC = _fastbuild.load()
except Exception:         # pragma: no cover
    _FC = None
if _FC is not None:
    _FC.set_vm_error(VMError)
    _fc_reset_scratch = _FC.reset_scratch if hasattr(_FC, "reset_scratch") else None
else:
    _fc_reset_scratch = None


# ---------------------------------------------------------------------------
# 结果张量：引擎从中读取实际发生的操作（调试 / 单元测试用）
# ---------------------------------------------------------------------------
@dataclass
class TraceRecord:
    op: str
    args: dict[str, Any] = field(default_factory=dict)


class Host(Protocol):
    mem: list  # 256 格内存（由 VM 持有，host 可以访问）

    def atk(self, targets: int, m: int, n: int, k: int, pierce: bool) -> None: ...
    def draw(self, targets: int, count: int) -> None: ...
    def trm(self, scope: int, selector: int, kind: int, value: Any) -> None: ...
    def eff_crt(self, targets: int, eid: int, data: int, duration: int) -> None: ...
    def eff_get(self, eid: int) -> int: ...
    def eff_clr(self, mode: int, targets: int, eid: int) -> None: ...
    def on_ret(self) -> None: ...


# 一个“只是记录调用”的 host，方便测试汇编逻辑
class RecordingHost:
    def __init__(self):
        self.mem: list = [0] * isa.MEM_SIZE
        self.calls: list[TraceRecord] = []

    def atk(self, targets, m, n, k, pierce):
        self.calls.append(TraceRecord("atk", dict(targets=targets, m=m, n=n, k=k, pierce=pierce)))

    def draw(self, targets, count):
        self.calls.append(TraceRecord("draw", dict(targets=targets, count=count)))

    def trm(self, scope, selector, kind, value):
        self.calls.append(TraceRecord("trm", dict(scope=scope, selector=selector, kind=kind, value=value)))

    def eff_crt(self, targets, eid, data, duration):
        self.calls.append(TraceRecord("eff_crt", dict(targets=targets, eid=eid, data=data, duration=duration)))

    def eff_get(self, eid):
        self.calls.append(TraceRecord("eff_get", dict(eid=eid)))
        return 0

    def eff_clr(self, mode, targets, eid):
        self.calls.append(TraceRecord("eff_clr", dict(mode=mode, targets=targets, eid=eid)))

    def on_ret(self):
        self.calls.append(TraceRecord("ret"))


def _to_int(v: Any) -> int:
    if isinstance(v, float):
        return int(v)
    return int(v)


class VM:
    def __init__(self, mem: list[int | float] | None = None, host: Any = None,
                 rng: random.Random | None = None, step_limit: int = 200_000,
                 trace: list[str] | None = None):
        self.mem: list = mem if mem is not None else [0] * isa.MEM_SIZE
        if len(self.mem) != isa.MEM_SIZE:
            raise VMError("memory must have 256 cells")
        self.host = host
        if host is not None and getattr(host, "mem", None) is None:
            host.mem = self.mem
        self.rng = rng or random.Random()
        self.step_limit = step_limit
        self.trace = trace

    # ------------------------------------------------------------------
    def reset_scratch(self) -> None:
        if _fc_reset_scratch is not None:
            _fc_reset_scratch(self.mem)
            return
        for a in range(isa.MEM_SCRATCH_START, isa.MEM_SCRATCH_END):
            self.mem[a] = 0

    def run(self, code: list[int], entry: int = 0, clear_scratch: bool = True) -> None:
        """从 ``entry`` 开始执行，直到 ``ret`` 或越界。"""
        if self.host is None:
            raise VMError("VM has no host")
        if clear_scratch:
            self.reset_scratch()
        self.host.mem = self.mem
        if _FC is not None and self.trace is None:
            _FC.vm_run(code, self.mem, self.host, int(self.step_limit), int(entry), self.rng)
            return
        mem = self.mem
        n_code = len(code)
        pc = entry
        steps = 0
        while True:
            steps += 1
            if steps > self.step_limit:
                raise VMError(f"step limit exceeded ({self.step_limit}) at pc={pc}")
            if pc < 0 or pc >= n_code:
                self.host.on_ret()
                return
            word = code[pc] & 0xFFFFFFFF
            opcode = word >> 27
            if self.trace is not None:
                self.trace.append(f"{pc:04d}: {isa.decode_word(word).text}")
            pc += 1

            if opcode == isa.ATK:
                targets = (word >> 23) & 0xF
                pierce = bool((word >> 21) & 1)
                if (word >> 22) & 1:
                    addr = word & 0xFF
                    m = _to_int(mem[addr])
                    n = _to_int(mem[(addr + 1) & 0xFF])
                    k = _to_int(mem[(addr + 2) & 0xFF])
                else:
                    m = word & 0x7F
                    n = (word >> 7) & 0x7F
                    k = (word >> 14) & 0x7F
                self.host.atk(targets, m, n, k, pierce)
            elif opcode == isa.DRAW:
                targets = (word >> 23) & 0xF
                if (word >> 22) & 1:
                    count = _to_int(mem[word & 0xFF])
                else:
                    count = word & 0x7F
                self.host.draw(targets, count)
            elif opcode == isa.TRM:
                scope = (word >> 25) & 0x3
                selector = (word >> 21) & 0xF
                kind = (word >> 19) & 0x3
                payload = word & 0x7FFFF
                if kind == isa.TRM_LIT:
                    value = isa._signed(payload, 19)
                elif kind == isa.TRM_IPTR:
                    value = mem[payload]
                elif kind == isa.TRM_FPTR:
                    value = float(mem[payload])
                else:
                    value = None
                self.host.trm(scope, selector, kind, value)
            elif opcode == isa.EFF_CRT:
                targets = (word >> 23) & 0xF
                eid = (word >> 15) & 0x7F
                duration = word & 0x7F
                data = (word >> 7) & 0xFF
                if (word >> 22) & 1:
                    data = _to_int(mem[data])
                self.host.eff_crt(targets, eid, data, duration)
            elif opcode == isa.EFF_GET:
                eid = (word >> 20) & 0x7F
                slot = (word >> 12) & 0xFF
                mem[slot] = int(self.host.eff_get(eid))
            elif opcode == isa.EFF_CLR:
                mode = (word >> 25) & 0x3
                targets = (word >> 21) & 0xF
                eid = (word >> 14) & 0x7F
                self.host.eff_clr(mode, targets, eid)
            elif opcode == isa.JZ:
                is_ptr = (word >> 26) & 1
                cond = (word >> 18) & 0xFF
                offset = isa._signed(word & 0x3FFFF, 18)
                val = mem[cond] if is_ptr else cond
                if val == 0:
                    pc = (pc - 1) + offset
            elif opcode == isa.JMP:
                offset = isa._signed(word & 0x3FFFFF, 22)
                pc = (pc - 1) + offset
            elif opcode in isa.ALU_OPS:
                a = (word >> 19) & 0xFF
                b = (word >> 11) & 0xFF
                dst = (word >> 3) & 0xFF
                mem[dst] = self._alu(opcode, mem[a], mem[b], pc - 1)
            elif opcode == isa.MOVI:
                imm = isa._signed((word >> 11) & 0xFFFF, 16)
                mem[word & 0xFF] = imm
            elif opcode == isa.MOVR:
                src = (word >> 19) & 0xFF
                dst = (word >> 11) & 0xFF
                mem[dst] = mem[src]
            elif opcode == isa.ADDI:
                a = (word >> 19) & 0xFF
                imm = isa._signed((word >> 11) & 0xFF, 8)
                dst = word & 0xFF
                val = mem[a] + imm
                mem[dst] = val
            elif opcode == isa.FLOOR:
                src = (word >> 19) & 0xFF
                dst = (word >> 11) & 0xFF
                mem[dst] = int(mem[src])
            elif opcode == isa.RAND:
                dst = word & 0xFF
                mem[dst] = self.rng.randrange(1000)  # 千分位随机数 0-999
            elif opcode == isa.RET:
                self.host.on_ret()
                return
            elif opcode == isa.NOP:
                pass
            else:
                raise VMError(f"illegal opcode 0x{opcode:02X} at pc={pc - 1}")

    # ------------------------------------------------------------------
    @staticmethod
    def _alu(opcode: int, a: Any, b: Any, pc: int) -> Any:
        try:
            if opcode == isa.ADD:
                return a + b
            if opcode == isa.SUB:
                return a - b
            if opcode == isa.MUL:
                return a * b
            if opcode == isa.DIV:
                if b == 0:
                    raise VMError(f"division by zero at pc={pc}")
                return a / b
            if opcode == isa.POW:
                return a ** b
            if opcode == isa.LOG10:
                if a <= 0:
                    raise VMError(f"log10 of non-positive at pc={pc}")
                return math.log10(a)
            if opcode == isa.LN:
                if a <= 0:
                    raise VMError(f"ln of non-positive at pc={pc}")
                return math.log(a)
            if opcode == isa.GT:
                return 1 if a > b else 0
            if opcode == isa.GE:
                return 1 if a >= b else 0
            if opcode == isa.LT:
                return 1 if a < b else 0
            if opcode == isa.LE:
                return 1 if a <= b else 0
            if opcode == isa.EQ:
                return 1 if a == b else 0
            if opcode == isa.NE:
                return 1 if a != b else 0
        except OverflowError as exc:  # 幂运算爆炸
            raise VMError(f"numeric overflow at pc={pc}: {exc}") from exc
        raise VMError(f"bad alu opcode {opcode}")


# ---------------------------------------------------------------------------
# 便捷函数
# ---------------------------------------------------------------------------
def run_function(code: list[int], entry: int, host: Any, mem: list | None = None,
                 rng: random.Random | None = None) -> VM:
    vm = VM(mem=mem, host=host, rng=rng)
    vm.run(code, entry)
    return vm