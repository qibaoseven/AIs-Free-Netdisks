"""SKL-32 v2 反汇编器：把 .skl 二进制还原成可读的现代汇编文本。"""

from __future__ import annotations

from pathlib import Path

from . import isa
from .binary import load_program, unpack_program
from .isa import Instruction, SklError


def _eff_names(effects: dict[int, str] | None) -> dict[int, str]:
    return effects or {}


def disassemble_program(program: dict[str, list[int]], eff_names: dict[int, str] | None = None) -> str:
    names = _eff_names(eff_names)
    lines: list[str] = []
    for func_name, words in program.items():
        lines.append(f"\n.func {func_name}")
        # 收集需要落标签的目标下标（jz / jmp 的相对偏移）
        targets: set[int] = set()
        decoded: list[Instruction] = []
        for i, w in enumerate(words):
            ins = isa.decode_word(w, names)
            decoded.append(ins)
            if ins.opcode == isa.JZ:
                offset = isa._signed(w & 0x3FFFF, 18)
                targets.add(i + offset)
            elif ins.opcode == isa.JMP:
                offset = isa._signed(w & 0x3FFFFF, 22)
                targets.add(i + offset)
        for i, ins in enumerate(decoded):
            if i in targets:
                lines.append(f"  L{i}:")
            text = ins.text
            if ins.opcode == isa.JZ:
                offset = isa._signed(ins.word & 0x3FFFF, 18)
                text = text.rsplit(",", 1)[0] + f", L{i + offset}" if i + offset in targets else text
            elif ins.opcode == isa.JMP:
                offset = isa._signed(ins.word & 0x3FFFFF, 22)
                text = f"jmp L{i + offset}" if i + offset in targets else text
            lines.append(f"  {text}")
        lines.append(".end")
    return "\n".join(lines).strip() + "\n"


def disassemble_file(path: str | Path, eff_names: dict[int, str] | None = None) -> str:
    return disassemble_program(load_program(path), eff_names)


def format_hex(program: dict[str, list[int]]) -> str:
    """输出十六进制 dump（调试用）。"""
    out = []
    for name, words in program.items():
        out.append(f"; {name} ({len(words)} words)")
        for i in range(0, len(words), 4):
            chunk = words[i:i + 4]
            out.append(f"  {i:04d}: " + " ".join(f"{w:08X}" for w in chunk))
    return "\n".join(out) + "\n"


__all__ = ["disassemble_program", "disassemble_file", "format_hex", "SklError"]