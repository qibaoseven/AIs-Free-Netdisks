"""SKL-32 v2 二进制容器：pack / unpack（大端 32 位字）。"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

from . import isa
from .isa import SklError


def pack_program(program: dict[str, list[int]]) -> bytes:
    """把 {entry_name: [words...]} 打包成 SKL2 容器字节流。"""
    names = list(program.keys())
    codes = [program[n] for n in names]
    offset = 0
    entry_rows = []
    for name, code in zip(names, codes):
        raw_name = name.encode("utf-8")
        if len(raw_name) > 255:
            raise SklError(f"entry name too long: {name!r}")
        entry_rows.append((raw_name, offset, len(code)))
        offset += len(code)

    flat: list[int] = []
    for code in codes:
        flat.extend(w & 0xFFFFFFFF for w in code)
    code_bytes = b"".join(struct.pack(">I", w) for w in flat)
    crc = zlib.crc32(code_bytes) & 0xFFFFFFFF

    out = bytearray()
    out += isa.MAGIC
    out += struct.pack(">HH", isa.VERSION, len(names))
    for raw_name, start, length in entry_rows:
        out += struct.pack(">B", len(raw_name)) + raw_name + struct.pack(">II", start, length)
    out += struct.pack(">I", len(flat))
    out += code_bytes
    out += struct.pack(">I", crc)
    return bytes(out)


def unpack_program(blob: bytes) -> dict[str, list[int]]:
    if len(blob) < 12 or blob[:4] != isa.MAGIC:
        raise SklError("not a SKL2 file (bad magic)")
    version, entry_count = struct.unpack_from(">HH", blob, 4)
    if version != isa.VERSION:
        raise SklError(f"unsupported SKL version {version}")
    pos = 8
    entries: list[tuple[str, int, int]] = []
    for _ in range(entry_count):
        name_len = blob[pos]
        pos += 1
        name = blob[pos:pos + name_len].decode("utf-8")
        pos += name_len
        start, length = struct.unpack_from(">II", blob, pos)
        pos += 8
        entries.append((name, start, length))
    (word_count,) = struct.unpack_from(">I", blob, pos)
    pos += 4
    code_bytes = blob[pos:pos + word_count * 4]
    pos += word_count * 4
    if len(code_bytes) != word_count * 4:
        raise SklError("truncated code section")
    (crc,) = struct.unpack_from(">I", blob, pos) if pos + 4 <= len(blob) else (None,)
    if crc is not None and (zlib.crc32(code_bytes) & 0xFFFFFFFF) != crc:
        raise SklError("checksum mismatch (corrupted .skl)")
    words = list(struct.unpack(f">{word_count}I", code_bytes)) if word_count else []
    program: dict[str, list[int]] = {}
    for name, start, length in entries:
        program[name] = words[start:start + length]
    return program


def save_program(path: str | Path, program: dict[str, list[int]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(pack_program(program))


def load_program(path: str | Path) -> dict[str, list[int]]:
    return unpack_program(Path(path).read_bytes())