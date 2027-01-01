"""SKL-32 v2 —— 指令集定义（编码 / 解码的唯一事实来源）。

设计目标：在保留初代 skl 汇编「ATK / TRM / EFF / SET 四族、32 位定长大端字」精神的前提下，
把位域重新排布得规整、留足扩展空间，并补上损牌格式 m+n+k、摸牌、随机、比较等运行器真正
需要的指令。所有指令都是 32 位一个字：

    bit  31..27   5 bit  opcode
    bit  26..0   27 bit  operands（按各指令定义）

分组：
    0x00-0x01  出牌 / 摸牌        ATK / DRAW
    0x02      行动值              TRM
    0x03-0x05 效果                EFF.CRT / EFF.GET / EFF.CLR
    0x06-0x07 控制流              JZ / JMP
    0x08-0x14 运算                ADD..NE
    0x15-0x19 数据 / 杂项         MOVI / MOVR / RAND / RET / ADDI
    0x1A      NOP
"""

from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# opcodes
# ---------------------------------------------------------------------------
ATK = 0x00
DRAW = 0x01
TRM = 0x02
EFF_CRT = 0x03
EFF_GET = 0x04
EFF_CLR = 0x05
JZ = 0x06
JMP = 0x07
ADD = 0x08
SUB = 0x09
MUL = 0x0A
DIV = 0x0B
POW = 0x0C
LOG10 = 0x0D
LN = 0x0E
GT = 0x0F
GE = 0x10
LT = 0x11
LE = 0x12
EQ = 0x13
NE = 0x14
MOVI = 0x15
MOVR = 0x16
RAND = 0x17
RET = 0x18
ADDI = 0x19
NOP = 0x1A
FLOOR = 0x1B

ALU_OPS: dict[int, str] = {
    ADD: "add",
    SUB: "sub",
    MUL: "mul",
    DIV: "div",
    POW: "pow",
    LOG10: "log10",
    LN: "ln",
    GT: "gt",
    GE: "ge",
    LT: "lt",
    LE: "le",
    EQ: "eq",
    NE: "ne",
}
ALU_BY_NAME = {v: k for k, v in ALU_OPS.items()}

OPCODE_NAMES: dict[int, str] = {
    ATK: "atk",
    DRAW: "draw",
    TRM: "trm",
    EFF_CRT: "eff.crt",
    EFF_GET: "eff.get",
    EFF_CLR: "eff.clr",
    JZ: "jz",
    JMP: "jmp",
    MOVI: "mov",
    MOVR: "mov",
    RAND: "rand",
    RET: "ret",
    ADDI: "addi",
    NOP: "nop",
    FLOOR: "floor",
    **ALU_OPS,
}

# ---------------------------------------------------------------------------
# operand enums
# ---------------------------------------------------------------------------
# ATK / DRAW / EFF.CRT / EFF.CLR 的 4 位目标掩码（相对行动者）：
#   bit0 = 自己队伍
#   bit1 = T1（主目标，第 1 个被选中的敌方队伍）
#   bit2 = T2
#   bit3 = T3
SELF = 0b0001
T1 = 0b0010
T2 = 0b0100
T3 = 0b1000
T12 = T1 | T2
T13 = T1 | T3
T23 = T2 | T3
AEM = T1 | T2 | T3  # all enemy (teams)
ALL = SELF | AEM    # all teams (including self)

TARGET_SYMBOLS: dict[str, int] = {
    "SELF": SELF,
    "MYS": SELF,
    "ME": SELF,
    "T1": T1,
    "T2": T2,
    "T3": T3,
    "T12": T12,
    "T13": T13,
    "T23": T23,
    "AEM": AEM,   # All Else Myself: 除自己以外所有队伍 = 敌方全体
    "ENEM": AEM,
    "ENEMIES": AEM,
    "ALL": ALL,
    "NONE": 0,
}

# TRM scope（2 bit）
TRM_SCOPE = {"SELF": 0, "ENEM": 1, "ALL": 2}
TRM_SCOPE_NAMES = {v: k for k, v in TRM_SCOPE.items()}

# TRM value kind（2 bit）
TRM_LIT = 0    # 19 位有符号字面量：行动值增减
TRM_IPTR = 1   # &addr：从内存读取行动值增减
TRM_FPTR = 2   # @addr：从内存读取浮点乘数（AV *= v）
TRM_IMM = 3    # 立即行动（获得一个额外回合）
TRM_KIND_NAMES = {0: "lit", 1: "&", 2: "@", 3: "IMM"}

# EFF.CLR mode（2 bit）
CLR_MODES = {"BUF": 0, "DEB": 1, "ALL": 2, "LIST": 3}
CLR_MODE_NAMES = {v: k for k, v in CLR_MODES.items()}

# 效果 id 位宽
EFF_ID_BITS = 7
MAX_EFF_ID = (1 << EFF_ID_BITS) - 1

# 内存调用约定（见 docs/SKL_ISA.md）
MEM_LOCAL_END = 0x80     # 0x00-0x7F 卡牌私有持久变量
MEM_SCRATCH_START = 0x80  # 0x80-0xCF 每次调用清零的草稿区
MEM_SCRATCH_END = 0xD0
MEM_INPUT_START = 0xD0
INPUTS: dict[str, int] = {
    "SELF_HAND": 0xD0,     # 己方队伍手牌数
    "T1_HAND": 0xD1,       # T1 手牌数
    "T2_HAND": 0xD2,
    "T3_HAND": 0xD3,
    "SELF_SHIELD": 0xD4,   # 己方护盾总量
    "SELF_ENERGY": 0xD5,   # 当前角色能量（%）
    "ENEMY_COUNT": 0xD6,   # 存活敌方队伍数
    "TURN_SKILLS": 0xD7,   # 本回合己方已使用战绩次数
    "TURN_DAMAGE": 0xD8,   # 本回合己方已造成总伤害
    "ARG0": 0xD9,
    "ARG1": 0xDA,
    "ARG2": 0xDB,
    "ARG3": 0xDC,
    "SELF_SP": 0xDD,       # 己方战绩点
    "LAST_DAMAGE": 0xDE,   # 上一次 ATK 实际造成的损牌总数
    "LAST_HIT": 0xDF,      # 上一次 EFF.CRT 是否通过效果命中判定（1/0）
}
MEM_SIZE = 256

MAGIC = b"SKL2"
VERSION = 2


class SklError(Exception):
    """汇编 / 解码 / 运行期间的统一异常。"""


@dataclass(frozen=True)
class Instruction:
    """解码后的一条指令（给反汇编器、调试器使用）。"""

    opcode: int
    word: int
    text: str


def _signed(value: int, bits: int) -> int:
    sign = 1 << (bits - 1)
    return value - (1 << bits) if value & sign else value


def _enc(value: int, bits: int) -> int:
    """编码：检查有符号范围并转成 bits 位无符号补码。"""
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    if not lo <= value <= hi:
        raise SklError(f"value {value} out of signed {bits}-bit range")
    return value & ((1 << bits) - 1)


# ---------------------------------------------------------------------------
# encoders（返回 32 位无符号整数）
# ---------------------------------------------------------------------------
def enc_atk(targets: int, m: int = 0, n: int = 0, k: int = 0,
            ptr_addr: int | None = None, pierce: bool = False) -> int:
    if not 0 <= targets <= 15:
        raise SklError("targets must be 0-15")
    w = ATK << 27 | targets << 23
    if pierce:
        w |= 1 << 21
    if ptr_addr is not None:
        if not 0 <= ptr_addr <= MEM_SIZE - 1:
            raise SklError("pointer addr must be 0-255")
        w |= 1 << 22 | ptr_addr
    else:
        for v in (m, n, k):
            if not 0 <= v <= 127:
                raise SklError("literal m/n/k must be 0-127")
        w |= m | (n << 7) | (k << 14)
    return w


def enc_draw(targets: int, count: int = 0, ptr_addr: int | None = None) -> int:
    if not 0 <= targets <= 15:
        raise SklError("targets must be 0-15")
    w = DRAW << 27 | targets << 23
    if ptr_addr is not None:
        if not 0 <= ptr_addr <= MEM_SIZE - 1:
            raise SklError("pointer addr must be 0-255")
        w |= 1 << 22 | ptr_addr
    else:
        if not 0 <= count <= 127:
            raise SklError("literal draw count must be 0-127")
        w |= count
    return w


def enc_trm(scope: int, selector: int, kind: int, payload: int) -> int:
    if not 0 <= scope <= 2:
        raise SklError("trm scope must be 0-2")
    if not 0 <= selector <= 15:
        raise SklError("trm selector must be 0-15")
    if not 0 <= kind <= 3:
        raise SklError("trm kind must be 0-3")
    if kind == TRM_IMM:
        payload = 0
    elif kind == TRM_LIT:
        payload = _enc(payload, 19)
    elif kind in (TRM_IPTR, TRM_FPTR):
        if not 0 <= payload <= MEM_SIZE - 1:
            raise SklError("trm pointer addr must be 0-255")
    return TRM << 27 | scope << 25 | selector << 21 | kind << 19 | payload


def enc_eff_crt(targets: int, eid: int, data: int = 0, duration: int = 0,
                data_addr: int | None = None) -> int:
    if not 0 <= targets <= 15:
        raise SklError("targets must be 0-15")
    if not 0 <= eid <= MAX_EFF_ID:
        raise SklError(f"effect id must be 0-{MAX_EFF_ID}")
    if not 0 <= duration <= 127:
        raise SklError("duration must be 0-127 (0 = permanent)")
    w = EFF_CRT << 27 | targets << 23 | eid << 15 | (duration & 0x7F)
    if data_addr is not None:
        if not 0 <= data_addr <= MEM_SIZE - 1:
            raise SklError("data pointer addr must be 0-255")
        w |= 1 << 22 | data_addr << 7
    else:
        if not 0 <= data <= 255:
            raise SklError("effect data must be 0-255")
        w |= data << 7
    return w


def enc_eff_get(eid: int, slot: int) -> int:
    if not 0 <= eid <= MAX_EFF_ID:
        raise SklError(f"effect id must be 0-{MAX_EFF_ID}")
    if not 0 <= slot <= MEM_SIZE - 1:
        raise SklError("slot must be 0-255")
    return EFF_GET << 27 | eid << 20 | slot << 12


def enc_eff_clr(mode: int, targets: int, eid: int = 0) -> int:
    if not 0 <= mode <= 3:
        raise SklError("clr mode must be 0-3")
    if not 0 <= targets <= 15:
        raise SklError("targets must be 0-15")
    if not 0 <= eid <= MAX_EFF_ID:
        raise SklError(f"effect id must be 0-{MAX_EFF_ID}")
    return EFF_CLR << 27 | mode << 25 | targets << 21 | eid << 14


def enc_jz(is_ptr: bool, cond: int, offset: int) -> int:
    if not 0 <= cond <= 255:
        raise SklError("jz cond must be 0-255")
    return JZ << 27 | (1 << 26 if is_ptr else 0) | cond << 18 | _enc(offset, 18)


def enc_jmp(offset: int) -> int:
    return JMP << 27 | _enc(offset, 22)


def enc_alu(opcode: int, a: int, b: int, dst: int) -> int:
    for x in (a, b, dst):
        if not 0 <= x <= MEM_SIZE - 1:
            raise SklError("alu addresses must be 0-255")
    return opcode << 27 | a << 19 | b << 11 | dst << 3


def enc_movi(imm: int, dst: int) -> int:
    if not 0 <= dst <= MEM_SIZE - 1:
        raise SklError("dst must be 0-255")
    return MOVI << 27 | _enc(imm, 16) << 11 | dst


def enc_movr(src: int, dst: int) -> int:
    for x in (src, dst):
        if not 0 <= x <= MEM_SIZE - 1:
            raise SklError("mov addresses must be 0-255")
    return MOVR << 27 | src << 19 | dst << 11


def enc_addi(a: int, imm: int, dst: int) -> int:
    if not 0 <= a <= MEM_SIZE - 1 or not 0 <= dst <= MEM_SIZE - 1:
        raise SklError("addi addresses must be 0-255")
    return ADDI << 27 | a << 19 | _enc(imm, 8) << 11 | dst


def enc_floor(src: int, dst: int) -> int:
    for x in (src, dst):
        if not 0 <= x <= MEM_SIZE - 1:
            raise SklError("floor addresses must be 0-255")
    return FLOOR << 27 | src << 19 | dst << 11


def enc_rand(dst: int) -> int:
    if not 0 <= dst <= MEM_SIZE - 1:
        raise SklError("dst must be 0-255")
    return RAND << 27 | dst


def enc_ret() -> int:
    return RET << 27


def enc_nop() -> int:
    return NOP << 27


# ---------------------------------------------------------------------------
# decoder
# ---------------------------------------------------------------------------
def decode_word(word: int, eff_names: dict[int, str] | None = None) -> Instruction:
    """把 32 位字解码成可读的现代汇编文本。"""
    word &= 0xFFFFFFFF
    opcode = word >> 27
    eff_names = eff_names or {}

    def eff_name(eid: int) -> str:
        return eff_names.get(eid, str(eid))

    if opcode == ATK:
        targets = (word >> 23) & 0xF
        pierce = bool((word >> 21) & 1)
        if (word >> 22) & 1:
            ptr = word & 0xFF
            text = f"atk {targets}, &{ptr}"
        else:
            m = word & 0x7F
            n = (word >> 7) & 0x7F
            k = (word >> 14) & 0x7F
            text = f"atk {targets}, {m}+{n}+{k}"
        if pierce:
            text += ", pierce"
    elif opcode == DRAW:
        targets = (word >> 23) & 0xF
        if (word >> 22) & 1:
            text = f"draw {targets}, &{word & 0xFF}"
        else:
            text = f"draw {targets}, {word & 0x7F}"
    elif opcode == TRM:
        scope = (word >> 25) & 0x3
        selector = (word >> 21) & 0xF
        kind = (word >> 19) & 0x3
        payload = word & 0x7FFFF
        if kind == TRM_LIT:
            val = str(_signed(payload, 19))
        elif kind == TRM_IPTR:
            val = f"&{payload}"
        elif kind == TRM_FPTR:
            val = f"@{payload}"
        else:
            val = "IMM"
        text = f"trm {TRM_SCOPE_NAMES.get(scope, scope)}, {selector}, {val}"
    elif opcode == EFF_CRT:
        targets = (word >> 23) & 0xF
        eid = (word >> 15) & 0x7F
        duration = word & 0x7F
        data = (word >> 7) & 0xFF
        if (word >> 22) & 1:
            dtext = f"&{data}"
        else:
            dtext = str(data)
        text = f"eff.crt {targets}, {eff_name(eid)}, {dtext}, {duration}"
    elif opcode == EFF_GET:
        eid = (word >> 20) & 0x7F
        slot = (word >> 12) & 0xFF
        text = f"eff.get {eff_name(eid)}, {slot}"
    elif opcode == EFF_CLR:
        mode = (word >> 25) & 0x3
        targets = (word >> 21) & 0xF
        eid = (word >> 14) & 0x7F
        text = f"eff.clr {CLR_MODE_NAMES.get(mode, mode)}, {targets}, {eff_name(eid) if eid else '0'}"
    elif opcode == JZ:
        is_ptr = bool((word >> 26) & 1)
        cond = (word >> 18) & 0xFF
        offset = _signed(word & 0x3FFFF, 18)
        text = f"jz {'&' if is_ptr else ''}{cond}, {offset:+d}"
    elif opcode == JMP:
        offset = _signed(word & 0x3FFFFF, 22)
        text = f"jmp {offset:+d}"
    elif opcode in ALU_OPS:
        a = (word >> 19) & 0xFF
        b = (word >> 11) & 0xFF
        dst = (word >> 3) & 0xFF
        text = f"{ALU_OPS[opcode]} {a}, {b}, {dst}"
    elif opcode == MOVI:
        imm = _signed((word >> 11) & 0xFFFF, 16)
        dst = word & 0xFF
        text = f"mov #{imm}, {dst}"
    elif opcode == MOVR:
        src = (word >> 19) & 0xFF
        dst = (word >> 11) & 0xFF
        text = f"mov {src}, {dst}"
    elif opcode == ADDI:
        a = (word >> 19) & 0xFF
        imm = _signed((word >> 11) & 0xFF, 8)
        dst = word & 0xFF
        text = f"addi {a}, {imm}, {dst}" if imm >= 0 else f"addi {a}, {imm}, {dst}"
    elif opcode == FLOOR:
        src = (word >> 19) & 0xFF
        dst = (word >> 11) & 0xFF
        text = f"floor {src}, {dst}"
    elif opcode == RAND:
        text = f"rand {word & 0xFF}"
    elif opcode == RET:
        text = "ret"
    elif opcode == NOP:
        text = "nop"
    else:
        text = f".word 0x{word:08X}"
    return Instruction(opcode=opcode, word=word, text=text)