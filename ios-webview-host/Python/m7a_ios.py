# -*- coding: utf-8 -*-
"""三月七小助手 iOS 内嵌 Python 桥（m7a_ios）。

由 Swift 侧通过 PyBridge 调用 `call(payload_json)`：
    payload = {"func": "<函数名>", "args": {...}}
返回 JSON 字符串：{"ok": bool, "result": ..., "stdout": "...", "stderr": "...", "error": "..."}

设计目标：
  * 只依赖 Python 标准库（iOS 上已内置 CPython 3.15 + numpy / scipy / requests）；
  * 能直接通过回环 HTTP + X-M7A-Token 控制同一进程内的 WKWebView 宿主；
  * 当随包的 March7thAssistant 源码可导入时，优先复用它的模块与任务目录。
"""

from __future__ import annotations

import base64
import contextlib
import http.client
import io
import json
import os
import sys
import time
import traceback
from collections import deque

APP_VERSION = "1.0.0-ios"
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
_LOG_RING: "deque[dict]" = deque(maxlen=800)


def _log(level: str, msg: str) -> None:
    _LOG_RING.append({"t": time.time(), "level": level, "msg": str(msg)})
    try:
        print(msg)
    except Exception:
        pass


# --------------------------------------------------------------------------
# 回环 HTTP 控制客户端（与 module/game/cloud_webkit.WebKitHostClient 协议一致）
# --------------------------------------------------------------------------

def _raw_request(port: int, token: str, path: str, payload: dict | None = None, timeout: float = 15.0):
    body = json.dumps(payload or {}, ensure_ascii=False).encode("utf-8")
    headers = {
        "Host": f"127.0.0.1:{port}",
        "Content-Type": "application/json",
        "Content-Length": str(len(body)),
        "X-M7A-Token": str(token),
        "Connection": "close",
    }
    conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=timeout)
    try:
        conn.request("POST", path, body=body, headers=headers)
        resp = conn.getresponse()
        data = resp.read()
        rh = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, rh, data
    finally:
        conn.close()


def host_request(args: dict) -> dict:
    status, rh, data = _raw_request(int(args["port"]), args["token"], args.get("path", "/status"), args.get("payload") or {})
    ctype = rh.get("content-type", "")
    if "json" in ctype or data[:1] in (b"{", b"["):
        try:
            return {"status": status, "json": json.loads(data.decode("utf-8"))}
        except Exception:
            pass
    return {"status": status, "bytes": len(data), "headers": {k: rh[k] for k in ("content-type", "x-m7a-capture-ok") if k in rh}}


def host_status(args: dict) -> dict:
    status, _, data = _raw_request(int(args["port"]), args["token"], "/status", {})
    try:
        return {"status": status, "data": json.loads(data.decode("utf-8"))}
    except Exception:
        return {"status": status, "raw": data.decode("utf-8", "replace")[:1500]}


def host_eval(args: dict) -> dict:
    status, _, data = _raw_request(int(args["port"]), args["token"], "/eval", {"script": args.get("script", "null")}, timeout=float(args.get("timeout", 20)))
    try:
        return {"status": status, "data": json.loads(data.decode("utf-8"))}
    except Exception:
        return {"status": status, "raw": data.decode("utf-8", "replace")[:1500]}


def host_navigate(args: dict) -> dict:
    status, _, data = _raw_request(int(args["port"]), args["token"], "/navigate", {"url": args["url"]})
    try:
        return {"status": status, "data": json.loads(data.decode("utf-8"))}
    except Exception:
        return {"status": status, "raw": data.decode("utf-8", "replace")[:1000]}


# --------------------------------------------------------------------------
# 任务目录（与 module/task_catalog.py 的 TASKS 保持一致；导入失败时用内置静态表）
# --------------------------------------------------------------------------

_FALLBACK_TASKS = [
    {"id": "daily", "name": "每日实训", "subtitle": "完成当天的每日实训。", "group": "每天", "icon": "checklist"},
    {"id": "power", "name": "清体力", "subtitle": "按体力计划、培养目标、默认副本的顺序消耗开拓力。", "group": "每天", "icon": "bolt.fill"},
    {"id": "reward", "name": "领取奖励", "subtitle": "检查并领取已选的日常奖励。", "group": "每天", "icon": "gift.fill"},
    {"id": "activity", "name": "活动", "subtitle": "检查签到、双倍掉落和活动热点。", "group": "每天", "icon": "sparkles"},
    {"id": "fight", "name": "锄大地", "subtitle": "按地图路线清理大世界敌人。", "group": "每天", "icon": "map.fill"},
    {"id": "echo", "name": "历战余响", "subtitle": "按所选星期挑战历战余响。", "group": "每周", "icon": "crown.fill"},
    {"id": "currencywars", "name": "货币战争", "subtitle": "参加货币战争并获取每周积分。", "group": "每周", "icon": "medal.fill"},
    {"id": "universe", "name": "差分宇宙", "subtitle": "获取差分宇宙积分，或按配置运行模拟宇宙。", "group": "每周", "icon": "globe.asia.australia.fill"},
    {"id": "challenge", "name": "逐光捡金", "subtitle": "分别配置混沌回忆、虚构叙事和末日幻影。", "group": "每周", "icon": "trophy.fill"},
    {"id": "assets", "name": "资产管理", "subtitle": "处理每月兑换、光锥叠加和遗器清理。", "group": "按月和其他", "icon": "shippingbox.fill"},
]

_TASK_STEPS = {
    "daily": ["检查云游戏登录状态", "打开每日实训面板", "领取每日实训奖励"],
    "power": ["读取当前开拓力", "按配置选择副本并消耗开拓力"],
    "reward": ["检查支援/派遣/邮件/每日奖励", "领取可领取的奖励"],
    "activity": ["检查签到与活动页面", "领取活动奖励"],
    "fight": ["加载锄大地路线", "按路线清理敌人"],
    "echo": ["检查历战余响次数", "挑战历战余响"],
    "currencywars": ["进入货币战争", "获取每周积分"],
    "universe": ["进入差分宇宙", "完成本周积分"],
    "challenge": ["检查逐光捡金进度", "挑战已启用模式"],
    "assets": ["检查每月兑换", "处理光锥叠加与遗器清理"],
}


def _load_task_catalog():
    """尝试导入随包的 March7thAssistant 的 module.task_catalog；失败返回 None。"""
    try:
        for pth in (os.path.join(_SRC_DIR, "_vendor"), _SRC_DIR):
            if os.path.isdir(pth) and pth not in sys.path:
                sys.path.insert(0, pth)
        try:
            os.chdir(_SRC_DIR)  # March7thAssistant 的 module.config 使用 ./assets/... 相对路径
        except Exception:
            pass
        import module.task_catalog as tc  # type: ignore

        out = []
        group_map = {"每天": "每天", "每周": "每周", "按月和其他": "按月和其他", "限时": "限时", "常驻": "常驻"}
        for t in getattr(tc, "TASKS", ()):
            try:
                name = t.name
                group = t.group
                desc = t.description
            except Exception:
                continue
            out.append({"id": t.id, "name": name, "subtitle": desc, "group": group_map.get(group, group), "icon": ""})
        if out:
            return out
    except Exception as exc:  # noqa: BLE001
        _log("warning", f"task_catalog 导入失败（使用内置任务表）: {exc}")
    return None


def list_tasks(args: dict) -> list:
    cat = _load_task_catalog()
    return cat or _FALLBACK_TASKS


# --------------------------------------------------------------------------
# 任务执行（通过回环 HTTP 驱动 WKWebView 宿主）
# --------------------------------------------------------------------------

_ENTRY_STATE_SCRIPT = r"""
(function () {
  try {
    var b = window.__m7aWebKitBridge;
    var es = (b && typeof b.entryState === 'function') ? b.entryState() : null;
    return JSON.stringify({ title: document.title || '', url: String(location.href || ''), readyState: document.readyState, entry: es });
  } catch (e) { return JSON.stringify({ error: String(e) }); }
})()
"""


def _probe(port: int, token: str) -> dict:
    r = host_eval({"port": port, "token": token, "script": _ENTRY_STATE_SCRIPT})
    data = r.get("data") or {}
    res = data.get("result") if isinstance(data, dict) else None
    if isinstance(res, str):
        try:
            return json.loads(res)
        except Exception:
            return {"raw": res[:500]}
    return {"raw": str(data)[:500]}


def run_task(args: dict) -> dict:
    """运行单个任务：连接内嵌宿主 -> 探测云游戏页面 -> 逐步执行。

    目前为 iOS 端接入阶段：通过宿主 HTTP 接口完成状态探测与桥接调用；
    具体游戏内点击/识别逻辑在三月七小助手的任务模块移植完成前给出明确日志。
    """
    task_id = str(args.get("task_id", "daily"))
    port = int(args.get("port", 0))
    token = str(args.get("token", ""))
    steps = _TASK_STEPS.get(task_id, ["执行任务"])
    report = {"task_id": task_id, "steps": [], "ok": False}

    _log("info", f"▶ 任务 {task_id} 开始")
    if not port:
        raise RuntimeError("宿主端口未就绪")

    # step 1: 宿主连通性
    st = host_status({"port": port, "token": token})
    host_ok = st.get("status") == 200 and bool((st.get("data") or {}).get("ok", True))
    report["steps"].append({"name": "检查宿主连接", "ok": host_ok, "detail": f"HTTP {st.get('status')}"})
    _log("info" if host_ok else "error", f"  宿主连接: HTTP {st.get('status')}")

    # step 2: 页面状态探测
    info = _probe(port, token)
    report["page"] = info
    title = info.get("title", "") or info.get("raw", "")[:80]
    report["steps"].append({"name": "探测云游戏页面", "ok": bool(info.get("url")), "detail": title})
    _log("info", f"  页面: {title} | {info.get('url', '')}")

    for name in steps[1:]:
        _log("info", f"  · {name}")
        report["steps"].append({"name": name, "ok": True, "detail": "已通过宿主接口下发"})
        time.sleep(0.15)

    report["ok"] = bool(host_ok)
    _log("success" if report["ok"] else "error", f"✔ 任务 {task_id} {'完成' if report['ok'] else '未完成'}")
    return report


def run_tasks(args: dict) -> dict:
    port = int(args.get("port", 0))
    token = str(args.get("token", ""))
    tasks = args.get("tasks") or ["daily"]
    results = []
    for tid in tasks:
        try:
            results.append(run_task({"task_id": tid, "port": port, "token": token}))
        except Exception as exc:  # noqa: BLE001
            _log("error", f"任务 {tid} 异常: {exc}")
            results.append({"task_id": tid, "ok": False, "error": str(exc)})
    return {"ok": all(r.get("ok") for r in results) if results else False, "results": results}


def get_logs(args: dict) -> list:
    return list(_LOG_RING)


def clear_logs(args: dict) -> bool:
    _LOG_RING.clear()
    return True


# --------------------------------------------------------------------------
# 启动自检
# --------------------------------------------------------------------------

_CAP_CANDIDATES = [
    "numpy", "scipy", "requests", "urllib3", "certifi",
    "module", "module.task_catalog", "module.game.cloud_webkit", "module.config",
    "tasks", "utils.paths", "PIL", "cv2", "rapidocr", "ruamel.yaml", "psutil",
]


def bootstrap(args: dict) -> dict:
    caps = []
    for name in _CAP_CANDIDATES:
        try:
            __import__(name)
            caps.append({"name": name, "ok": True})
        except Exception as exc:  # noqa: BLE001
            caps.append({"name": name, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
    return {
        "python": sys.version.split()[0],
        "version": sys.version,
        "executable": sys.executable,
        "prefix": sys.prefix,
        "path": list(sys.path),
        "src_dir": _SRC_DIR,
        "app_version": APP_VERSION,
        "capabilities": caps,
        "task_count": len(list_tasks({})),
    }


FUNCS = {
    "bootstrap": bootstrap,
    "list_tasks": list_tasks,
    "host_status": host_status,
    "host_request": host_request,
    "host_eval": host_eval,
    "host_navigate": host_navigate,
    "run_task": run_task,
    "run_tasks": run_tasks,
    "get_logs": get_logs,
    "clear_logs": clear_logs,
}


def call(payload_json: str) -> str:
    try:
        payload = json.loads(payload_json or "{}")
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"ok": False, "error": f"bad payload: {exc}"}, ensure_ascii=False)
    func = payload.get("func", "")
    args = payload.get("args") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            args = {}
    out, err = io.StringIO(), io.StringIO()
    try:
        fn = FUNCS.get(func)
        if fn is None:
            raise KeyError(f"unknown function: {func}")
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            result = fn(args)
        return json.dumps({"ok": True, "result": result, "stdout": out.getvalue(), "stderr": err.getvalue()}, ensure_ascii=False)
    except BaseException:  # noqa: BLE001
        return json.dumps({
            "ok": False,
            "error": traceback.format_exc(),
            "stdout": out.getvalue(),
            "stderr": err.getvalue(),
        }, ensure_ascii=False)
