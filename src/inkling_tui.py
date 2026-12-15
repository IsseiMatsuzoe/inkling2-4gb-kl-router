r"""Inkling 2 Mini & 4gbVramStrata + Intel NPU Interactive Terminal UI (TUI).

Controls:
  Up / Down (or j / k) : Move cursor
  Space                : Select model / Toggle option / Run action
  Enter                : Select & Load/Switch model / Toggle option / Run action
  Left / Right         : Cycle value on multi-choice options
  q                    : Quit TUI (keeps running servers alive in background)
  Q (Shift+Q)          : Stop all servers and quit TUI
"""
from __future__ import annotations

import ctypes
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import unicodedata
import urllib.request
import webbrowser
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil

# ---- Paths (configurable via config.json or environment variables) ----
REPO_ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = REPO_ROOT / "runtime"
PID_FILE = RUNTIME_DIR / "stack_pids.json"
ACTIVE_CFG_FILE = RUNTIME_DIR / "strata_active.json"
STRATA_LOG_FILE = RUNTIME_DIR / "strata_engine.log"
STRATA_SRV_LOG = RUNTIME_DIR / "strata_server.log"
NPU_LOG_FILE = RUNTIME_DIR / "npu_server.log"
NPU_DB_FILE = RUNTIME_DIR / "hermes_npu_memory.db"


def _load_user_config() -> dict[str, Any]:
    cfg_path = REPO_ROOT / "config.json"
    if cfg_path.exists():
        try:
            return json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


_USER_CFG = _load_user_config()

STRATA_ROOT = Path(os.environ.get("STRATA_ROOT") or _USER_CFG.get("strata_root") or (REPO_ROOT.parent / "4gbVramStrata"))
STRATA_PYTHON = STRATA_ROOT / ".venv" / "Scripts" / "python.exe"
STRATA_EXE = STRATA_ROOT / "engine-fourgbvram" / "strata-fourgbvram.exe"
OV_PYTHON = Path(os.environ.get("OV_PYTHON") or _USER_CFG.get("ov_python") or sys.executable)
MODELS_ROOT = Path(os.environ.get("INKLING_MODELS_DIR") or _USER_CFG.get("models_root") or (REPO_ROOT / "models"))
DEFAULT_TOKENIZER_DIR = Path(
    os.environ.get("INKLING_TOKENIZER_DIR")
    or _USER_CFG.get("default_tokenizer_dir")
    or (MODELS_ROOT / "strata_data" / "packs" / "inkling-ud-q2_k_xl" / "tokenizer")
)

STRATA_PORT = int(os.environ.get("STRATA_PORT") or _USER_CFG.get("strata_port") or 18080)
NPU_PORT = int(os.environ.get("NPU_PORT") or _USER_CFG.get("npu_port") or 18082)

# ---- ANSI Colors ----
ESC = "\x1b"
RESET = f"{ESC}[0m"
BOLD = f"{ESC}[1m"
DIM = f"{ESC}[2m"
CYAN = f"{ESC}[36m"
BRIGHT_CYAN = f"{ESC}[96m"
GREEN = f"{ESC}[92m"
YELLOW = f"{ESC}[93m"
RED = f"{ESC}[91m"
GRAY = f"{ESC}[90m"
WHITE = f"{ESC}[97m"
BG_SELECT = f"{ESC}[44;97;1m"
BG_HEADER = f"{ESC}[48;5;24;97;1m"


def enable_windows_vt() -> None:
    """Enable ANSI escape processing in Windows console / Terminal."""
    if os.name != "nt":
        return
    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
    except Exception:
        pass


def disp_width(s: str) -> int:
    w = 0
    for ch in s:
        eaw = unicodedata.east_asian_width(ch)
        w += 2 if eaw in ("F", "W") else 1
    return w


def pad_or_trim(s: str, max_w: int) -> str:
    out: list[str] = []
    w = 0
    for ch in s:
        cw = 2 if unicodedata.east_asian_width(ch) in ("F", "W") else 1
        if w + cw > max_w:
            break
        out.append(ch)
        w += cw
    if w < max_w:
        out.append(" " * (max_w - w))
    return "".join(out)


@dataclass
class ModelEntry:
    path: Path
    label: str
    tag: str
    size_gb: float
    priority: int


def scan_models() -> list[ModelEntry]:
    """Auto-discover all runnable GGUF files under D:\\ai_models."""
    entries: list[ModelEntry] = []
    if not MODELS_ROOT.exists():
        return entries

    known_meta: dict[str, tuple[str, str, int]] = {
        "Inkling-2-Mini-UD-Q2_K_XL-KLRouter.gguf": (
            "公式 KLRouter (推奨・無劣化高速)",
            "official-kl",
            0,
        ),
        "Inkling-2-Mini-Heretic-UD-Q2_K_XL-KLRouter.gguf": (
            "無検閲 Heretic KLRouter (scale 0.75)",
            "heretic-kl",
            1,
        ),
        "Inkling-2-Mini-UD-Q2_K_XL.gguf": (
            "公式 ベース (UD-Q2_K_XL)",
            "official-base",
            2,
        ),
        "Inkling-2-Mini-Heretic-UD-Q2_K_XL.gguf": (
            "無検閲 Heretic ベース",
            "heretic-base",
            3,
        ),
    }

    for p in sorted(MODELS_ROOT.rglob("*.gguf")):
        low = p.name.lower()
        if "mmproj" in low or "imatrix" in low or ".cache" in str(p).lower():
            continue
        try:
            sz = p.stat().st_size
        except OSError:
            continue
        if sz < 500_000_000:  # skip tiny non-LLM files
            continue
        if p.name in known_meta:
            label, tag, prio = known_meta[p.name]
        else:
            label = f"カスタム ({p.parent.name}) {p.stem}"
            tag = p.stem[:32]
            prio = 50
        entries.append(
            ModelEntry(
                path=p,
                label=label,
                tag=tag,
                size_gb=round(sz / 1e9, 2),
                priority=prio,
            )
        )

    entries.sort(key=lambda e: (e.priority, e.path.name.lower()))
    return entries


def find_cuda_lib_dirs() -> list[str]:
    site_pkg = STRATA_ROOT / ".venv" / "Lib" / "site-packages" / "nvidia"
    dirs: list[str] = []
    if site_pkg.exists():
        for dll in site_pkg.rglob("*.dll"):
            p = str(dll.parent)
            if p not in dirs:
                dirs.append(p)
    return dirs


def ensure_tokenizer_for(gguf_path: Path, log_fn) -> Path:
    """Use shared Inkling tokenizer for Inkling GGUFs; auto-extract for any other GGUF model."""
    if "inkling" in gguf_path.name.lower() and (DEFAULT_TOKENIZER_DIR / "vocab.json").exists():
        return DEFAULT_TOKENIZER_DIR
    pack_dir = MODELS_ROOT / "strata_data" / "packs" / gguf_path.stem.lower()
    tok_dir = pack_dir / "tokenizer"
    if (tok_dir / "vocab.json").exists():
        return tok_dir
    pack_dir.mkdir(parents=True, exist_ok=True)
    log_fn(f"Tokenizer を抽出中: {gguf_path.name} ...")
    subprocess.check_call(
        [
            str(STRATA_PYTHON),
            str(STRATA_ROOT / "tools" / "strata_tokenizer.py"),
            "--gguf",
            str(gguf_path),
            "--out",
            str(pack_dir),
        ],
        cwd=str(STRATA_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return tok_dir


def http_get_json(url: str, timeout: float = 1.2) -> dict[str, Any] | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def query_vram() -> tuple[float | None, float | None]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2.5,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        ).strip()
        parts = [x.strip() for x in out.splitlines()[0].split(",")]
        return float(parts[0]), float(parts[1])
    except Exception:
        return None, None


def read_pid_state() -> dict[str, Any]:
    if PID_FILE.exists():
        try:
            return json.loads(PID_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def write_pid_state(data: dict[str, Any]) -> None:
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    PID_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def stop_proc_tree(pid: int | None) -> None:
    if not pid or pid <= 0:
        return
    try:
        root = psutil.Process(pid)
    except psutil.Error:
        return
    procs = root.children(recursive=True) + [root]
    for p in procs:
        try:
            p.terminate()
        except psutil.Error:
            pass
    _, alive = psutil.wait_procs(procs, timeout=4.0)
    for p in alive:
        try:
            p.kill()
        except psutil.Error:
            pass


def find_process_by_port_or_name(port: int, hint: str) -> list[int]:
    """Fallback finder if servers were started outside stack_pids.json."""
    found: set[int] = set()
    try:
        for conn in psutil.net_connections(kind="inet"):
            if conn.laddr and conn.laddr.port == port and conn.pid:
                found.add(conn.pid)
    except Exception:
        pass
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            name = (p.info.get("name") or "").lower()
            cmd = " ".join(p.info.get("cmdline") or []).lower()
            if hint in name or hint in cmd:
                found.add(p.info["pid"])
        except psutil.Error:
            pass
    return list(found)


@dataclass
class AppState:
    models: list[ModelEntry] = field(default_factory=list)
    selected_model_idx: int = 0
    tail_skip_turbo: bool = False  # False=0 (lossless), True=4 (turbo)
    use_npu: bool = True
    reasoning_effort: str = "low"  # low / medium / high
    max_context: int = 65536       # 65536 / 32768 / 16384
    threads: int = 6               # 4 / 6 / 8

    # Live status (updated by background monitor thread)
    strata_status: str = "STOPPED"  # STOPPED / LOADING / RUNNING
    strata_active_model: str = "-"
    strata_active_path: str = ""
    npu_status: str = "STOPPED"     # STOPPED / LOADING / RUNNING
    npu_rss_mb: float = 0.0
    ram_avail_gb: float = 0.0
    ram_total_gb: float = 31.5
    vram_used_mib: float | None = None
    vram_total_mib: float | None = None
    busy_msg: str = ""
    logs: list[str] = field(default_factory=list)
    last_strata_telem: str = ""
    lock: threading.Lock = field(default_factory=threading.Lock)
    stop_event: threading.Event = field(default_factory=threading.Event)

    def add_log(self, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        with self.lock:
            self.logs.append(f"[{ts}] {msg}")
            if len(self.logs) > 30:
                self.logs = self.logs[-30:]


class StackController:
    def __init__(self, state: AppState) -> None:
        self.state = state
        self._op_lock = threading.Lock()
        self._lib_dirs = find_cuda_lib_dirs()

    def _detect_active_from_config(self) -> tuple[str, str]:
        if ACTIVE_CFG_FILE.exists():
            try:
                cfg = json.loads(ACTIVE_CFG_FILE.read_text(encoding="utf-8"))
                args = cfg.get("args", [])
                mpath = ""
                if "--model" in args:
                    i = args.index("--model")
                    if i + 1 < len(args):
                        mpath = str(args[i + 1])
                return str(cfg.get("display_name") or cfg.get("model_name") or "-"), mpath
            except Exception:
                pass
        return "-", ""

    def poll_once(self) -> None:
        vm = psutil.virtual_memory()
        v_used, v_tot = query_vram()

        sh = http_get_json(f"http://127.0.0.1:{STRATA_PORT}/health", timeout=0.8)
        nh = http_get_json(f"http://127.0.0.1:{NPU_PORT}/health", timeout=0.8)

        telem = ""
        if STRATA_LOG_FILE.exists():
            try:
                lines = STRATA_LOG_FILE.read_text(encoding="utf-8", errors="replace").splitlines()
                for l in reversed(lines[-25:]):
                    if "strata serve: prompt" in l or "loaded in " in l:
                        telem = l.strip()
                        break
            except Exception:
                pass

        active_name, active_path = self._detect_active_from_config()

        with self.state.lock:
            self.state.ram_avail_gb = round(vm.available / (1024**3), 2)
            self.state.ram_total_gb = round(vm.total / (1024**3), 2)
            self.state.vram_used_mib = v_used
            self.state.vram_total_mib = v_tot
            self.state.last_strata_telem = telem

            if sh and (str(sh.get("status", "")).lower() in ("ok", "ready", "healthy") or sh.get("ok") is True):
                self.state.strata_status = "RUNNING"
                self.state.strata_active_model = active_name
                self.state.strata_active_path = active_path
            elif self.state.strata_status != "LOADING":
                self.state.strata_status = "STOPPED"
                self.state.strata_active_model = "-"
                self.state.strata_active_path = ""

            if nh and (str(nh.get("status", "")).lower() in ("ok", "ready", "healthy") or nh.get("ok") is True):
                self.state.npu_status = "RUNNING"
                self.state.npu_rss_mb = float(nh.get("rss_mb", 0.0))
            elif self.state.npu_status != "LOADING":
                self.state.npu_status = "STOPPED"
                self.state.npu_rss_mb = 0.0

    def start_npu(self) -> bool:
        if http_get_json(f"http://127.0.0.1:{NPU_PORT}/health", timeout=0.8):
            self.state.add_log(f"Intel NPU サーバは既に稼働中です (:{NPU_PORT})")
            return True
        RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
        with self.state.lock:
            self.state.npu_status = "LOADING"
        self.state.add_log(f"Intel NPU 記憶サーバを起動中 (:{NPU_PORT}) ...")
        lf = open(NPU_LOG_FILE, "w", encoding="utf-8")
        proc = subprocess.Popen(
            [
                str(OV_PYTHON),
                str(REPO_ROOT / "src" / "npu_memory" / "server.py"),
                "--port",
                str(NPU_PORT),
                "--db-path",
                str(NPU_DB_FILE),
            ],
            cwd=str(REPO_ROOT / "src" / "npu_memory"),
            stdout=lf,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        pids = read_pid_state()
        pids["npu_pid"] = proc.pid
        write_pid_state(pids)

        for _ in range(80):
            if proc.poll() is not None:
                with self.state.lock:
                    self.state.npu_status = "STOPPED"
                self.state.add_log(f"[ERR] NPU サーバ起動失敗 (rc={proc.returncode})")
                return False
            if http_get_json(f"http://127.0.0.1:{NPU_PORT}/health", timeout=0.8):
                with self.state.lock:
                    self.state.npu_status = "RUNNING"
                self.state.add_log(f"Intel NPU 記憶サーバ起動完了 (PID={proc.pid})")
                return True
            time.sleep(0.4)
        with self.state.lock:
            self.state.npu_status = "STOPPED"
        self.state.add_log("[ERR] NPU サーバ起動タイムアウト")
        return False

    def stop_npu(self) -> None:
        pids = read_pid_state()
        npu_pid = pids.get("npu_pid")
        if npu_pid:
            stop_proc_tree(int(npu_pid))
        for p in find_process_by_port_or_name(NPU_PORT, "npu_memory"):
            stop_proc_tree(p)
        pids["npu_pid"] = None
        write_pid_state(pids)
        with self.state.lock:
            self.state.npu_status = "STOPPED"
            self.state.npu_rss_mb = 0.0
        self.state.add_log("Intel NPU 記憶サーバを停止しました")

    def stop_strata(self) -> None:
        pids = read_pid_state()
        s_pid = pids.get("strata_pid")
        if s_pid:
            stop_proc_tree(int(s_pid))
        for p in find_process_by_port_or_name(STRATA_PORT, "strata-fourgbvram"):
            stop_proc_tree(p)
        for p in find_process_by_port_or_name(STRATA_PORT, "serve.server"):
            stop_proc_tree(p)
        pids["strata_pid"] = None
        write_pid_state(pids)
        with self.state.lock:
            self.state.strata_status = "STOPPED"
            self.state.strata_active_model = "-"
            self.state.strata_active_path = ""
        self.state.add_log("4gbVramStrata を停止しました（VRAM/RAM解放）")

    def start_or_switch_stack(self) -> None:
        if not self._op_lock.acquire(blocking=False):
            self.state.add_log("別の起動/停止処理が実行中です...")
            return
        try:
            with self.state.lock:
                if not self.state.models:
                    self.state.add_log("[ERR] D:\\ai_models に GGUF が見つかりません")
                    return
                entry = self.state.models[self.state.selected_model_idx]
                ts = 4 if self.state.tail_skip_turbo else 0
                ctx = self.state.max_context
                th = self.state.threads
                eff = self.state.reasoning_effort
                want_npu = self.state.use_npu
                self.state.busy_msg = f"ロード中: {entry.label} (ts={ts}, ctx={ctx//1024}K)..."

            # Stop existing Strata cleanly before switching
            if self.state.strata_status != "STOPPED" or http_get_json(f"http://127.0.0.1:{STRATA_PORT}/health", 0.5):
                self.state.add_log("既存モデルをアンロード中...")
                self.stop_strata()
                time.sleep(0.8)

            # NPU sync
            if want_npu:
                self.start_npu()

            # Prepare Strata config (STRATA_FOURGBVRAM_BELL=0 is REQUIRED on Windows WDDM!)
            RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
            tok_dir = ensure_tokenizer_for(entry.path, self.state.add_log)
            profile_txt = RUNTIME_DIR / f"expert_profile_{entry.tag}.txt"

            args = [
                "--model", str(entry.path),
                "--max-context", str(ctx),
                "--expert-profile", str(profile_txt),
                "--tail-skip", str(ts),
                "--kv", "fp8",
                "--kv-policy", "hybrid",
                "--threads", str(th),
                "--attn-requant", "q5_k",
                "--loop-bf16",
            ]
            cfg = {
                "exe": str(STRATA_EXE),
                "args": args,
                "cwd": str(STRATA_ROOT),
                "tokenizer": str(tok_dir),
                "model_name": f"inkling-2-mini-{entry.tag}",
                "display_name": f"{entry.label} (ts={ts}, {ctx//1024}K)",
                "log": str(STRATA_LOG_FILE),
                "lib_dirs": self._lib_dirs,
                "env": {"STRATA_FOURGBVRAM_BELL": "0"},
                "port": STRATA_PORT,
                "host": "127.0.0.1",
                "parallel": 1,
                "reasoning_effort": eff,
                "open_browser": False,
                "answer_room": True,
            }
            ACTIVE_CFG_FILE.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

            with self.state.lock:
                self.state.strata_status = "LOADING"
            self.state.add_log(f"Strata 起動中: {entry.path.name} (ts={ts}, ctx={ctx//1024}K, eff={eff}) ...")

            env = dict(os.environ)
            env["STRATA_FOURGBVRAM_BELL"] = "0"
            lf = open(STRATA_SRV_LOG, "w", encoding="utf-8")
            proc = subprocess.Popen(
                [
                    str(STRATA_PYTHON),
                    "-m", "serve.server",
                    "--engine", "strata",
                    "--config", str(ACTIVE_CFG_FILE),
                    "--port", str(STRATA_PORT),
                    "--host", "127.0.0.1",
                ],
                cwd=str(STRATA_ROOT),
                env=env,
                stdout=lf,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            pids = read_pid_state()
            pids["strata_pid"] = proc.pid
            pids["variant"] = entry.tag
            pids["started_utc"] = datetime.now(timezone.utc).isoformat()
            write_pid_state(pids)

            ok = False
            for _ in range(300):
                if proc.poll() is not None:
                    self.state.add_log(f"[ERR] Strata 起動失敗 (rc={proc.returncode})。runtime/strata_server.log を確認")
                    break
                if http_get_json(f"http://127.0.0.1:{STRATA_PORT}/health", timeout=0.8):
                    ok = True
                    break
                time.sleep(0.5)

            if ok:
                with self.state.lock:
                    self.state.strata_status = "RUNNING"
                    self.state.strata_active_model = cfg["display_name"]
                    self.state.strata_active_path = str(entry.path)
                self.state.add_log(f"準備完了! http://127.0.0.1:{STRATA_PORT}/v1 (model: {cfg['model_name']})")
            else:
                with self.state.lock:
                    self.state.strata_status = "STOPPED"
                self.state.add_log("[ERR] Strata 起動タイムアウト")
        except Exception as e:
            with self.state.lock:
                self.state.strata_status = "STOPPED"
            self.state.add_log(f"[ERR] {e}")
        finally:
            with self.state.lock:
                self.state.busy_msg = ""
            self._op_lock.release()

    def stop_all(self) -> None:
        if not self._op_lock.acquire(blocking=False):
            self.state.add_log("別の処理が実行中です...")
            return
        try:
            with self.state.lock:
                self.state.busy_msg = "全サーバを停止中..."
            self.stop_strata()
            self.stop_npu()
            if PID_FILE.exists():
                try:
                    PID_FILE.unlink()
                except OSError:
                    pass
        finally:
            with self.state.lock:
                self.state.busy_msg = ""
            self._op_lock.release()

    def toggle_npu_only(self) -> None:
        if not self._op_lock.acquire(blocking=False):
            self.state.add_log("別の処理が実行中です...")
            return
        try:
            if self.state.npu_status == "RUNNING":
                with self.state.lock:
                    self.state.busy_msg = "Intel NPU サーバを停止中..."
                self.stop_npu()
            else:
                with self.state.lock:
                    self.state.busy_msg = "Intel NPU サーバを起動中..."
                self.start_npu()
        finally:
            with self.state.lock:
                self.state.busy_msg = ""
            self._op_lock.release()


def read_key_windows() -> str | None:
    """Non-blocking key reader for Windows Console / Windows Terminal (arrows, Space, Enter, q)."""
    import msvcrt

    if not msvcrt.kbhit():
        return None
    ch = msvcrt.getwch()
    if ch in ("\x00", "\xe0"):
        code = msvcrt.getwch()
        return {"H": "UP", "P": "DOWN", "K": "LEFT", "M": "RIGHT"}.get(code, None)
    if ch == "\x1b":
        # Possible ANSI VT arrow sequence in some terminals
        if msvcrt.kbhit():
            nxt = msvcrt.getwch()
            if nxt == "[" and msvcrt.kbhit():
                code = msvcrt.getwch()
                return {"A": "UP", "B": "DOWN", "D": "LEFT", "C": "RIGHT"}.get(code, None)
        return "ESC"
    if ch == " ":
        return "SPACE"
    if ch in ("\r", "\n"):
        return "ENTER"
    if ch == "\x03":
        return "QUIT"
    return ch


def build_menu_items(state: AppState) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    items.append({"kind": "header", "text": "モデル選択 (Space:選択 / Enter:即ロード・切替)"})
    for idx, m in enumerate(state.models):
        items.append({"kind": "model", "index": idx, "entry": m})
    if not state.models:
        items.append({"kind": "info", "text": "  (D:\\ai_models に .gguf が見つかりません)"})

    items.append({"kind": "header", "text": "推論設定 (Space / Enter / ←→ で変更)"})
    items.append({"kind": "opt_turbo"})
    items.append({"kind": "opt_npu"})
    items.append({"kind": "opt_effort"})
    items.append({"kind": "opt_ctx"})
    items.append({"kind": "opt_threads"})

    items.append({"kind": "header", "text": "操作アクション (Enter / Space で実行)"})
    items.append({"kind": "act_start"})
    items.append({"kind": "act_stop"})
    items.append({"kind": "act_toggle_npu"})
    items.append({"kind": "act_open_web"})
    items.append({"kind": "act_rescan"})
    items.append({"kind": "act_quit"})
    return items


def is_selectable(item: dict[str, Any]) -> bool:
    return item["kind"] not in ("header", "info")


def render_frame(state: AppState, items: list[dict[str, Any]], cursor: int) -> str:
    cols, rows = shutil.get_terminal_size((100, 32))
    w = max(72, min(cols - 1, 118))

    with state.lock:
        s_stat = state.strata_status
        s_model = state.strata_active_model
        s_path = state.strata_active_path
        n_stat = state.npu_status
        n_rss = state.npu_rss_mb
        ram_av = state.ram_avail_gb
        ram_tot = state.ram_total_gb
        v_used = state.vram_used_mib
        v_tot = state.vram_total_mib
        busy = state.busy_msg
        logs = list(state.logs)
        telem = state.last_strata_telem
        sel_idx = state.selected_model_idx
        turbo = state.tail_skip_turbo
        use_npu = state.use_npu
        effort = state.reasoning_effort
        ctx = state.max_context
        threads = state.threads

    buf: list[str] = [f"{ESC}[H"]

    def put(line: str) -> None:
        buf.append(line + f"{ESC}[K\r\n")

    # Header bar
    title = " Inkling 2 Mini × 4gbVramStrata × Intel NPU  コントロール TUI "
    put(f"{BG_HEADER}{pad_or_trim(title, w)}{RESET}")

    # Live status box
    s_badge = (
        f"{GREEN}● RUNNING{RESET}" if s_stat == "RUNNING"
        else (f"{YELLOW}◐ LOADING{RESET}" if s_stat == "LOADING" else f"{GRAY}○ STOPPED{RESET}")
    )
    n_badge = (
        f"{GREEN}● RUNNING{RESET}" if n_stat == "RUNNING"
        else (f"{YELLOW}◐ LOADING{RESET}" if n_stat == "LOADING" else f"{GRAY}○ STOPPED{RESET}")
    )
    vram_str = f"{int(v_used)}/{int(v_tot)} MiB" if (v_used is not None and v_tot is not None) else "N/A"
    ram_color = GREEN if ram_av >= 10.0 else (YELLOW if ram_av >= 6.0 else RED)

    put(f" {BOLD}Strata API{RESET} : {s_badge}  {CYAN}http://127.0.0.1:{STRATA_PORT}/v1{RESET}  | 稼働モデル: {WHITE}{pad_or_trim(s_model, max(16, w - 58)).strip()}{RESET}")
    npu_extra = f"({n_rss:.0f} MB)" if n_stat == "RUNNING" else ""
    put(
        f" {BOLD}Intel NPU {RESET} : {n_badge}  {CYAN}http://127.0.0.1:{NPU_PORT}{RESET} {DIM}{npu_extra}{RESET}  | "
        f"空きRAM: {ram_color}{ram_av:.2f}/{ram_tot:.1f} GB{RESET}  | VRAM: {BRIGHT_CYAN}{vram_str}{RESET}"
    )
    if busy:
        put(f" {YELLOW}{BOLD}⏳ {busy}{RESET}")
    else:
        put(f" {DIM}操作: [↑/↓] 移動  [Space] 選択/トグル  [Enter] 決定/即切替  [←/→] 値変更  [q] 終了(稼働維持)  [Q] 全停止終了{RESET}")
    put(f"{GRAY}" + "─" * w + f"{RESET}")

    # Menu items
    for i, it in enumerate(items):
        k = it["kind"]
        selected_row = (i == cursor)
        if k == "header":
            put(f" {BRIGHT_CYAN}{BOLD}▸ {it['text']}{RESET}")
            continue
        if k == "info":
            put(f" {DIM}{it['text']}{RESET}")
            continue

        prefix = "❯ " if selected_row else "  "
        if k == "model":
            m: ModelEntry = it["entry"]
            radio = "(*)" if it["index"] == sel_idx else "( )"
            is_live = (s_stat == "RUNNING" and s_path and Path(s_path).resolve() == m.path.resolve())
            live_tag = " [LIVE]" if is_live else ""
            raw = f"{prefix}{radio} {m.label}  [{m.size_gb:.2f} GB]{live_tag}  ({m.path.name})"
            if selected_row:
                put(f"{BG_SELECT}{pad_or_trim(raw, w)}{RESET}")
            elif is_live:
                put(f"{GREEN}{pad_or_trim(raw, w)}{RESET}")
            else:
                put(pad_or_trim(raw, w))
        elif k == "opt_turbo":
            chk = "[x]" if turbo else "[ ]"
            desc = "ON (tail-skip=4: 最大28 tok/s ターボ)" if turbo else "OFF (tail-skip=0: 完全無劣化 推奨)"
            raw = f"{prefix}{chk} ターボモード           : {desc}"
            put(f"{BG_SELECT}{pad_or_trim(raw, w)}{RESET}" if selected_row else pad_or_trim(raw, w))
        elif k == "opt_npu":
            chk = "[x]" if use_npu else "[ ]"
            desc = "ON (OpenVINO NPU :18082 を同時起動)" if use_npu else "OFF (LLM単体起動)"
            raw = f"{prefix}{chk} Intel NPU 記憶サーバ   : {desc}"
            put(f"{BG_SELECT}{pad_or_trim(raw, w)}{RESET}" if selected_row else pad_or_trim(raw, w))
        elif k == "opt_effort":
            raw = f"{prefix}    思考レベル (effort)    : < {effort} >   (low / medium / high)"
            put(f"{BG_SELECT}{pad_or_trim(raw, w)}{RESET}" if selected_row else pad_or_trim(raw, w))
        elif k == "opt_ctx":
            raw = f"{prefix}    最大コンテキスト長     : < {ctx // 1024}K ({ctx}) >   (64K / 32K / 16K)"
            put(f"{BG_SELECT}{pad_or_trim(raw, w)}{RESET}" if selected_row else pad_or_trim(raw, w))
        elif k == "opt_threads":
            raw = f"{prefix}    CPU スレッド数         : < {threads} >   (4 / 6 / 8)"
            put(f"{BG_SELECT}{pad_or_trim(raw, w)}{RESET}" if selected_row else pad_or_trim(raw, w))
        elif k == "act_start":
            raw = f"{prefix}▶ 起動 / 選択モデルへロード切替 (Start / Switch)"
            put(f"{BG_SELECT}{pad_or_trim(raw, w)}{RESET}" if selected_row else f"{GREEN}{pad_or_trim(raw, w)}{RESET}")
        elif k == "act_stop":
            raw = f"{prefix}■ 全停止 (Stop Strata + NPU / VRAM・RAM解放)"
            put(f"{BG_SELECT}{pad_or_trim(raw, w)}{RESET}" if selected_row else f"{RED}{pad_or_trim(raw, w)}{RESET}")
        elif k == "act_toggle_npu":
            act_txt = "停止" if n_stat == "RUNNING" else "起動"
            raw = f"{prefix}◈ Intel NPU 記憶サーバのみ {act_txt}"
            put(f"{BG_SELECT}{pad_or_trim(raw, w)}{RESET}" if selected_row else pad_or_trim(raw, w))
        elif k == "act_open_web":
            raw = f"{prefix}🌐 ブラウザで Strata Web UI を開く (http://127.0.0.1:{STRATA_PORT}/)"
            put(f"{BG_SELECT}{pad_or_trim(raw, w)}{RESET}" if selected_row else pad_or_trim(raw, w))
        elif k == "act_rescan":
            raw = f"{prefix}↻ モデル一覧を再スキャン (D:\\ai_models)"
            put(f"{BG_SELECT}{pad_or_trim(raw, w)}{RESET}" if selected_row else pad_or_trim(raw, w))
        elif k == "act_quit":
            raw = f"{prefix}✕ TUI を閉じる (稼働中のサーバはそのままバックグラウンド維持)"
            put(f"{BG_SELECT}{pad_or_trim(raw, w)}{RESET}" if selected_row else f"{DIM}{pad_or_trim(raw, w)}{RESET}")

    # Bottom Telemetry & Logs
    put(f"{GRAY}" + "─" * w + f"{RESET}")
    if telem:
        put(f" {CYAN}最新Strata実測:{RESET} {pad_or_trim(telem, w - 18)}")
    max_log_lines = max(2, min(5, rows - len(buf) - 2))
    for line in logs[-max_log_lines:]:
        put(f" {DIM}{pad_or_trim(line, w - 2)}{RESET}")

    buf.append(f"{ESC}[J")  # Clear remaining lines to bottom
    return "".join(buf)


def run_tui() -> int:
    enable_windows_vt()
    state = AppState(models=scan_models())
    ctrl = StackController(state)
    state.add_log(f"モデル {len(state.models)} 件を検出 (D:\\ai_models)。矢印 + Space/Enter で操作できます。")

    # Initial sync before first paint
    ctrl.poll_once()
    # Pre-select currently live model if running
    if state.strata_active_path:
        for i, m in enumerate(state.models):
            try:
                if m.path.resolve() == Path(state.strata_active_path).resolve():
                    state.selected_model_idx = i
                    break
            except Exception:
                pass

    # Background telemetry monitor thread
    def monitor_loop() -> None:
        while not state.stop_event.is_set():
            ctrl.poll_once()
            state.stop_event.wait(1.2)

    mon_t = threading.Thread(target=monitor_loop, daemon=True)
    mon_t.start()

    items = build_menu_items(state)
    selectable = [i for i, it in enumerate(items) if is_selectable(it)]
    cursor = selectable[0] if selectable else 0

    def move_cursor(delta: int) -> None:
        nonlocal cursor
        if not selectable:
            return
        pos = selectable.index(cursor) if cursor in selectable else 0
        cursor = selectable[(pos + delta) % len(selectable)]

    def cycle_opt(kind: str, delta: int = 1) -> None:
        with state.lock:
            if kind == "opt_turbo":
                state.tail_skip_turbo = not state.tail_skip_turbo
            elif kind == "opt_npu":
                state.use_npu = not state.use_npu
            elif kind == "opt_effort":
                vals = ["low", "medium", "high"]
                state.reasoning_effort = vals[(vals.index(state.reasoning_effort) + delta) % len(vals)]
            elif kind == "opt_ctx":
                vals = [65536, 32768, 16384]
                state.max_context = vals[(vals.index(state.max_context) + delta) % len(vals)]
            elif kind == "opt_threads":
                vals = [4, 6, 8]
                state.threads = vals[(vals.index(state.threads) + delta) % len(vals)]

    # Enter alternate screen buffer & hide cursor
    sys.stdout.write(f"{ESC}[?1049h{ESC}[?25l")
    sys.stdout.flush()

    stop_on_exit = False
    last_render = 0.0
    dirty = True

    try:
        while True:
            key = read_key_windows()
            if key is not None:
                dirty = True
                if key in ("UP", "k"):
                    move_cursor(-1)
                elif key in ("DOWN", "j"):
                    move_cursor(1)
                elif key == "LEFT":
                    cycle_opt(items[cursor]["kind"], -1)
                elif key == "RIGHT":
                    cycle_opt(items[cursor]["kind"], 1)
                elif key == "q" or key == "QUIT":
                    break
                elif key == "Q":
                    stop_on_exit = True
                    break
                elif key == "r":
                    state.models = scan_models()
                    state.selected_model_idx = min(state.selected_model_idx, max(0, len(state.models) - 1))
                    items = build_menu_items(state)
                    selectable = [i for i, it in enumerate(items) if is_selectable(it)]
                    cursor = selectable[0] if selectable else 0
                    state.add_log(f"モデル再スキャン完了: {len(state.models)} 件")
                elif key in ("SPACE", "ENTER"):
                    it = items[cursor]
                    k = it["kind"]
                    if k == "model":
                        with state.lock:
                            state.selected_model_idx = it["index"]
                        if key == "ENTER":
                            threading.Thread(target=ctrl.start_or_switch_stack, daemon=True).start()
                        else:
                            state.add_log(f"モデル選択: {it['entry'].label} (Enterで即ロード)")
                    elif k.startswith("opt_"):
                        cycle_opt(k, 1)
                    elif k == "act_start":
                        threading.Thread(target=ctrl.start_or_switch_stack, daemon=True).start()
                    elif k == "act_stop":
                        threading.Thread(target=ctrl.stop_all, daemon=True).start()
                    elif k == "act_toggle_npu":
                        threading.Thread(target=ctrl.toggle_npu_only, daemon=True).start()
                    elif k == "act_open_web":
                        webbrowser.open(f"http://127.0.0.1:{STRATA_PORT}/")
                        state.add_log(f"ブラウザで http://127.0.0.1:{STRATA_PORT}/ を開きました")
                    elif k == "act_rescan":
                        state.models = scan_models()
                        state.selected_model_idx = min(state.selected_model_idx, max(0, len(state.models) - 1))
                        items = build_menu_items(state)
                        selectable = [i for i, it in enumerate(items) if is_selectable(it)]
                        cursor = selectable[0] if selectable else 0
                        state.add_log(f"モデル再スキャン完了: {len(state.models)} 件")
                    elif k == "act_quit":
                        break

            now = time.perf_counter()
            if dirty or (now - last_render) >= 0.4:
                frame = render_frame(state, items, cursor)
                sys.stdout.write(frame)
                sys.stdout.flush()
                last_render = now
                dirty = False
            time.sleep(0.03)
    finally:
        state.stop_event.set()
        if stop_on_exit:
            ctrl.stop_all()
        # Restore main screen & show cursor
        sys.stdout.write(f"{ESC}[?25h{ESC}[?1049l")
        sys.stdout.flush()

    if stop_on_exit:
        print("全サーバ（4gbVramStrata + Intel NPU）を停止して終了しました。")
    else:
        print("TUIを終了しました（稼働中のサーバはバックグラウンドで維持されています）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_tui())
