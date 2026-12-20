from __future__ import annotations

import json
import os
import random
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
from bisect import bisect_right
from collections import deque
from pathlib import Path
from typing import Any, Optional

import numpy as np
import sounddevice as sd
import soundfile as sf
from rich.cells import cell_len, set_cell_size
from rich.style import Style
from rich.text import Text
from textual import events, on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widget import Widget
from textual.widgets import (
    Button,
    Checkbox,
    DataTable,
    DirectoryTree,
    Footer,
    Input,
    Label,
    OptionList,
    Static,
    TabbedContent,
    TabPane,
)
from textual.widgets.option_list import Option

try:
    import yt_dlp
except ImportError:  # pragma: no cover
    yt_dlp = None

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
LOCAL_EXT = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".webm"}
SOUNDFILE_EXT = {".mp3", ".wav", ".flac", ".ogg"}
STREAM_SR = 44100
FFT_SIZE = 2048
TARGET_FPS = 30
BLOCKS = " ▁▂▃▄▅▆▇█"
BRAILLE_BITS = (
    (0x01, 0x02, 0x04, 0x40),
    (0x08, 0x10, 0x20, 0x80),
)
LOOP_MODES = ("ALL", "ONE", "OFF")
PING_HOST = "8.8.8.8"
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

LRC_TIME_RE = re.compile(r"\[(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?\]")
LRC_OFFSET_RE = re.compile(r"\[offset:\s*([+-]?\d+)\s*\]", re.IGNORECASE)
LRC_TAG_RE = re.compile(r"^\[[a-zA-Z]{1,12}:.*\]$")
ENHANCED_TAG_RE = re.compile(r"<\d{1,3}:\d{2}(?:[.:]\d{1,3})?>")
YT_NOISE_RE = re.compile(
    r"[\(\[][^\)\]]*(?:official|music\s*video|lyric|lyrics|audio|video|m/?v|hd|4k|hq|"
    r"visualizer|live|lirik|terjemahan|karaoke|remaster|full\s*album|explicit|clean|prod\.)[^\)\]]*[\)\]]",
    re.IGNORECASE,
)

# Colour palette
BG = "#0b0f17"
PANEL = "#0e1522"
LINE = "#26324a"
C_TEXT = "#d7e0ee"
C_SOFT = "#c3d0de"
C_UP = "#98a8bc"
C_MUTED = "#7b8aa3"
C_ACCENT = "#1ed760"
C_CYAN = "#00d2ff"
C_AMBER = "#ffd246"
C_RED = "#ff646e"


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def fit_text(s: str, max_w: int) -> str:
    """Clip to a display width, adding an ellipsis when something was cut."""
    if max_w <= 0:
        return ""
    s = s.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    if cell_len(s) <= max_w:
        return s
    return set_cell_size(s, max_w - 1).rstrip() + "…"


def pad_text(s: str, width: int) -> str:
    clipped = fit_text(s, width)
    return clipped + " " * max(0, width - cell_len(clipped))


def center_text(s: str, width: int) -> str:
    clipped = fit_text(s, width)
    tw = cell_len(clipped)
    if tw >= width:
        return clipped
    left = (width - tw) // 2
    return " " * left + clipped + " " * (width - tw - left)


def sanitize_filename(raw: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", raw).strip(" .")
    return cleaned[:80] if cleaned else "track"


def gradient_rgb(t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    stops = (
        (0.00, (0, 210, 255)),
        (0.45, (30, 225, 130)),
        (0.78, (255, 220, 65)),
        (1.00, (255, 65, 120)),
    )
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t <= t1:
            f = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
            return (
                int(c0[0] + (c1[0] - c0[0]) * f),
                int(c0[1] + (c1[1] - c0[1]) * f),
                int(c0[2] + (c1[2] - c0[2]) * f),
            )
    return stops[-1][1]


def hex_rgb(rgb: tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


PALETTE_N = 48
_GRAD = [gradient_rgb(i / (PALETTE_N - 1)) for i in range(PALETTE_N)]
PALETTE = [Style(color=hex_rgb(c)) for c in _GRAD]
DIM_PALETTE = [Style(color=hex_rgb(tuple(int(v * 0.32) for v in c))) for c in _GRAD]
REV_PALETTE = [Style(color=BG, bgcolor=hex_rgb(c)) for c in _GRAD]
PEAK_STYLE = Style(color="#f5f8ff", bold=True)


def format_time(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "--:--"
    total = int(seconds)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def format_lrc_time(seconds: float) -> str:
    total_cs = max(0, int(round(seconds * 100.0)))
    mins, rem = divmod(total_cs, 6000)
    secs, cs = divmod(rem, 100)
    return f"[{mins:02d}:{secs:02d}.{cs:02d}]"


def track_key(track: dict | None) -> str:
    if not track:
        return ""
    if track.get("source") == "youtube":
        return f"yt:{track.get('video_id') or track.get('url', '')}"
    path_str = str(track.get("path", ""))
    try:
        return f"loc:{str(Path(path_str).resolve())}"
    except Exception:
        return f"loc:{path_str}"


def clean_artist(artist: str) -> str:
    artist = re.sub(r"\s*-\s*Topic$", "", artist, flags=re.IGNORECASE)
    artist = re.sub(r"\s*(VEVO|Official)$", "", artist, flags=re.IGNORECASE).strip()
    return "" if artist.lower() in ("local", "lokal", "youtube", "unknown") else artist


def clean_title(title: str) -> str:
    title = title.split("|")[0]
    title = re.sub(r"^\d{1,2}\s*[\.\-_]\s+", "", title)
    title = YT_NOISE_RE.sub("", title)
    return re.sub(r"\s+", " ", title).strip(" -_")


def clean_track_query(track: dict) -> str:
    title = clean_title(str(track.get("title") or "").strip())
    artist = clean_artist(str(track.get("artist") or "").strip())
    if " - " in title or " — " in title or " – " in title:
        return title
    if artist and artist.lower() not in title.lower():
        return f"{artist} {title}".strip()
    return title


def build_lrclib_queries(track: dict, custom_query: str = "") -> list[str]:
    if custom_query.strip():
        return [custom_query.strip()]
    queries: list[str] = []
    title = clean_title(str(track.get("title") or "").strip())
    artist = clean_artist(str(track.get("artist") or "").strip())

    for sep in (" - ", " — ", " – "):
        if sep in title:
            left, right = [p.strip() for p in title.split(sep, 1)]
            if left and right:
                right_clean = re.sub(r"\s+(ft\.?|feat\.?)\s+.*$", "", right, flags=re.IGNORECASE).strip()
                queries.append(f"{left} {right_clean}".strip())
                if right_clean and right_clean != right:
                    queries.append(f"{left} {right}".strip())
                queries.append(right_clean or right)
            break

    base_no_feat = re.sub(r"\s+(ft\.?|feat\.?)\s+.*$", "", title, flags=re.IGNORECASE).strip()
    if artist:
        queries.append(f"{artist} {base_no_feat}".strip())
    if base_no_feat:
        queries.append(base_no_feat)

    uniq: list[str] = []
    seen: set[str] = set()
    for q in queries:
        k = q.lower()
        if q and k not in seen:
            seen.add(k)
            uniq.append(q)
    return uniq[:3]


def parse_lyrics_text(raw: str) -> tuple[str, list[tuple[float, str]], list[str]]:
    """Return (mode, synced_lines, plain_lines); mode is 'synced' | 'plain' | 'empty'."""
    text = raw.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")

    offset_ms = 0
    for line in lines:
        m = LRC_OFFSET_RE.search(line.strip())
        if m:
            try:
                offset_ms = int(m.group(1))
            except ValueError:
                pass
            break

    synced: list[tuple[float, str]] = []
    plain_candidates: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            plain_candidates.append("")
            continue
        matches = list(LRC_TIME_RE.finditer(stripped))
        if matches:
            content = LRC_TIME_RE.sub("", stripped)
            content = ENHANCED_TAG_RE.sub("", content).strip()
            for m in matches:
                mins = int(m.group(1))
                secs = int(m.group(2))
                frac_s = m.group(3) or ""
                frac = (int(frac_s) / (10 ** len(frac_s))) if frac_s else 0.0
                ts = max(0.0, mins * 60.0 + secs + frac - (offset_ms / 1000.0))
                synced.append((ts, content))
        elif LRC_TAG_RE.match(stripped):
            continue
        else:
            plain_candidates.append(ENHANCED_TAG_RE.sub("", stripped).strip())

    if synced:
        synced.sort(key=lambda item: item[0])
        return "synced", synced, []

    while plain_candidates and plain_candidates[0] == "":
        plain_candidates.pop(0)
    while plain_candidates and plain_candidates[-1] == "":
        plain_candidates.pop()
    if plain_candidates:
        return "plain", [], plain_candidates
    return "empty", [], []


def read_text_file(path: Path) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def fetch_lrclib_lyrics(
    track: dict, custom_query: str = ""
) -> tuple[str, list[tuple[float, str]], list[str], str, str]:
    """Look up lyrics on LRCLIB (no API key). Returns (mode, synced, plain, label, error)."""
    queries = build_lrclib_queries(track, custom_query)
    if not queries:
        return "not_found", [], [], "", "The track has no title to search with."

    target_dur = int(track.get("duration") or 0)
    best_item: dict[str, Any] | None = None
    best_score = -10**9
    last_err = ""
    had_instrumental = False

    for q in queries:
        url = "https://lrclib.net/api/search?" + urllib.parse.urlencode({"q": q})
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Termify/2.0 (https://localhost/termify)", "Accept": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=6.0) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception as exc:
            last_err = f"Could not reach LRCLIB: {exc}"
            continue

        if not isinstance(data, list) or not data:
            continue

        for item in data:
            if not isinstance(item, dict):
                continue
            synced_raw = str(item.get("syncedLyrics") or "").strip()
            plain_raw = str(item.get("plainLyrics") or "").strip()
            if item.get("instrumental") and not synced_raw and not plain_raw:
                had_instrumental = True
                continue
            if not synced_raw and not plain_raw:
                continue

            score = 100 if synced_raw else 30
            item_dur = item.get("duration")
            if target_dur > 0 and isinstance(item_dur, (int, float)):
                diff = abs(float(item_dur) - target_dur)
                if diff <= 3:
                    score += 45
                elif diff <= 8:
                    score += 25
                elif diff <= 15:
                    score += 10
                else:
                    score -= min(40, int(diff))
            if score > best_score:
                best_score = score
                best_item = item

        if best_item is not None and str(best_item.get("syncedLyrics") or "").strip():
            break

    if best_item is None:
        if last_err:
            return "not_found", [], [], "", last_err
        if had_instrumental:
            return "not_found", [], [], "", "This track looks instrumental (no lyrics)."
        return "not_found", [], [], "", f"No lyrics found for '{queries[0]}'."

    synced_raw = str(best_item.get("syncedLyrics") or "").strip()
    plain_raw = str(best_item.get("plainLyrics") or "").strip()
    if synced_raw:
        mode, synced, plain = parse_lyrics_text(synced_raw)
        if mode == "synced":
            return mode, synced, plain, "LRCLIB SYNC", ""
    if plain_raw:
        mode, synced, plain = parse_lyrics_text(plain_raw)
        if mode != "empty":
            return mode, synced, plain, "LRCLIB", ""
    return "not_found", [], [], "", "Empty lyrics response."


# --------------------------------------------------------------------------- #
# Lyrics manager
# --------------------------------------------------------------------------- #
class LyricsManager:
    def __init__(self, lyrics_dir: Path) -> None:
        self.lyrics_dir = lyrics_dir
        self.lock = threading.Lock()
        self.gen = 0
        self.track_key = ""
        self.mode = "empty"  # empty | not_loaded | loading | synced | plain | not_found
        self.synced: list[tuple[float, str]] = []
        self.plain: list[str] = []
        self.source_label = ""
        self.error_msg = ""
        self.offset = 0.0
        self.scroll = 0
        self.last_query = ""
        self._mem_cache: dict[str, dict[str, Any]] = {}

    def _find_local_file(self, track: dict) -> Path | None:
        candidates: list[Path] = []
        explicit = str(track.get("lyrics_path") or "").strip()
        if explicit:
            candidates.append(Path(explicit).expanduser())

        if track.get("source") == "local":
            p_str = str(track.get("path") or "").strip()
            if p_str:
                audio_path = Path(p_str)
                candidates.append(audio_path.with_suffix(".lrc"))
                candidates.append(audio_path.with_suffix(".txt"))
                slug = sanitize_filename(audio_path.stem)
                candidates.append(self.lyrics_dir / f"{slug}.lrc")
                candidates.append(self.lyrics_dir / f"{slug}.txt")
        else:
            vid = sanitize_filename(str(track.get("video_id") or ""))
            if vid and vid != "track":
                candidates.append(self.lyrics_dir / f"yt_{vid}.lrc")
                candidates.append(self.lyrics_dir / f"yt_{vid}.txt")
            slug = sanitize_filename(str(track.get("title") or ""))
            if slug:
                candidates.append(self.lyrics_dir / f"{slug}.lrc")
                candidates.append(self.lyrics_dir / f"{slug}.txt")

        for c in candidates:
            try:
                if c.is_file():
                    return c
            except OSError:
                continue
        return None

    def _apply_local_file(self, key: str, path: Path, offset: float) -> bool:
        try:
            raw = read_text_file(path)
        except Exception as exc:
            with self.lock:
                self.track_key = key
                self.mode = "not_found"
                self.synced = []
                self.plain = []
                self.source_label = ""
                self.error_msg = f"Could not read the lyrics file: {exc}"
                self.offset = offset
                self.scroll = 0
            return False

        mode, synced, plain = parse_lyrics_text(raw)
        if mode == "empty":
            return False
        label = "LOCAL LRC" if mode == "synced" else "LOCAL TXT"
        entry = {"mode": mode, "synced": synced, "plain": plain, "source_label": label, "error_msg": ""}
        with self.lock:
            self._mem_cache[key] = entry
            self.track_key = key
            self.mode = mode
            self.synced = synced
            self.plain = plain
            self.source_label = label
            self.error_msg = ""
            self.offset = offset
            self.scroll = 0
        return True

    def ensure_loaded(self, track: dict | None, allow_online: bool = False) -> None:
        if track is None:
            with self.lock:
                self.gen += 1
                self.track_key = ""
                self.mode = "empty"
                self.synced = []
                self.plain = []
                self.source_label = ""
                self.error_msg = ""
                self.offset = 0.0
                self.scroll = 0
            return

        key = track_key(track)
        offset = float(track.get("lyrics_offset") or 0.0)
        with self.lock:
            if key == self.track_key:
                if self.mode != "not_loaded" or not allow_online:
                    return
            cached = self._mem_cache.get(key)

        if cached is not None:
            with self.lock:
                self.gen += 1
                self.track_key = key
                self.mode = cached["mode"]
                self.synced = list(cached["synced"])
                self.plain = list(cached["plain"])
                self.source_label = cached["source_label"]
                self.error_msg = cached["error_msg"]
                self.offset = offset
                self.scroll = 0
            return

        local_file = self._find_local_file(track)
        if local_file is not None and self._apply_local_file(key, local_file, offset):
            return

        if not allow_online:
            with self.lock:
                self.gen += 1
                self.track_key = key
                self.mode = "not_loaded"
                self.synced = []
                self.plain = []
                self.source_label = ""
                self.error_msg = ""
                self.offset = offset
                self.scroll = 0
            return

        self.search_online(track, custom_query="")

    def search_online(self, track: dict, custom_query: str = "") -> None:
        key = track_key(track)
        offset = float(track.get("lyrics_offset") or 0.0)
        q_label = custom_query.strip() or clean_track_query(track)
        with self.lock:
            self.gen += 1
            gen = self.gen
            self.track_key = key
            self.mode = "loading"
            self.synced = []
            self.plain = []
            self.source_label = ""
            self.error_msg = ""
            self.offset = offset
            self.scroll = 0
            self.last_query = q_label

        track_copy = dict(track)

        def worker() -> None:
            mode, synced, plain, label, err = fetch_lrclib_lyrics(track_copy, custom_query=custom_query)
            entry = {"mode": mode, "synced": synced, "plain": plain, "source_label": label, "error_msg": err}
            with self.lock:
                if gen != self.gen:
                    return
                if mode in ("synced", "plain"):
                    self._mem_cache[key] = entry
                self.mode = mode
                self.synced = synced
                self.plain = plain
                self.source_label = label
                self.error_msg = err
                self.scroll = 0

        threading.Thread(target=worker, daemon=True).start()

    def load_manual_file(self, track: dict, path: Path) -> tuple[bool, str]:
        if not path.is_file():
            return False, f"File not found: {path.name}"
        try:
            raw = read_text_file(path)
        except Exception as exc:
            return False, f"Could not read file: {exc}"
        mode, synced, plain = parse_lyrics_text(raw)
        if mode == "empty":
            return False, "The lyrics file is empty."
        key = track_key(track)
        label = "MANUAL LRC" if mode == "synced" else "MANUAL TXT"
        entry = {"mode": mode, "synced": synced, "plain": plain, "source_label": label, "error_msg": ""}
        with self.lock:
            self.gen += 1
            self._mem_cache[key] = entry
            self.track_key = key
            self.mode = mode
            self.synced = synced
            self.plain = plain
            self.source_label = label
            self.error_msg = ""
            self.offset = 0.0
            self.scroll = 0
        return True, f"Loaded lyrics from {path.name}. Press W to save them next to your library."

    def save_current_to_disk(self, track: dict) -> tuple[bool, Path | None, str]:
        with self.lock:
            mode = self.mode
            synced = list(self.synced)
            plain = list(self.plain)
            offset = self.offset
            key = self.track_key

        if mode not in ("synced", "plain"):
            return False, None, "There are no lyrics to save yet."

        self.lyrics_dir.mkdir(parents=True, exist_ok=True)
        if track.get("source") == "youtube":
            vid = sanitize_filename(str(track.get("video_id") or ""))
            stem = f"yt_{vid}" if vid and vid != "track" else sanitize_filename(str(track.get("title") or "track"))
        else:
            p_str = str(track.get("path") or "")
            stem = sanitize_filename(Path(p_str).stem if p_str else str(track.get("title") or "track"))

        ext = ".lrc" if mode == "synced" else ".txt"
        out_path = self.lyrics_dir / f"{stem}{ext}"

        lines: list[str] = []
        if mode == "synced":
            title = str(track.get("title") or "").strip()
            artist = str(track.get("artist") or "").strip()
            if title:
                lines.append(f"[ti:{title}]")
            if artist and artist.lower() not in ("local", "lokal", "youtube"):
                lines.append(f"[ar:{artist}]")
            shifted: list[tuple[float, str]] = []
            for ts, txt in synced:
                new_ts = max(0.0, ts + offset)
                shifted.append((new_ts, txt))
                lines.append(f"{format_lrc_time(new_ts)}{txt}")
            content = "\n".join(lines) + "\n"
            new_label = "LOCAL LRC"
        else:
            shifted = []
            content = "\n".join(plain) + "\n"
            new_label = "LOCAL TXT"

        try:
            out_path.write_text(content, encoding="utf-8")
        except Exception as exc:
            return False, None, f"Could not save the lyrics file: {exc}"

        with self.lock:
            if key == self.track_key:
                self.source_label = new_label
                if mode == "synced":
                    self.synced = shifted
                    self.offset = 0.0
                self._mem_cache[key] = {
                    "mode": mode,
                    "synced": list(self.synced),
                    "plain": list(self.plain),
                    "source_label": new_label,
                    "error_msg": "",
                }
        return True, out_path, f"Lyrics saved: lyrics/{out_path.name}"

    def adjust_offset(self, delta: float) -> float:
        with self.lock:
            self.offset = round(max(-60.0, min(60.0, self.offset + delta)), 2)
            return self.offset

    def reset_offset(self) -> float:
        with self.lock:
            self.offset = 0.0
            return 0.0

    def scroll_by(self, delta: int) -> None:
        with self.lock:
            if self.mode == "plain":
                self.scroll = max(0, self.scroll + delta)

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "mode": self.mode,
                "synced": list(self.synced),
                "plain": list(self.plain),
                "source_label": self.source_label,
                "error_msg": self.error_msg,
                "offset": self.offset,
                "scroll": self.scroll,
                "last_query": self.last_query,
            }


# --------------------------------------------------------------------------- #
# System status: ping 8.8.8.8, ffmpeg, yt-dlp
# --------------------------------------------------------------------------- #
class SystemStatus:
    """Background checks.

    The network check works like `ping 8.8.8.8`: it measures the round-trip time to
    8.8.8.8 every ~1.5 s and keeps a short history (for the sparkline and packet-loss %).
    It times a TCP handshake (port 443, then 53) so it works everywhere without
    admin rights or a `ping` binary; a refused connection still counts as a reply.
    """

    def __init__(self, host: str = PING_HOST, interval: float = 1.5) -> None:
        self.host = host
        self.interval = interval
        self.lock = threading.Lock()
        self.stop_ev = threading.Event()
        self.wake_ev = threading.Event()
        self.history: deque[Optional[float]] = deque(maxlen=24)
        self.checking = True
        self.ffmpeg_ok = False
        self.ffmpeg_label = "..."
        self.ytdlp_ok = yt_dlp is not None
        self._last_ff = 0.0
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self.stop_ev.set()
        self.wake_ev.set()

    def refresh(self) -> None:
        with self.lock:
            self.checking = True
            self._last_ff = 0.0
        self.wake_ev.set()

    def _ping(self, timeout: float = 1.2) -> Optional[float]:
        for port in (443, 53):
            t0 = time.perf_counter()
            try:
                with socket.create_connection((self.host, port), timeout=timeout):
                    pass
                return (time.perf_counter() - t0) * 1000.0
            except ConnectionRefusedError:
                return (time.perf_counter() - t0) * 1000.0
            except OSError:
                continue
        return None

    def _check_ffmpeg(self) -> tuple[bool, str]:
        path = shutil.which("ffmpeg")
        if not path:
            return False, "Missing"
        try:
            res = subprocess.run(
                [path, "-version"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
                creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            return (res.returncode == 0, "OK" if res.returncode == 0 else "Error")
        except Exception:
            return False, "Error"

    def _loop(self) -> None:
        while not self.stop_ev.is_set():
            self.wake_ev.clear()
            rtt = self._ping()
            now = time.monotonic()
            do_ff = now - self._last_ff > 15.0
            ff = self._check_ffmpeg() if do_ff else None
            with self.lock:
                self.history.append(rtt)
                if ff is not None:
                    self.ffmpeg_ok, self.ffmpeg_label = ff
                    self._last_ff = now
                self.ytdlp_ok = yt_dlp is not None
                self.checking = False
            if self.stop_ev.is_set():
                break
            self.wake_ev.wait(timeout=self.interval)

    def snapshot(self) -> dict:
        with self.lock:
            hist = list(self.history)
            ok = [h for h in hist if h is not None]
            return {
                "checking": self.checking,
                "host": self.host,
                "last": hist[-1] if hist else None,
                "avg": (sum(ok) / len(ok)) if ok else None,
                "loss": (100.0 * (len(hist) - len(ok)) / len(hist)) if hist else 0.0,
                "history": hist,
                "ffmpeg_ok": self.ffmpeg_ok,
                "ffmpeg_label": self.ffmpeg_label,
                "ytdlp_ok": self.ytdlp_ok,
            }


# --------------------------------------------------------------------------- #
# Library persistence
# --------------------------------------------------------------------------- #
def load_library(lib_path: Path) -> list[dict]:
    default = [{"id": "favorites", "name": "Favorites", "tracks": []}]
    if not lib_path.exists():
        return default
    try:
        raw = json.loads(lib_path.read_text(encoding="utf-8"))
        playlists = raw.get("playlists")
        if isinstance(playlists, list):
            cleaned: list[dict] = []
            for pl in playlists:
                if not isinstance(pl, dict):
                    continue
                name = str(pl.get("name", "Playlist")).strip() or "Playlist"
                pid = str(pl.get("id") or uuid.uuid4().hex[:8])
                tracks = pl.get("tracks") if isinstance(pl.get("tracks"), list) else []
                cleaned.append({"id": pid, "name": name, "tracks": [t for t in tracks if isinstance(t, dict)]})
            if cleaned:
                return cleaned
    except Exception:
        pass
    return default


def save_library(lib_path: Path, playlists: list[dict]) -> None:
    payload = {"playlists": playlists}
    tmp = lib_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, lib_path)


def probe_local_duration(path: Path) -> int:
    if path.suffix.lower() in SOUNDFILE_EXT:
        try:
            return int(round(sf.info(str(path)).duration))
        except Exception:
            return 0
    return 0


def build_local_track(path: Path) -> dict:
    return {
        "title": path.stem,
        "artist": "Local",
        "source": "local",
        "path": str(path.resolve()),
        "duration": probe_local_duration(path),
    }


def scan_audio(path: Path, recursive: bool = False) -> list[Path]:
    """Audio files for a file or folder path."""
    try:
        if path.is_file():
            return [path] if path.suffix.lower() in LOCAL_EXT else []
        if path.is_dir():
            it = path.rglob("*") if recursive else path.iterdir()
            return sorted(
                (f for f in it if f.is_file() and f.suffix.lower() in LOCAL_EXT and not f.name.startswith(".")),
                key=lambda p: str(p).lower(),
            )
    except OSError:
        pass
    return []


# --------------------------------------------------------------------------- #
# YouTube helpers
# --------------------------------------------------------------------------- #
def search_youtube(query: str, limit: int = 10) -> tuple[list[dict], str]:
    if yt_dlp is None:
        return [], "yt-dlp is not installed. Run: pip install yt-dlp"
    opts = {"quiet": True, "no_warnings": True, "extract_flat": "in_playlist", "skip_download": True}
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(f"ytsearch{limit}:{query}", download=False)
        entries = info.get("entries") or []
        results: list[dict] = []
        for e in entries:
            if not isinstance(e, dict):
                continue
            vid = e.get("id")
            url = f"https://www.youtube.com/watch?v={vid}" if vid else e.get("url")
            if not url or not str(url).startswith("http"):
                continue
            results.append(
                {
                    "title": str(e.get("title") or "Untitled"),
                    "artist": str(e.get("channel") or e.get("uploader") or "YouTube"),
                    "source": "youtube",
                    "url": str(url),
                    "video_id": str(vid or ""),
                    "duration": int(e["duration"]) if isinstance(e.get("duration"), (int, float)) else 0,
                }
            )
        if not results:
            return [], "No YouTube results for that search."
        return results, ""
    except Exception as exc:
        return [], f"YouTube search failed: {exc}"


def fetch_youtube_mix(track: dict, seen_ids: set[str], limit: int = 15) -> tuple[list[dict], str]:
    if yt_dlp is None:
        return [], "yt-dlp is not installed."

    vid = str(track.get("video_id") or "").strip()
    results: list[dict] = []
    local_seen = set(seen_ids)
    if vid:
        local_seen.add(vid)

    def collect_entries(entries: list) -> None:
        for e in entries:
            if not isinstance(e, dict):
                continue
            eid = str(e.get("id") or "").strip()
            if not eid or eid in local_seen:
                continue
            title = str(e.get("title") or "").strip()
            if not title or title.lower() in ("[deleted video]", "[private video]"):
                continue
            dur = int(e["duration"]) if isinstance(e.get("duration"), (int, float)) else 0
            if dur > 900:  # skip anything over 15 min, it is rarely a "next song"
                continue
            local_seen.add(eid)
            results.append(
                {
                    "title": title,
                    "artist": str(e.get("channel") or e.get("uploader") or "YouTube"),
                    "source": "youtube",
                    "url": f"https://www.youtube.com/watch?v={eid}",
                    "video_id": eid,
                    "duration": dur,
                }
            )
            if len(results) >= limit:
                break

    if vid:  # 1) the official YouTube Mix (list=RD<id>)
        mix_opts = {
            "quiet": True,
            "no_warnings": True,
            "extract_flat": "in_playlist",
            "skip_download": True,
            "noplaylist": False,
            "playlistend": min(50, limit + 15),
        }
        try:
            with yt_dlp.YoutubeDL(mix_opts) as ydl:
                info = ydl.extract_info(f"https://www.youtube.com/watch?v={vid}&list=RD{vid}", download=False)
            collect_entries(info.get("entries") or [])
        except Exception:
            pass

    if len(results) < 3:  # 2) fallback: related search
        base_q = clean_track_query(track)
        if base_q:
            artist = clean_artist(str(track.get("artist") or "").strip())
            fallback_q = f"{artist} {base_q}" if artist and artist.lower() not in base_q.lower() else f"{base_q} mix"
            fb_opts = {"quiet": True, "no_warnings": True, "extract_flat": "in_playlist", "skip_download": True}
            try:
                with yt_dlp.YoutubeDL(fb_opts) as ydl:
                    info = ydl.extract_info(f"ytsearch{limit + 8}:{fallback_q}", download=False)
                collect_entries(info.get("entries") or [])
            except Exception as exc:
                if not results:
                    return [], f"Could not fetch recommendations: {exc}"

    if not results:
        return [], "No new recommendations found."
    return results, ""


# --------------------------------------------------------------------------- #
# Audio engine
# --------------------------------------------------------------------------- #
class RingAudioBuffer:
    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.buf = np.zeros((capacity, 2), dtype=np.float32)
        self.read_idx = 0
        self.write_idx = 0
        self.count = 0

    def clear(self) -> None:
        self.read_idx = 0
        self.write_idx = 0
        self.count = 0

    def write(self, chunk: np.ndarray) -> int:
        avail = self.capacity - self.count
        if avail <= 0:
            return 0
        take = min(len(chunk), avail)
        first = min(take, self.capacity - self.write_idx)
        self.buf[self.write_idx:self.write_idx + first] = chunk[:first]
        second = take - first
        if second > 0:
            self.buf[:second] = chunk[first:take]
        self.write_idx = (self.write_idx + take) % self.capacity
        self.count += take
        return take

    def read_raw(self, outdata: np.ndarray, frames: int) -> int:
        take = min(frames, self.count)
        if take > 0:
            first = min(take, self.capacity - self.read_idx)
            outdata[:first] = self.buf[self.read_idx:self.read_idx + first]
            second = take - first
            if second > 0:
                outdata[first:take] = self.buf[:second]
            self.read_idx = (self.read_idx + take) % self.capacity
            self.count -= take
        if take < frames:
            outdata[take:] = 0
        return take


class AudioEngine:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.stream: Any = None
        self.proc: subprocess.Popen | None = None
        self.stop_ev = threading.Event()
        self.load_gen = 0

        self.mode = "none"  # "none" | "local" | "ffmpeg"
        self.data: np.ndarray | None = None
        self.ring = RingAudioBuffer(STREAM_SR * 8)
        self.sr = STREAM_SR
        self.pos = 0
        self.total_frames = 0
        self.stream_eof = False
        self.loading = False
        self.paused = False
        self.muted = False
        self.volume = 0.8
        self.track_ended = False
        self.error_msg = ""

        self.current_track: dict | None = None
        self._cached_url = ""
        self._cached_headers: dict[str, str] = {}
        self._cached_track_id = ""

        self.vis_buf = np.zeros(FFT_SIZE, dtype=np.float32)

    def _push_vis(self, stereo_chunk: np.ndarray) -> None:
        n = len(stereo_chunk)
        if n <= 0:
            return
        mono = stereo_chunk.mean(axis=1)
        if n >= FFT_SIZE:
            self.vis_buf[:] = mono[-FFT_SIZE:]
        else:
            self.vis_buf[:-n] = self.vis_buf[n:]
            self.vis_buf[-n:] = mono

    def _callback(self, outdata, frames, time_info, status) -> None:
        with self.lock:
            if self.paused or self.loading or self.track_ended or self.mode == "none":
                outdata.fill(0)
                self.vis_buf *= 0.68
                return

            gain = 0.0 if self.muted else self.volume
            if self.mode == "local" and self.data is not None:
                end = self.pos + frames
                chunk = self.data[self.pos:end]
                n = len(chunk)
                if n > 0:
                    outdata[:n] = chunk * gain
                    if n < frames:
                        outdata[n:] = 0
                    self._push_vis(chunk)
                else:
                    outdata.fill(0)
                self.pos += n
                if self.pos >= self.total_frames:
                    self.track_ended = True
            elif self.mode == "ffmpeg":
                taken = self.ring.read_raw(outdata, frames)
                if taken > 0:
                    self._push_vis(outdata[:taken])
                    outdata[:taken] *= gain
                    self.pos += taken
                else:
                    self.vis_buf *= 0.85
                if self.stream_eof and self.ring.count == 0:
                    self.track_ended = True
            else:
                outdata.fill(0)
                self.vis_buf *= 0.7

    def _stop_active(self) -> None:
        with self.lock:
            self.stop_ev.set()
            self.stop_ev = threading.Event()
            stream = self.stream
            proc = self.proc
            self.stream = None
            self.proc = None
            self.ring.clear()
            self.vis_buf.fill(0)
            self.track_ended = False
            self.stream_eof = False
            self.loading = False
            self.mode = "none"
            self.data = None

        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

    def play_track(self, track: dict, start_sec: float = 0.0, reuse_yt_cache: bool = False) -> None:
        self._stop_active()
        with self.lock:
            self.load_gen += 1
            gen = self.load_gen
            stop_ev = self.stop_ev
            self.current_track = dict(track)
            self.paused = False
            self.error_msg = ""
            self.pos = int(max(0.0, start_sec) * STREAM_SR)
            self.total_frames = int((track.get("duration") or 0) * STREAM_SR)
            self.loading = True

        if track.get("source", "local") == "local":
            self._start_local(track, start_sec, gen, stop_ev)
        else:
            threading.Thread(
                target=self._load_youtube_worker,
                args=(track, start_sec, gen, stop_ev, reuse_yt_cache),
                daemon=True,
            ).start()

    def _start_local(self, track: dict, start_sec: float, gen: int, stop_ev: threading.Event) -> None:
        path = Path(track.get("path", ""))
        if not path.exists():
            with self.lock:
                self.loading = False
                self.error_msg = f"File not found: {path.name}"
            return

        try:
            data, sr = sf.read(str(path), dtype="float32", always_2d=True)
            if len(data) == 0:
                raise ValueError("The audio file is empty.")
            if data.shape[1] == 1:
                data = np.repeat(data, 2, axis=1)
            elif data.shape[1] > 2:
                left = data[:, 0::2].mean(axis=1, keepdims=True)
                right = data[:, 1::2].mean(axis=1, keepdims=True)
                data = np.concatenate([left, right], axis=1)

            stream = sd.OutputStream(
                samplerate=sr, channels=2, blocksize=1024, dtype="float32", callback=self._callback
            )
            cancelled = False
            with self.lock:
                if gen != self.load_gen or stop_ev.is_set():
                    cancelled = True
                else:
                    self.data = data
                    self.sr = sr
                    self.total_frames = len(data)
                    self.pos = min(len(data) - 1, int(max(0.0, start_sec) * sr))
                    self.mode = "local"
                    self.loading = False
                    self.stream = stream
                    stream.start()
            if cancelled:
                stream.close()
        except Exception as sf_exc:
            if shutil.which("ffmpeg"):
                threading.Thread(
                    target=self._run_ffmpeg_stream,
                    args=(str(path), {}, False, start_sec, int(track.get("duration") or 0), gen, stop_ev),
                    daemon=True,
                ).start()
            else:
                with self.lock:
                    self.loading = False
                    self.error_msg = f"Could not read {path.name}: {sf_exc}"

    def _load_youtube_worker(
        self, track: dict, start_sec: float, gen: int, stop_ev: threading.Event, reuse_cache: bool
    ) -> None:
        if yt_dlp is None:
            with self.lock:
                if gen == self.load_gen:
                    self.loading = False
                    self.error_msg = "yt-dlp is not installed. Run: pip install yt-dlp"
            return
        if not shutil.which("ffmpeg"):
            with self.lock:
                if gen == self.load_gen:
                    self.loading = False
                    self.error_msg = "ffmpeg not found in PATH (required for YouTube streaming)."
            return

        url = str(track.get("url", ""))
        tid = str(track.get("video_id") or url)
        duration = int(track.get("duration") or 0)

        stream_url = ""
        headers: dict[str, str] = {}
        with self.lock:
            if reuse_cache and self._cached_track_id == tid and self._cached_url:
                stream_url = self._cached_url
                headers = dict(self._cached_headers)

        if not stream_url:
            opts = {"format": "bestaudio/best", "quiet": True, "no_warnings": True, "noplaylist": True}
            try:
                with yt_dlp.YoutubeDL(opts) as ydl:
                    info = ydl.extract_info(url, download=False)
                stream_url = str(info.get("url") or "")
                headers = info.get("http_headers") or {}
                if isinstance(info.get("duration"), (int, float)):
                    duration = int(info["duration"])
                if not stream_url:
                    raise ValueError("Empty stream URL.")
                with self.lock:
                    if gen != self.load_gen or stop_ev.is_set():
                        return
                    self._cached_url = stream_url
                    self._cached_headers = dict(headers)
                    self._cached_track_id = tid
                    if self.current_track is not None and duration > 0:
                        self.current_track["duration"] = duration
            except Exception as exc:
                with self.lock:
                    if gen == self.load_gen:
                        self.loading = False
                        self.error_msg = f"Could not load the YouTube stream: {exc}"
                return

        self._run_ffmpeg_stream(stream_url, headers, True, start_sec, duration, gen, stop_ev)

    def _run_ffmpeg_stream(
        self,
        source: str,
        headers: dict[str, str],
        is_remote: bool,
        start_sec: float,
        duration: int,
        gen: int,
        stop_ev: threading.Event,
    ) -> None:
        cmd = ["ffmpeg", "-nostdin", "-loglevel", "error"]
        if is_remote and source.startswith("http"):
            cmd.extend(["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "5"])
            if headers:
                hdr = "".join(f"{k}: {v}\r\n" for k, v in headers.items())
                cmd.extend(["-headers", hdr])
        if start_sec > 0.0:
            cmd.extend(["-ss", f"{start_sec:.2f}"])
        cmd.extend(["-i", source, "-vn", "-ac", "2", "-ar", str(STREAM_SR), "-f", "f32le", "pipe:1"])

        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            stream = sd.OutputStream(
                samplerate=STREAM_SR, channels=2, blocksize=1024, dtype="float32", callback=self._callback
            )
        except Exception as exc:
            with self.lock:
                if gen == self.load_gen:
                    self.loading = False
                    self.error_msg = f"Could not start ffmpeg: {exc}"
            return

        cancelled = False
        with self.lock:
            if gen != self.load_gen or stop_ev.is_set():
                cancelled = True
            else:
                self.proc = proc
                self.stream = stream
                self.sr = STREAM_SR
                self.pos = int(max(0.0, start_sec) * STREAM_SR)
                self.total_frames = int(max(0, duration) * STREAM_SR)
                self.ring.clear()
                self.mode = "ffmpeg"
                self.stream_eof = False
                self.loading = True

        if cancelled:
            try:
                stream.close()
            except Exception:
                pass
            try:
                proc.terminate()
            except Exception:
                pass
            return

        pending = b""
        started = False
        total_written = 0
        try:
            assert proc.stdout is not None
            while not stop_ev.is_set():
                raw = proc.stdout.read(16384)
                if not raw:
                    break
                data_bytes = pending + raw
                usable = (len(data_bytes) // 8) * 8
                pending = data_bytes[usable:]
                if usable == 0:
                    continue
                chunk = np.frombuffer(data_bytes[:usable], dtype="<f4").reshape(-1, 2).copy()
                offset = 0
                while offset < len(chunk) and not stop_ev.is_set():
                    with self.lock:
                        if gen != self.load_gen:
                            return
                        w = self.ring.write(chunk[offset:])
                    offset += w
                    total_written += w
                    if not started and total_written >= STREAM_SR // 4:
                        with self.lock:
                            if gen == self.load_gen and not stop_ev.is_set():
                                self.loading = False
                                stream.start()
                                started = True
                    if offset < len(chunk):
                        time.sleep(0.02)

            if not stop_ev.is_set():
                close_stream = None
                with self.lock:
                    if gen == self.load_gen:
                        if not started and total_written > 0:
                            self.loading = False
                            stream.start()
                            started = True
                        elif total_written == 0:
                            self.loading = False
                            self.error_msg = "Empty stream / playback failed (check your connection or ffmpeg)."
                            if self.stream is stream:
                                close_stream = self.stream
                                self.stream = None
                        self.stream_eof = True
                if close_stream is not None:
                    try:
                        close_stream.close()
                    except Exception:
                        pass
        finally:
            try:
                proc.wait(timeout=0.5)
            except Exception:
                pass

    def update_track_meta(self, field: str, value: Any) -> None:
        with self.lock:
            if self.current_track is not None:
                self.current_track[field] = value

    def seek_to(self, target_sec: float) -> None:
        """Jump to an absolute position (seconds)."""
        with self.lock:
            if self.mode == "none" or self.current_track is None:
                return
            if self.mode == "local" and self.data is not None:
                self.pos = max(0, min(self.total_frames - 1, int(target_sec * self.sr)))
                self.track_ended = False
                return
            tot_sec = self.total_frames / self.sr if self.sr else 0.0
            track = dict(self.current_track)
            target = max(0.0, target_sec)
            if tot_sec > 2.0:
                target = min(tot_sec - 1.0, target)
        self.play_track(track, start_sec=target, reuse_yt_cache=(track.get("source") == "youtube"))

    def seek(self, delta_sec: float) -> None:
        with self.lock:
            cur = self.pos / self.sr if self.sr else 0.0
        self.seek_to(cur + delta_sec)

    def change_volume(self, delta: float) -> None:
        with self.lock:
            self.volume = round(max(0.0, min(1.0, self.volume + delta)), 2)
            self.muted = False

    def set_volume(self, value: float) -> None:
        with self.lock:
            self.volume = round(max(0.0, min(1.0, value)), 2)
            self.muted = False

    def toggle_mute(self) -> None:
        with self.lock:
            self.muted = not self.muted

    def toggle_pause(self) -> None:
        with self.lock:
            if self.mode != "none":
                self.paused = not self.paused

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "vis_buf": self.vis_buf.copy(),
                "sr": self.sr,
                "pos": self.pos,
                "total": self.total_frames,
                "paused": self.paused,
                "muted": self.muted,
                "loading": self.loading,
                "volume": self.volume,
                "mode": self.mode,
                "ended": self.track_ended,
                "error": self.error_msg,
                "track": dict(self.current_track) if self.current_track else None,
            }

    def close(self) -> None:
        self._stop_active()


# --------------------------------------------------------------------------- #
# Visualizer maths
# --------------------------------------------------------------------------- #
def compute_bands(buf: np.ndarray, sr: int, window: np.ndarray, num_bars: int) -> np.ndarray:
    spectrum = np.abs(np.fft.rfft(buf * window)) / (FFT_SIZE / 4.0)
    bin_hz = sr / FFT_SIZE
    max_hz = min(16000.0, sr / 2.0)
    edges = np.geomspace(40.0, max(200.0, max_hz), num_bars + 1)

    raw = np.zeros(num_bars, dtype=np.float32)
    for i in range(num_bars):
        lo = max(1, min(int(edges[i] / bin_hz), len(spectrum) - 1))
        hi = max(lo + 1, min(int(edges[i + 1] / bin_hz), len(spectrum)))
        tilt = 0.9 + 2.1 * (i / max(1, num_bars - 1))
        raw[i] = float(np.max(spectrum[lo:hi])) * tilt

    db = 20.0 * np.log10(np.maximum(raw, 1e-5))
    return np.clip((db + 52.0) / 46.0, 0.0, 1.0).astype(np.float32)


# braille mask for a vertical run lo..hi (0-3) in column sx (0/1)
_MASK = np.zeros((2, 4, 4), dtype=np.int64)
for _sx in range(2):
    for _lo in range(4):
        for _hi in range(_lo, 4):
            _m = 0
            for _j in range(_lo, _hi + 1):
                _m |= BRAILLE_BITS[_sx][_j]
            _MASK[_sx, _lo, _hi] = _m


def braille_masks(y0: np.ndarray, y1: np.ndarray, rows: int) -> np.ndarray:
    """For each sub-pixel column, a filled run y0..y1 -> (rows, cols/2) braille masks."""
    px_w = len(y0)
    sx = np.arange(px_w) & 1
    out = np.zeros((rows, px_w // 2), dtype=np.int64)
    for r in range(rows):
        lo = np.maximum(y0 - 4 * r, 0)
        hi = np.minimum(y1 - 4 * r, 3)
        valid = lo <= hi
        m = np.where(valid, _MASK[sx, np.clip(lo, 0, 3), np.clip(hi, 0, 3)], 0)
        out[r] = m[0::2] | m[1::2]
    return out


def masks_to_str(row: np.ndarray) -> str:
    s = (row.astype("<u4") + 0x2800).tobytes().decode("utf-32-le")
    return s.replace("\u2800", " ")


def append_runs(t: Text, s: str, sid: list[int], styles: list[Style]) -> None:
    """Append `s` to `t`, grouping runs of equal style id (-1 = unstyled)."""
    i, n = 0, len(s)
    while i < n:
        v = sid[i]
        j = i + 1
        while j < n and sid[j] == v:
            j += 1
        t.append(s[i:j], styles[v] if v >= 0 else None)
        i = j


# --------------------------------------------------------------------------- #
# Widgets
# --------------------------------------------------------------------------- #
class Chip(Static):
    """A small clickable pill that runs an app action."""

    def __init__(self, label: str, act: str, tip: str | None = None, **kw: Any) -> None:
        super().__init__(label, markup=False, **kw)
        self.act = act
        if tip:
            self.tooltip = tip

    async def on_click(self, event: events.Click) -> None:
        event.stop()
        await self.app.run_action(self.act)


class ListTable(DataTable):
    """DataTable whose left/right keys seek instead of moving a cursor."""

    def action_cursor_left(self) -> None:
        self.app.action_seek(-5)

    def action_cursor_right(self) -> None:
        self.app.action_seek(5)

    def on_resize(self, event: events.Resize) -> None:
        cb = getattr(self.app, "table_resized", None)
        if cb:
            cb(self)


class StatusBar(Static):
    async def on_click(self, event: events.Click) -> None:
        event.stop()
        await self.app.run_action("recheck")


class NowPlaying(Widget):
    def render(self) -> Text:
        app: TermifyApp = self.app  # type: ignore[assignment]
        snap = app.snap
        track = snap["track"]
        w = max(10, self.size.width)

        if snap["loading"]:
            badge, col = " LOADING ", C_CYAN
        elif snap["paused"]:
            badge, col = " PAUSED ", C_AMBER
        elif track is not None and snap["mode"] != "none":
            badge, col = " PLAYING ", C_ACCENT
        else:
            badge, col = " IDLE ", C_MUTED

        t = Text(no_wrap=True, overflow="crop")
        t.append(badge, Style(color=BG, bgcolor=col, bold=True))
        t.append("  ")
        title = str(track.get("title", "")) if track else "Nothing playing - pick a track or press Y to search YouTube"
        t.append(fit_text(title, w - cell_len(badge) - 2), Style(bold=bool(track), color=C_TEXT if track else C_MUTED))
        t.append("\n")

        if snap["error"]:
            t.append(fit_text(snap["error"], w), Style(color=C_RED))
            return t

        left = Text()
        if track:
            artist = clean_artist(str(track.get("artist", "")))
            src = "YouTube" if track.get("source") == "youtube" else "Local file"
            if artist:
                left.append(artist, Style(color=C_SOFT))
                left.append(f"  ·  {src}", Style(color=C_MUTED))
            else:
                left.append(src, Style(color=C_MUTED))
        flags = Text()
        for label, on_ in (
            ("SHUFFLE", app.shuffle),
            (f"REPEAT {LOOP_MODES[app.loop_idx]}", True),
            ("MIX", app.autoplay_mix),
        ):
            flags.append(f" {label} ", Style(color=BG, bgcolor=C_ACCENT) if on_ else Style(color=C_MUTED, bgcolor="#161f30"))
            flags.append(" ")
        room = w - cell_len(left.plain) - cell_len(flags.plain)
        if room >= 2:
            left.truncate(w - cell_len(flags.plain) - 1, overflow="ellipsis")
            pad = w - cell_len(left.plain) - cell_len(flags.plain)
            t.append_text(left)
            t.append(" " * max(1, pad))
            t.append_text(flags)
        else:
            left.truncate(w, overflow="ellipsis")
            t.append_text(left)
        return t


class SeekBar(Widget):
    """Progress bar. Click or drag to seek."""

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self._x0 = 0
        self._bw = 10
        self._dragging = False
        self._drag_ratio = 0.0

    def _total(self) -> float:
        snap = self.app.snap  # type: ignore[attr-defined]
        return snap["total"] / snap["sr"] if snap["sr"] else 0.0

    def _ratio_at(self, x: int) -> float:
        return max(0.0, min(1.0, (x - self._x0) / max(1, self._bw - 1)))

    def render(self) -> Text:
        snap = self.app.snap  # type: ignore[attr-defined]
        sr = snap["sr"] or 1
        cur = snap["pos"] / sr
        tot = self._total()
        if self._dragging:
            ratio = self._drag_ratio
            cur = ratio * tot
        else:
            ratio = max(0.0, min(1.0, cur / tot)) if tot > 0 else 0.0
        left = f" {format_time(cur)}  "
        right = f"  {format_time(tot if tot > 0 else None)} "
        w = self.size.width
        bw = max(4, w - cell_len(left) - cell_len(right))
        self._x0, self._bw = cell_len(left), bw
        pos = int(round(ratio * (bw - 1)))
        t = Text(no_wrap=True, overflow="crop")
        t.append(left, Style(color=C_SOFT))
        t.append("━" * pos, Style(color=C_ACCENT, bold=True))
        t.append("●", Style(color="#ffffff", bold=True))
        t.append("─" * (bw - pos - 1), Style(color=LINE))
        t.append(right, Style(color=C_MUTED))
        return t

    def on_mouse_down(self, event: events.MouseDown) -> None:
        if self._total() <= 0:
            return
        self.capture_mouse()
        self._dragging = True
        self._drag_ratio = self._ratio_at(event.x)
        self.refresh()

    def on_mouse_move(self, event: events.MouseMove) -> None:
        if self._dragging:
            self._drag_ratio = self._ratio_at(event.x)
            self.refresh()

    def on_mouse_up(self, event: events.MouseUp) -> None:
        if not self._dragging:
            return
        self.release_mouse()
        self._dragging = False
        ratio = self._ratio_at(event.x)
        self.app.audio.seek_to(ratio * self._total())  # type: ignore[attr-defined]
        self.refresh()


class VolumeBar(Widget):
    """  ♪  −  ━━━●────  +  80%   (click the buttons, click/drag the bar, or use the mouse wheel)."""

    BAR_W = 16

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self._drag = False

    def _hit(self, x: int) -> str:
        if x < 3:
            return "mute"
        if x < 6:
            return "down"
        if x < 6 + self.BAR_W:
            return "bar"
        if x < 9 + self.BAR_W:
            return "up"
        return "none"

    def _bar_ratio(self, x: int) -> float:
        return max(0.0, min(1.0, (x - 6) / max(1, self.BAR_W - 1)))

    def render(self) -> Text:
        snap = self.app.snap  # type: ignore[attr-defined]
        vol, muted = snap["volume"], snap["muted"]
        shown = 0.0 if muted else vol
        pos = int(round(shown * (self.BAR_W - 1)))
        btn = Style(color=C_TEXT, bgcolor="#1a2436", bold=True)
        t = Text(no_wrap=True, overflow="crop")
        t.append(" ♪ " if not muted else " ✕ ", Style(color=C_RED if muted else C_ACCENT, bgcolor="#1a2436", bold=True))
        t.append(" − ", btn)
        filled = Style(color=C_ACCENT if not muted else C_MUTED, bold=True)
        t.append("━" * pos, filled)
        t.append("●", Style(color="#ffffff" if not muted else C_MUTED, bold=True))
        t.append("─" * (self.BAR_W - pos - 1), Style(color=LINE))
        t.append(" + ", btn)
        label = " MUTE" if muted else f" {int(round(vol * 100)):>3}%"
        t.append(f"{label:<5}", Style(color=C_RED if muted else C_SOFT))
        return t

    def _apply(self, kind: str, x: int) -> None:
        a = self.app  # type: ignore[assignment]
        if kind == "mute":
            a.audio.toggle_mute()
        elif kind == "down":
            a.audio.change_volume(-0.05)
        elif kind == "up":
            a.audio.change_volume(0.05)
        elif kind == "bar":
            a.audio.set_volume(self._bar_ratio(x))
        self.refresh()

    def on_mouse_down(self, event: events.MouseDown) -> None:
        kind = self._hit(event.x)
        self._apply(kind, event.x)
        if kind == "bar":
            self._drag = True
            self.capture_mouse()

    def on_mouse_move(self, event: events.MouseMove) -> None:
        if self._drag:
            self.app.audio.set_volume(self._bar_ratio(event.x))  # type: ignore[attr-defined]
            self.refresh()

    def on_mouse_up(self, event: events.MouseUp) -> None:
        if self._drag:
            self._drag = False
            self.release_mouse()

    def on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        event.stop()
        self.app.audio.change_volume(0.05)  # type: ignore[attr-defined]
        self.refresh()

    def on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        event.stop()
        self.app.audio.change_volume(-0.05)  # type: ignore[attr-defined]
        self.refresh()


class Visualizer(Widget):
    """Four live visualizer modes. Click it to switch mode."""

    MODE_NAMES = ("Spectrum", "Mirror", "Waveform", "Wave Fill")

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.mode = 0
        self.window = np.hanning(FFT_SIZE).astype(np.float32)
        self.lv = np.zeros(1, dtype=np.float32)
        self.pk = np.zeros(1, dtype=np.float32)
        self.agc = 0.25
        self.env = np.zeros(1, dtype=np.float32)
        self.echo: deque = deque(maxlen=4)
        self.buf = np.zeros(FFT_SIZE, dtype=np.float32)

    # -- control ----------------------------------------------------------- #
    def set_mode(self, idx: int) -> None:
        self.mode = idx % len(self.MODE_NAMES)
        self.echo.clear()
        self.border_title = f" VISUALIZER · {self.MODE_NAMES[self.mode]} "
        self.border_subtitle = " click or press V to switch "
        self.refresh()

    def on_mount(self) -> None:
        self.set_mode(self.mode)

    def on_click(self, event: events.Click) -> None:
        self.set_mode(self.mode + 1)

    # -- per-frame update -------------------------------------------------- #
    @staticmethod
    def _layout(w: int) -> tuple[int, int, int]:
        gap = 1 if w >= 40 else 0
        bw = 2 if w >= 96 else 1
        n = max(8, min(96, (w + gap) // (bw + gap)))
        return n, bw, gap

    def step(self, snap: dict) -> None:
        self.buf = snap["vis_buf"]
        active = not (snap["paused"] or snap["loading"] or snap["mode"] == "none")
        w = self.size.width
        if w >= 4 and self.mode in (0, 1):
            n, _, _ = self._layout(w)
            if len(self.lv) != n:
                self.lv = np.zeros(n, dtype=np.float32)
                self.pk = np.zeros(n, dtype=np.float32)
            target = compute_bands(self.buf, snap["sr"], self.window, n) if active else np.zeros(n, dtype=np.float32)
            up = target > self.lv
            self.lv = np.where(up, self.lv * 0.25 + target * 0.75, self.lv * 0.72 + target * 0.28).astype(np.float32)
            self.pk = np.maximum(self.pk - 0.025, self.lv)
        self.refresh()

    # -- rendering --------------------------------------------------------- #
    def render(self) -> Text:
        w, h = self.size.width, self.size.height
        if w < 8 or h < 2:
            return Text("")
        if self.mode == 0:
            return self._render_spectrum(w, h)
        if self.mode == 1:
            return self._render_mirror(w, h)
        if self.mode == 2:
            return self._render_wave(w, h)
        return self._render_fill(w, h)

    def _norm(self) -> np.ndarray:
        buf = self.buf
        pk = float(np.max(np.abs(buf))) if len(buf) else 0.0
        self.agc = max(pk, self.agc * 0.985, 0.04)  # auto-gain keeps quiet tracks lively
        return buf / (self.agc * 1.08)

    def _render_spectrum(self, w: int, h: int) -> Text:
        n, bw, gap = self._layout(w)
        if len(self.lv) != n:
            return Text("")
        lv = np.maximum(self.lv, 0.02)
        used = n * bw + (n - 1) * gap
        lpad = (w - used) // 2
        rpad = w - used - lpad
        pr = np.minimum(h - 1, (self.pk * (h - 1)).astype(int))
        peak_on = self.pk > 0.04
        gap_s = " " * gap
        t = Text(no_wrap=True, overflow="crop")
        for r in range(h):
            rfb = h - 1 - r
            idx = np.clip(np.rint((lv * h - rfb) * 8), 0, 8).astype(int).tolist()
            style = PALETTE[int(rfb / max(1, h - 1) * (PALETTE_N - 1))]
            parts: list[str] = []
            peaks: list[int] = []
            pos = lpad
            for i in range(n):
                if idx[i] == 0 and peak_on[i] and pr[i] == rfb:
                    parts.append("▔" * bw)
                    peaks.append(pos)
                else:
                    parts.append(BLOCKS[idx[i]] * bw)
                pos += bw + gap
            base = len(t.plain)
            t.append(" " * lpad + gap_s.join(parts) + " " * rpad, style)
            for p in peaks:
                t.stylize(PEAK_STYLE, base + p, base + p + bw)
            if r < h - 1:
                t.append("\n")
        return t

    def _render_mirror(self, w: int, h: int) -> Text:
        n, bw, gap = self._layout(w)
        if len(self.lv) != n:
            return Text("")
        lv = np.maximum(self.lv, 0.02)
        used = n * bw + (n - 1) * gap
        lpad = (w - used) // 2
        rpad = w - used - lpad
        h2 = h // 2
        gap_s = " " * gap
        reach = lv * h2
        t = Text(no_wrap=True, overflow="crop")
        for r in range(h2 * 2):
            if r < h2:
                dist = (h2 - r - 0.5) / h2
                idx = np.clip(np.rint(np.clip(reach - (h2 - 1 - r), 0, 1) * 8), 0, 8).astype(int).tolist()
                style = PALETTE[int(min(1.0, dist) * (PALETTE_N - 1))]
                line = " " * lpad + gap_s.join(BLOCKS[i] * bw for i in idx) + " " * rpad
                t.append(line, style)
            else:
                r2 = r - h2
                dist = (r2 + 0.5) / h2
                pi = int(min(1.0, dist) * (PALETTE_N - 1))
                idx = np.clip(np.rint(np.clip(reach - r2, 0, 1) * 8), 0, 8).astype(int).tolist()
                t.append(" " * lpad)
                for i, k in enumerate(idx):
                    if k == 0:
                        t.append(" " * bw)
                    elif k == 8:
                        t.append("█" * bw, PALETTE[pi])
                    else:
                        t.append(BLOCKS[8 - k] * bw, REV_PALETTE[pi])
                    if i < n - 1:
                        t.append(gap_s)
                t.append(" " * rpad)
            t.append("\n")
        if h % 2:
            t.append(" " * w)
        else:
            t.right_crop(1)
        return t

    def _render_wave(self, w: int, h: int) -> Text:
        """Braille oscilloscope: triggered, smoothed, with a fading echo trail."""
        px_w, px_h = w * 2, h * 4
        buf = self._norm()
        head = buf[:800]
        zc = np.nonzero((head[:-1] <= 0) & (head[1:] > 0))[0]
        start = int(zc[0]) if len(zc) else 0
        seg = buf[start:start + 1200]
        if len(seg) < 256:
            seg = buf
        seg = np.convolve(seg, np.ones(9) / 9.0, mode="same")
        vals = np.clip(np.interp(np.linspace(0, len(seg) - 1, px_w), np.arange(len(seg)), seg), -1.0, 1.0)
        y = np.rint((1.0 - vals) * 0.5 * (px_h - 1)).astype(int)
        prev = np.concatenate(([y[0]], y[:-1]))
        y0, y1 = np.minimum(prev, y), np.maximum(prev, y)
        masks = braille_masks(y0, y1, h)

        echo_masks = None
        if self.echo and self.echo.maxlen is not None and len(self.echo) == self.echo.maxlen:
            e0, e1 = self.echo[0]
            if e0.shape == y0.shape:
                echo_masks = braille_masks(e0, e1, h)
        if self.echo and self.echo[-1][0].shape != y0.shape:
            self.echo.clear()
        self.echo.append((y0, y1))

        amp = np.abs(vals)
        cell_amp = np.maximum(amp[0::2], amp[1::2])
        pidx = (np.clip(cell_amp, 0, 1) * (PALETTE_N - 1)).astype(int)
        styles = PALETTE + DIM_PALETTE
        t = Text(no_wrap=True, overflow="crop")
        for r in range(h):
            m = masks[r]
            main = m > 0
            if echo_masks is not None:
                e = echo_masks[r]
                ech = (~main) & (e > 0)
                chars = np.where(main, m, np.where(ech, e, 0))
            else:
                ech = np.zeros_like(main)
                chars = m
            sid = np.where(main, pidx, np.where(ech, PALETTE_N + pidx, -1)).tolist()
            append_runs(t, masks_to_str(chars), sid, styles)
            if r < h - 1:
                t.append("\n")
        return t

    def _render_fill(self, w: int, h: int) -> Text:
        """Mirrored filled waveform (amplitude envelope), hot colours at the peaks."""
        px_w, px_h = w * 2, h * 4
        buf = np.abs(self._norm())
        if len(buf) >= px_w:
            k = len(buf) // px_w
            seg = buf[-k * px_w:].reshape(px_w, k).max(axis=1)
        else:
            seg = np.interp(np.linspace(0, len(buf) - 1, px_w), np.arange(len(buf)), buf)
        if len(self.env) != px_w:
            self.env = seg.astype(np.float32)
        self.env = np.where(seg > self.env, self.env * 0.3 + seg * 0.7, self.env * 0.78 + seg * 0.22).astype(np.float32)
        a = np.convolve(self.env, [0.25, 0.5, 0.25], mode="same")
        a = np.convolve(a, [0.25, 0.5, 0.25], mode="same")
        taper = 0.35 + 0.65 * np.sin(np.linspace(0.12, np.pi - 0.12, px_w)) ** 0.6
        a = np.clip(a * taper, 0.0, 1.0)

        half = (px_h - 1) / 2.0
        y0 = np.clip(np.floor(half - a * half).astype(int), 0, px_h - 1)
        y1 = np.clip(np.ceil(half + a * half).astype(int), 0, px_h - 1)
        masks = braille_masks(y0, y1, h)
        cell_amp = np.maximum(a[0::2], a[1::2])
        t = Text(no_wrap=True, overflow="crop")
        for r in range(h):
            dist = abs((r + 0.5) - h / 2.0) / (h / 2.0)
            sid = (np.clip(dist * (0.45 + 0.55 * cell_amp), 0, 1) * (PALETTE_N - 1)).astype(int)
            sid = np.where(masks[r] > 0, sid, -1).tolist()
            append_runs(t, masks_to_str(masks[r]), sid, PALETTE)
            if r < h - 1:
                t.append("\n")
        return t


class LyricsView(Widget, can_focus=True):
    BINDINGS = [
        Binding("up", "scroll(-1)", show=False),
        Binding("down", "scroll(1)", show=False),
        Binding("pageup", "scroll(-8)", show=False),
        Binding("pagedown", "scroll(8)", show=False),
    ]

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self._rowmap: list[int] = []

    def action_scroll(self, delta: int) -> None:
        self.app.lyrics.scroll_by(delta)  # type: ignore[attr-defined]
        self.refresh()

    def on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        event.stop()
        self.action_scroll(-3)

    def on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        event.stop()
        self.action_scroll(3)

    def on_click(self, event: events.Click) -> None:
        """Click a synced line to jump to it."""
        app = self.app  # type: ignore[assignment]
        ly = app.ly
        if ly["mode"] != "synced" or not (0 <= event.y < len(self._rowmap)):
            return
        idx = self._rowmap[event.y]
        if 0 <= idx < len(ly["synced"]):
            app.audio.seek_to(max(0.0, ly["synced"][idx][0] + ly["offset"]))

    def _message(self, w: int, h: int, lines: list[tuple[str, str]]) -> Text:
        t = Text(no_wrap=True, overflow="crop")
        top = max(0, (h - len(lines)) // 2)
        rows = [("", "")] * top + lines
        for i in range(h):
            txt, col = rows[i] if i < len(rows) else ("", "")
            t.append(center_text(txt, w), Style(color=col) if col else None)
            if i < h - 1:
                t.append("\n")
        return t

    def render(self) -> Text:
        app = self.app  # type: ignore[assignment]
        snap, ly = app.snap, app.ly
        w, h = self.size.width, self.size.height
        if w < 8 or h < 2:
            return Text("")
        self._rowmap = [-1] * h
        mode = ly["mode"]

        if mode == "empty" or snap["track"] is None:
            return self._message(w, h, [("Play a track to see its lyrics here.", C_MUTED)])
        if mode == "loading":
            return self._message(
                w, h, [(f"Searching LRCLIB for '{ly['last_query']}' ...", C_CYAN), ("", ""), ("Or load your own .lrc / .txt file with the button above.", C_MUTED)]
            )
        if mode in ("not_found", "not_loaded"):
            msg = ly["error_msg"] or "Lyrics have not been loaded yet."
            return self._message(
                w, h, [(msg, C_AMBER if mode == "not_found" else C_MUTED), ("", ""), ("Use Search or Load file above to try again.", C_SOFT)]
            )

        t = Text(no_wrap=True, overflow="crop")
        if mode == "synced":
            synced = ly["synced"]
            times = [ts for ts, _ in synced]
            cur = snap["pos"] / snap["sr"] if snap["sr"] else 0.0
            active = bisect_right(times, cur - ly["offset"]) - 1
            start = max(active, 0) - h // 2
            for i in range(h):
                idx = start + i
                if 0 <= idx < len(synced):
                    txt = synced[idx][1]
                    self._rowmap[i] = idx
                    d = abs(idx - active)
                    if idx == active:
                        line, style = ("♪ " + txt + " ♪") if txt else "• • •", Style(color=C_ACCENT, bold=True)
                    elif d == 1:
                        line, style = txt, Style(color=C_SOFT)
                    elif d == 2:
                        line, style = txt, Style(color=C_UP)
                    else:
                        line, style = txt, Style(color="#4d5b73")
                    t.append(center_text(line, w), style)
                elif active == -1 and idx == -1:
                    t.append(center_text("• • •  intro  • • •", w), Style(color=C_CYAN))
                else:
                    t.append(" " * w)
                if i < h - 1:
                    t.append("\n")
            return t

        plain = ly["plain"]
        max_scroll = max(0, len(plain) - h)
        scroll = min(ly["scroll"], max_scroll)
        if scroll != ly["scroll"]:
            with app.lyrics.lock:
                app.lyrics.scroll = scroll
        for i in range(h):
            idx = scroll + i
            t.append(center_text(plain[idx], w) if idx < len(plain) else " " * w, Style(color=C_SOFT))
            if i < h - 1:
                t.append("\n")
        return t


# --------------------------------------------------------------------------- #
# Modal screens
# --------------------------------------------------------------------------- #
class PromptModal(ModalScreen[Optional[str]]):
    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, title: str, value: str = "", placeholder: str = "") -> None:
        super().__init__()
        self._title, self._value, self._ph = title, value, placeholder

    def compose(self) -> ComposeResult:
        with Vertical(id="prompt-box"):
            yield Label(self._title, id="prompt-title")
            yield Input(value=self._value, placeholder=self._ph, id="prompt-input")
            with Horizontal(classes="modal-actions"):
                yield Button("OK", variant="success", id="ok", compact=True)
                yield Button("Cancel", id="cancel", compact=True)

    def on_mount(self) -> None:
        self.query_one(Input).focus()

    @on(Input.Submitted)
    def _submitted(self, event: Input.Submitted) -> None:
        self.dismiss(event.value.strip() or None)

    @on(Button.Pressed, "#ok")
    def _ok(self) -> None:
        self.dismiss(self.query_one(Input).value.strip() or None)

    @on(Button.Pressed, "#cancel")
    def _cancel_btn(self) -> None:
        self.dismiss(None)

    def action_cancel(self) -> None:
        self.dismiss(None)


class ChoiceModal(ModalScreen[str]):
    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, message: str, choices: list[tuple[str, str, str]]) -> None:
        super().__init__()
        self._message, self._choices = message, choices

    def compose(self) -> ComposeResult:
        with Vertical(id="choice-box"):
            yield Label(self._message, id="choice-msg")
            with Horizontal(classes="modal-actions"):
                for i, (label, _value, variant) in enumerate(self._choices):
                    yield Button(label, variant=variant, id=f"c{i}", compact=True)  # type: ignore[arg-type]

    @on(Button.Pressed)
    def _pressed(self, event: Button.Pressed) -> None:
        idx = int((event.button.id or "c0")[1:])
        self.dismiss(self._choices[idx][1])

    def action_cancel(self) -> None:
        self.dismiss("cancel")


class PickPlaylistModal(ModalScreen[Optional[int]]):
    """Returns a playlist index, -1 for 'new playlist', or None."""

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, playlists: list[dict], title: str, current: int) -> None:
        super().__init__()
        self._pls, self._title, self._current = playlists, title, current

    def compose(self) -> ComposeResult:
        with Vertical(id="pick-box"):
            yield Label(f"Add to playlist:\n{fit_text(self._title, 54)}", id="pick-title")
            yield OptionList(id="pick-list")

    def on_mount(self) -> None:
        ol = self.query_one(OptionList)
        for i, pl in enumerate(self._pls):
            ol.add_option(Option(f"{pl['name']}  ({len(pl['tracks'])})", id=str(i)))
        ol.add_option(Option("+ New playlist...", id="new"))
        ol.highlighted = min(self._current, len(self._pls) - 1) if self._pls else 0
        ol.focus()

    @on(OptionList.OptionSelected)
    def _selected(self, event: OptionList.OptionSelected) -> None:
        self.dismiss(-1 if event.option.id == "new" else int(event.option.id or 0))

    def action_cancel(self) -> None:
        self.dismiss(None)


class AudioTree(DirectoryTree):
    def filter_paths(self, paths):  # type: ignore[override]
        return [p for p in paths if not p.name.startswith(".") and (p.is_dir() or p.suffix.lower() in LOCAL_EXT)]


class FileBrowser(ModalScreen[list]):
    """Pick audio files / folders from local storage. Returns the list of added paths."""

    BINDINGS = [Binding("escape", "done", "Done")]

    def __init__(self, start: Path) -> None:
        super().__init__()
        self._start = start
        self._sel: Path | None = None
        self.added: list[Path] = []

    def compose(self) -> ComposeResult:
        with Vertical(id="fb"):
            yield Label("Add local music", id="fb-title")
            yield Input(value=str(self._start), placeholder="Type a path and press Enter to jump there", id="fb-path", compact=True)
            with Horizontal(id="fb-quick"):
                yield Chip("Home", "fb_goto('home')", id="q-home")
                yield Chip("Music", "fb_goto('music')", id="q-music")
                yield Chip("Downloads", "fb_goto('downloads')", id="q-dl")
            yield AudioTree(self._start, id="fb-tree")
            yield Static("Select a file or folder  ·  Enter / double-click a file adds it", id="fb-sel")
            with Horizontal(classes="modal-actions"):
                yield Checkbox("Include subfolders", id="fb-rec", compact=True)
                yield Button("Add selected", variant="success", id="fb-add", compact=True)
                yield Button("Done", id="fb-done", compact=True)

    def on_mount(self) -> None:
        self.query_one(AudioTree).focus()

    def _goto(self, p: Path) -> None:
        if p.is_dir():
            tree = self.query_one(AudioTree)
            tree.path = p
            self.query_one("#fb-path", Input).value = str(p)
            tree.focus()
        else:
            self.query_one("#fb-sel", Static).update(f"Not a folder: {p}")

    def go_quick(self, name: str) -> None:
        home = Path.home()
        target = {"home": home, "music": home / "Music", "downloads": home / "Downloads"}[name]
        self._goto(target if target.is_dir() else home)

    @on(Input.Submitted, "#fb-path")
    def _jump(self, event: Input.Submitted) -> None:
        self._goto(Path(event.value.strip().strip('"').strip("'")).expanduser())

    @on(DirectoryTree.NodeHighlighted)
    def _highlight(self, event: DirectoryTree.NodeHighlighted) -> None:
        data = event.node.data
        path = getattr(data, "path", None)
        if path is not None:
            self._sel = Path(path)
            self.query_one("#fb-sel", Static).update(fit_text(f"Selected: {path}", 100))

    def _add(self, p: Path) -> None:
        recursive = self.query_one("#fb-rec", Checkbox).value
        files = [f for f in scan_audio(p, recursive) if f not in self.added]
        if not files:
            self.query_one("#fb-sel", Static).update("No new audio files there.")
            return
        self.added.extend(files)
        self.query_one("#fb-sel", Static).update(f"✓ Added {len(files)} file(s)  ·  {len(self.added)} queued in total")

    @on(DirectoryTree.FileSelected)
    def _file_selected(self, event: DirectoryTree.FileSelected) -> None:
        self._add(Path(event.path))

    @on(Button.Pressed, "#fb-add")
    def _add_btn(self) -> None:
        if self._sel is not None:
            self._add(self._sel)

    @on(Button.Pressed, "#fb-done")
    def _done_btn(self) -> None:
        self.dismiss(self.added)

    def action_done(self) -> None:
        self.dismiss(self.added)


# --------------------------------------------------------------------------- #
# The app
# --------------------------------------------------------------------------- #
class TermifyApp(App):
    TITLE = "Termify"
    ENABLE_COMMAND_PALETTE = False

    CSS = f"""
    Screen {{ background: {BG}; color: {C_TEXT}; }}

    #topbar {{ height: 1; background: {PANEL}; }}
    #brand {{ width: auto; padding: 0 1; color: {BG}; background: {C_ACCENT}; text-style: bold; }}
    #status {{ width: 1fr; height: 1; content-align: right middle; padding: 0 1; }}

    #main {{ height: 1fr; padding: 1 1 0 1; }}
    #sidebar {{ width: 30; margin-right: 1; }}
    #content {{ width: 1fr; }}

    #playlists {{ height: 1fr; background: {PANEL}; border: round {LINE}; border-title-color: {C_ACCENT}; border-title-style: bold; padding: 0; }}
    #playlists:focus {{ border: round {C_ACCENT}; }}
    OptionList {{ background: {PANEL}; }}
    OptionList > .option-list--option-highlighted {{ background: #1d2a40; color: #ffffff; text-style: bold; }}
    OptionList:focus > .option-list--option-highlighted {{ background: #1c3a2b; color: #ffffff; text-style: bold; }}
    #pl-actions {{ height: 1; margin-top: 1; }}
    #libinfo {{ height: 4; margin-top: 1; padding: 0 1; color: {C_MUTED}; }}

    #nowplaying {{ height: 4; background: {PANEL}; border: round {LINE}; border-title-color: {C_CYAN}; padding: 0 1; }}
    #viz {{ height: 30%; min-height: 8; max-height: 16; background: {BG}; border: round {LINE};
            border-title-color: {C_CYAN}; border-title-style: bold; border-subtitle-color: {C_MUTED}; }}
    #viz:hover {{ border: round {C_CYAN}; }}
    #tabs {{ height: 1fr; }}
    Tabs {{ background: {BG}; }}
    Tab {{ color: {C_MUTED}; }}
    Tab.-active {{ color: {C_ACCENT}; text-style: bold; }}
    Underline > .underline--bar {{ color: {C_ACCENT}; background: #1b2638; }}
    TabPane {{ padding: 1 0 0 0; }}
    .toolbar {{ height: 1; margin-bottom: 1; }}
    #yt-input {{ margin-bottom: 1; background: {PANEL}; border: round {LINE}; }}
    #yt-input:focus {{ border: round {C_ACCENT}; }}
    #yt-status {{ height: 1; color: {C_MUTED}; padding: 0 1; }}

    DataTable {{ height: 1fr; background: {PANEL}; border: round {LINE}; }}
    DataTable:focus {{ border: round {C_ACCENT}; }}
    DataTable > .datatable--header {{ background: #131c2e; color: {C_MUTED}; text-style: bold; }}
    DataTable > .datatable--cursor {{ background: #18233a; color: #ffffff; text-style: bold; }}
    DataTable:focus > .datatable--cursor {{ background: #1c3a2b; color: #ffffff; text-style: bold; }}
    DataTable > .datatable--hover {{ background: #141e31; }}
    #tracks-empty {{ height: 1fr; content-align: center middle; color: {C_MUTED}; background: {PANEL}; border: round {LINE}; }}
    #lyrics {{ height: 1fr; background: {PANEL}; border: round {LINE}; }}
    #lyrics:focus {{ border: round {C_ACCENT}; }}

    #dock {{ height: 4; background: {PANEL}; border-top: solid {LINE}; padding: 0 2; }}
    #transport {{ height: 1; margin-top: 1; }}
    #spacer {{ width: 1fr; }}
    #seek {{ height: 1; width: 1fr; }}
    #volume {{ width: {9 + VolumeBar.BAR_W + 5}; height: 1; }}

    Chip {{ width: auto; height: 1; padding: 0 1; margin-right: 1; background: #1a2436; color: {C_TEXT}; }}
    Chip:hover {{ background: #2a3a58; color: #ffffff; }}
    Chip.primary {{ background: {C_ACCENT}; color: {BG}; text-style: bold; }}
    Chip.primary:hover {{ background: #4ee384; }}
    Chip.on {{ background: {C_ACCENT}; color: {BG}; text-style: bold; }}
    Chip.danger:hover {{ background: {C_RED}; color: {BG}; }}

    Footer {{ background: {PANEL}; }}

    ModalScreen {{ align: center middle; background: #000000 60%; }}
    #prompt-box, #choice-box, #pick-box {{ width: 62; height: auto; max-height: 80%; background: {PANEL};
        border: round {C_ACCENT}; padding: 1 2; }}
    #prompt-title, #choice-msg, #pick-title {{ margin-bottom: 1; text-style: bold; }}
    #pick-list {{ height: auto; max-height: 14; background: {BG}; border: round {LINE}; }}
    .modal-actions {{ height: auto; margin-top: 1; align-horizontal: right; }}
    .modal-actions Button {{ margin-left: 1; min-width: 10; }}
    #fb {{ width: 92%; max-width: 120; height: 92%; background: {PANEL}; border: round {C_ACCENT}; padding: 0 2; }}
    #fb-title {{ text-style: bold; color: {C_ACCENT}; }}
    #fb-quick {{ height: 1; margin: 0; }}
    #fb-tree {{ height: 1fr; min-height: 3; background: {BG}; border: round {LINE}; margin: 0; }}
    #fb-tree:focus {{ border: round {C_ACCENT}; }}
    #fb-path {{ margin-top: 1; }}
    #fb-sel {{ height: 1; color: {C_SOFT}; }}
    #fb .modal-actions {{ align-horizontal: left; margin-top: 0; height: 1; }}
    #fb Checkbox {{ width: 1fr; background: transparent; border: none; }}
    """

    BINDINGS = [
        Binding("space", "play_pause", "Play/Pause"),
        Binding("n", "next", "Next"),
        Binding("p", "prev", "Prev"),
        Binding("left", "seek(-5)", "-5s", show=False),
        Binding("right", "seek(5)", "+5s", show=False),
        Binding("plus,equals_sign", "volume_up", "Vol +"),
        Binding("minus", "volume_down", "Vol -"),
        Binding("m", "toggle_mute", "Mute", show=False),
        Binding("v", "cycle_visual", "Visual"),
        Binding("f", "toggle_shuffle", "Shuffle", show=False),
        Binding("r", "cycle_repeat", "Repeat", show=False),
        Binding("u", "toggle_mix", "Mix", show=False),
        Binding("o", "browse_files", "Add files"),
        Binding("c", "new_playlist", "New list", show=False),
        Binding("e", "rename_playlist", "Rename", show=False),
        Binding("x,delete", "delete_context", "Remove", show=False),
        Binding("l", "show_tab('lyrics')", "Lyrics"),
        Binding("y,slash", "focus_search", "YouTube"),
        Binding("a", "add_yt", "Add", show=False),
        Binding("1", "show_tab('tracks')", "Tracks", show=False),
        Binding("2", "show_tab('lyrics')", "Lyrics", show=False),
        Binding("3", "show_tab('yt')", "YouTube", show=False),
        Binding("left_square_bracket", "lyrics_offset(-0.5)", "Lyric -0.5s", show=False),
        Binding("right_square_bracket", "lyrics_offset(0.5)", "Lyric +0.5s", show=False),
        Binding("i", "lyrics_import", "Load lyrics file", show=False),
        Binding("d", "lyrics_search", "Search lyrics", show=False),
        Binding("w", "lyrics_save", "Save lyrics", show=False),
        Binding("0", "lyrics_offset(0)", "Reset offset", show=False),
        Binding("g", "recheck", "Recheck", show=False),
        Binding("s", "save", "Save"),
        Binding("escape", "back", "Back", show=False),
        Binding("q", "quit", "Quit"),
    ]

    def __init__(self, lib_path: Path, import_target: str | None = None) -> None:
        super().__init__()
        self.lib_path = lib_path
        self.playlists = load_library(lib_path)
        self.dirty = False

        self.view_pl_idx = 0
        self.track_sel = 0
        self.play_pl_idx: int | None = None
        self.play_track_idx: int | None = None
        self.shuffle = False
        self.loop_idx = 0
        self.last_browse_dir = Path.home() / "Music" if (Path.home() / "Music").is_dir() else Path.home()

        self.yt_results: list[dict] = []
        self.yt_gen = 0

        self.audio = AudioEngine()
        self.lyrics = LyricsManager(lib_path.parent / "lyrics")
        self.sys_status = SystemStatus()
        self.snap: dict = self.audio.snapshot()
        self.ly: dict = self.lyrics.snapshot()
        self._frame = 0
        self._last_error = ""
        self._tracks_w = 0
        self._yt_w = 0
        self._main_thread = threading.get_ident()

        self.autoplay_mix = True
        self.mix_lock = threading.Lock()
        self.mix_queue: list[dict] = []
        self.mix_history: list[dict] = []
        self.mix_seen_ids: set[str] = set()
        self.mix_loading = False
        self.mix_gen = 0
        self.mix_pending_play = False

        if import_target:
            self._import_from_cli(import_target)

    # ----------------------------------------------------------------- UI --- #
    def compose(self) -> ComposeResult:
        with Horizontal(id="topbar"):
            yield Static("♫ TERMIFY", id="brand")
            yield StatusBar(id="status")
        with Horizontal(id="main"):
            with Vertical(id="sidebar"):
                yield OptionList(id="playlists")
                with Horizontal(id="pl-actions"):
                    yield Chip("+ New", "new_playlist", "Create a playlist (C)")
                    yield Chip("Rename", "rename_playlist", "Rename the selected playlist (E)")
                    yield Chip("Delete", "delete_playlist", "Delete the selected playlist", classes="danger")
                yield Static(id="libinfo")
            with Vertical(id="content"):
                yield NowPlaying(id="nowplaying")
                yield Visualizer(id="viz")
                with TabbedContent(initial="tab-tracks", id="tabs"):
                    with TabPane("♪ Tracks", id="tab-tracks"):
                        with Horizontal(classes="toolbar"):
                            yield Chip("+ Add local files", "browse_files", "Browse your storage (O)", classes="primary")
                            yield Chip("+ Path...", "add_path", "Type or paste a file/folder path")
                            yield Chip("▶ Play", "play_selected", "Play the selected track")
                            yield Chip("Remove", "delete_track", "Remove the selected track (X)", classes="danger")
                        yield Static("This playlist is empty.\nPress O to add local files or Y to search YouTube.", id="tracks-empty")
                        yield ListTable(id="tracks", cursor_type="row", zebra_stripes=False)
                    with TabPane("☰ Lyrics", id="tab-lyrics"):
                        with Horizontal(classes="toolbar"):
                            yield Chip("Search", "lyrics_search", "Search LRCLIB")
                            yield Chip("Load file", "lyrics_import", "Load a .lrc / .txt file")
                            yield Chip("Save", "lyrics_save", "Save the lyrics next to Termify")
                            yield Chip("−0.5s", "lyrics_offset(-0.5)", "Lyrics earlier  ( [ )")
                            yield Chip("+0.5s", "lyrics_offset(0.5)", "Lyrics later  ( ] )")
                            yield Chip("Reset", "lyrics_offset(0)", "Reset the offset")
                        yield LyricsView(id="lyrics")
                    with TabPane("▶ YouTube", id="tab-yt"):
                        yield Input(placeholder="Search YouTube and press Enter  ·  Esc to go back to the list", id="yt-input")
                        with Horizontal(classes="toolbar"):
                            yield Chip("▶ Play", "play_yt", "Play the selected result", classes="primary")
                            yield Chip("+ Add to playlist", "add_yt", "Add the selected result (A)")
                            yield Static("", id="yt-status")
                        yield ListTable(id="yt-results", cursor_type="row")
        with Vertical(id="dock"):
            with Horizontal(id="transport"):
                yield Chip("◀◀", "prev", "Previous (P)", id="c-prev")
                yield Chip(" ▶ ", "play_pause", "Play / pause (Space)", id="c-play", classes="primary")
                yield Chip("▶▶", "next", "Next (N)", id="c-next")
                yield Chip("⇄ Shuffle", "toggle_shuffle", "Shuffle (F)", id="c-shuf")
                yield Chip("↻ Repeat", "cycle_repeat", "Repeat mode (R)", id="c-rep")
                yield Chip("∞ Mix", "toggle_mix", "YouTube Mix autoplay (U)", id="c-mix")
                yield Chip("◧ Visual", "cycle_visual", "Change visualizer (V)", id="c-vis")
                yield Static(id="spacer")
                yield VolumeBar(id="volume")
            yield SeekBar(id="seek")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#playlists", OptionList).border_title = " PLAYLISTS "
        self.query_one("#nowplaying").border_title = " NOW PLAYING "
        self.query_one("#tracks", ListTable).border_title = " TRACKS "
        self.query_one("#yt-results", ListTable).border_title = " RESULTS "
        self.query_one("#lyrics").border_title = " LYRICS "
        self.sys_status.start()
        self.refresh_playlists()
        self.refresh_tracks()
        self.set_interval(1 / TARGET_FPS, self._tick)
        self.query_one("#tracks").focus()

    def toast(self, msg: str, severity: str = "information", timeout: float = 3.0) -> None:
        if threading.get_ident() == self._main_thread:
            self.notify(msg, severity=severity, timeout=timeout)  # type: ignore[arg-type]
        else:
            self.call_from_thread(self.notify, msg, severity=severity, timeout=timeout)

    def check_action(self, action: str, parameters: tuple) -> bool | None:
        if isinstance(self.screen, ModalScreen) and action not in ("quit", "volume_up", "volume_down", "fb_goto"):
            return False
        if action in ("lyrics_import", "lyrics_search", "lyrics_save") or (action == "lyrics_offset" and parameters == (0,)):
            # these single-letter shortcuts only apply on the Lyrics tab
            try:
                return self.query_one("#tabs", TabbedContent).active == "tab-lyrics"
            except Exception:
                return False
        return True

    # ------------------------------------------------------------- helpers --- #
    def active_playlist(self) -> dict | None:
        return self.playlists[self.view_pl_idx] if 0 <= self.view_pl_idx < len(self.playlists) else None

    def _clamp_selections(self) -> None:
        if not self.playlists:
            self.view_pl_idx = self.track_sel = 0
            return
        self.view_pl_idx = max(0, min(len(self.playlists) - 1, self.view_pl_idx))
        tracks = self.playlists[self.view_pl_idx]["tracks"]
        self.track_sel = max(0, min(len(tracks) - 1, self.track_sel)) if tracks else 0

    def _update_playing_track_meta(self, field: str, value: Any) -> None:
        self.audio.update_track_meta(field, value)
        if self.play_pl_idx is not None and self.play_track_idx is not None:
            if 0 <= self.play_pl_idx < len(self.playlists):
                tracks = self.playlists[self.play_pl_idx]["tracks"]
                if 0 <= self.play_track_idx < len(tracks):
                    tracks[self.play_track_idx][field] = value
                    self.dirty = True

    def _import_from_cli(self, target: str) -> None:
        p = Path(target).expanduser()
        found = scan_audio(p)
        if found:
            name = p.stem if p.is_file() else (p.name or "Local")
            self.playlists.append(
                {"id": uuid.uuid4().hex[:8], "name": f"Import: {name}", "tracks": [build_local_track(f) for f in found]}
            )
            self.view_pl_idx = len(self.playlists) - 1
            self.dirty = True

    def _save_now(self) -> None:
        try:
            save_library(self.lib_path, self.playlists)
            self.dirty = False
            self.toast(f"Saved to {self.lib_path.name}", timeout=2.0)
        except Exception as exc:
            self.toast(f"Could not save: {exc}", "error", 4.5)

    # -------------------------------------------------------- list refresh --- #
    def refresh_playlists(self) -> None:
        ol = self.query_one("#playlists", OptionList)
        inner = max(12, ol.size.width - 5)
        ol.clear_options()
        opts = []
        for i, pl in enumerate(self.playlists):
            playing = i == self.play_pl_idx
            cnt = str(len(pl["tracks"]))
            t = Text(no_wrap=True, overflow="ellipsis")
            t.append("▶ " if playing else "  ", Style(color=C_ACCENT))
            t.append(pad_text(pl["name"], inner - 2 - cell_len(cnt) - 1), Style(color=C_ACCENT if playing else C_TEXT))
            t.append(f" {cnt}", Style(color=C_MUTED))
            opts.append(Option(t, id=str(i)))
        ol.add_options(opts)
        if self.playlists:
            ol.highlighted = self.view_pl_idx

    def table_resized(self, table: ListTable) -> None:
        w = table.size.width
        if w < 30:
            return
        if table.id == "tracks" and w != self._tracks_w:
            self.refresh_tracks()
        elif table.id == "yt-results" and w != self._yt_w:
            self._render_yt_results()

    @staticmethod
    def _widths(total: int, fixed: list[int]) -> tuple[int, int]:
        """Title and artist widths for a table `total` cells wide with extra fixed columns."""
        pad = 2 * (len(fixed) + 2)
        free = max(20, total - sum(fixed) - pad - 2)
        artist = max(10, min(24, free // 3))
        return max(10, free - artist), artist

    def refresh_tracks(self) -> None:
        tbl = self.query_one("#tracks", ListTable)
        pl = self.active_playlist()
        tracks = pl["tracks"] if pl else []
        empty = self.query_one("#tracks-empty")
        empty.display = not tracks
        tbl.display = bool(tracks)
        total = tbl.size.width or 90
        self._tracks_w = tbl.size.width
        title_w, artist_w = self._widths(total, [4, 4, 7])
        tbl.clear(columns=True)
        tbl.add_column("#", width=4)
        tbl.add_column("Title", width=title_w)
        tbl.add_column("Artist", width=artist_w)
        tbl.add_column("Src", width=4)
        tbl.add_column("Time", width=7)
        for i, tr in enumerate(tracks):
            playing = self.view_pl_idx == self.play_pl_idx and i == self.play_track_idx
            col = C_ACCENT if playing else C_TEXT
            src = "YT" if tr.get("source") == "youtube" else "LOC"
            tbl.add_row(
                Text("▶" if playing else f"{i + 1:02d}", style=C_ACCENT if playing else C_MUTED),
                Text(fit_text(str(tr.get("title", "Untitled")), title_w), style=Style(color=col, bold=playing)),
                Text(fit_text(str(tr.get("artist", "")), artist_w), style=C_SOFT if not playing else C_ACCENT),
                Text(src, style=C_CYAN if src == "YT" else C_AMBER),
                Text(format_time(tr.get("duration") or None), style=C_MUTED, justify="right"),
                key=str(i),
            )
        if tracks:
            self.track_sel = max(0, min(len(tracks) - 1, self.track_sel))
            tbl.move_cursor(row=self.track_sel, animate=False)
        pl_name = pl["name"] if pl else "-"
        tbl.border_title = f" {pl_name} · {len(tracks)} tracks · double-click to play "

    def _render_yt_results(self) -> None:
        tbl = self.query_one("#yt-results", ListTable)
        self._yt_w = tbl.size.width
        total = tbl.size.width or 90
        title_w, artist_w = self._widths(total, [4, 7])
        tbl.clear(columns=True)
        tbl.add_column("#", width=4)
        tbl.add_column("Title", width=title_w)
        tbl.add_column("Channel", width=artist_w)
        tbl.add_column("Time", width=7)
        for i, it in enumerate(self.yt_results):
            tbl.add_row(
                Text(f"{i + 1:02d}", style=C_MUTED),
                Text(fit_text(it["title"], title_w), style=C_TEXT),
                Text(fit_text(it["artist"], artist_w), style=C_SOFT),
                Text(format_time(it.get("duration") or None), style=C_MUTED, justify="right"),
                key=str(i),
            )
        if self.yt_results:
            tbl.move_cursor(row=0, animate=False)

    # ------------------------------------------------------------ UI events --- #
    @on(OptionList.OptionHighlighted, "#playlists")
    def _pl_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        idx = event.option_index
        if idx != self.view_pl_idx and 0 <= idx < len(self.playlists):
            self.view_pl_idx = idx
            self.track_sel = 0
            self.refresh_tracks()

    @on(OptionList.OptionSelected, "#playlists")
    def _pl_selected(self, event: OptionList.OptionSelected) -> None:
        self.view_pl_idx = event.option_index
        self.refresh_tracks()
        self.query_one("#tracks").focus()

    @on(DataTable.RowHighlighted, "#tracks")
    def _track_highlighted(self, event: DataTable.RowHighlighted) -> None:
        self.track_sel = max(0, event.cursor_row)

    @on(DataTable.RowSelected, "#tracks")
    def _track_selected(self, event: DataTable.RowSelected) -> None:
        self.track_sel = event.cursor_row
        self._play_from_playlist(self.view_pl_idx, event.cursor_row)

    @on(DataTable.RowSelected, "#yt-results")
    def _yt_selected(self, event: DataTable.RowSelected) -> None:
        self._play_yt(event.cursor_row)

    @on(Input.Submitted, "#yt-input")
    def _yt_submit(self, event: Input.Submitted) -> None:
        query = event.value.strip()
        if not query:
            return
        self.yt_gen += 1
        gen = self.yt_gen
        self.query_one("#yt-status", Static).update(f"Searching YouTube for '{query}' ...")

        def worker() -> None:
            results, err = search_youtube(query, limit=12)
            if gen == self.yt_gen:
                self.call_from_thread(self._yt_done, results, err, query)

        threading.Thread(target=worker, daemon=True).start()

    def _yt_done(self, results: list[dict], err: str, query: str) -> None:
        self.yt_results = results
        self._render_yt_results()
        status = self.query_one("#yt-status", Static)
        if err:
            status.update(Text(err, style=C_RED))
        else:
            status.update(f"{len(results)} results for '{query}'  ·  Enter or double-click to play")
            self.query_one("#yt-results").focus()

    @on(TabbedContent.TabActivated)
    def _tab_changed(self, event: TabbedContent.TabActivated) -> None:
        pane = event.pane.id or ""
        self.call_after_refresh(self._focus_for_tab, pane)

    def _focus_for_tab(self, pane: str) -> None:
        target = {"tab-tracks": "#tracks", "tab-lyrics": "#lyrics", "tab-yt": "#yt-input"}.get(pane)
        if target and not isinstance(self.focused, Input):
            self.query_one(target).focus()
        elif target == "#yt-input":
            self.query_one(target).focus()
        if pane == "tab-tracks":
            self.refresh_tracks()
        elif pane == "tab-yt" and self.yt_results:
            self._render_yt_results()

    def on_paste(self, event: events.Paste) -> None:
        """Drag a file or folder onto the terminal to add it."""
        text = event.text.strip().strip('"').strip("'")
        if text.startswith("file://"):
            text = urllib.parse.unquote(urllib.parse.urlparse(text).path)
        if not text or "\n" in text:
            return
        p = Path(text).expanduser()
        if p.exists() and scan_audio(p):
            event.stop()
            self._add_local_paths(scan_audio(p))

    # ------------------------------------------------------------- playback --- #
    def _reset_mix_state(self, seed_track: dict | None = None) -> None:
        with self.mix_lock:
            self.mix_gen += 1
            self.mix_queue.clear()
            self.mix_history.clear()
            self.mix_seen_ids.clear()
            self.mix_loading = False
            self.mix_pending_play = False
            if seed_track:
                vid = str(seed_track.get("video_id") or "").strip()
                if vid:
                    self.mix_seen_ids.add(vid)

    def _fetch_mix_async(self, seed_track: dict) -> None:
        if not self.autoplay_mix or seed_track.get("source") != "youtube":
            return
        with self.mix_lock:
            self.mix_gen += 1
            gen = self.mix_gen
            self.mix_loading = True
            seen_copy = set(self.mix_seen_ids)
        seed_copy = dict(seed_track)

        def worker() -> None:
            items, err = fetch_youtube_mix(seed_copy, seen_copy, limit=15)
            toast_err = ""
            with self.mix_lock:
                if gen != self.mix_gen:
                    return
                existing = {t.get("video_id") for t in self.mix_queue if t.get("video_id")}
                for item in items:
                    vid = item.get("video_id")
                    if vid and vid not in self.mix_seen_ids and vid not in existing:
                        self.mix_queue.append(item)
                        existing.add(vid)
                self.mix_loading = False
                if self.mix_pending_play and not self.mix_queue:
                    self.mix_pending_play = False
                    toast_err = err or "No new recommendations found."
            if toast_err:
                self.toast(toast_err, "warning", 3.5)

        threading.Thread(target=worker, daemon=True).start()

    def _play_next_mix(self) -> None:
        cur_track = self.snap["track"]
        nxt: dict | None = None
        need_refill = need_start_fetch = is_waiting = False
        with self.mix_lock:
            if self.mix_queue:
                nxt = self.mix_queue.pop(0)
                vid = nxt.get("video_id")
                if vid:
                    self.mix_seen_ids.add(vid)
                if cur_track:
                    self.mix_history.append(cur_track)
                    if len(self.mix_history) > 30:
                        self.mix_history.pop(0)
                self.mix_pending_play = False
                if len(self.mix_queue) <= 2 and not self.mix_loading:
                    need_refill = True
            elif self.mix_loading:
                self.mix_pending_play = True
                is_waiting = True
            elif cur_track and cur_track.get("source") == "youtube" and self.autoplay_mix:
                self.mix_pending_play = True
                need_start_fetch = True
                is_waiting = True

        if nxt is not None:
            self.audio.play_track(nxt)
            self.toast(f"Mix next: {fit_text(nxt['title'], 44)}", timeout=2.5)
            if need_refill:
                self._fetch_mix_async(nxt)
        elif need_start_fetch and cur_track is not None:
            self.toast("Looking for YouTube Mix recommendations...", timeout=2.0)
            self._fetch_mix_async(cur_track)
        elif is_waiting:
            self.toast("Waiting for the YouTube Mix queue...", timeout=2.0)
        else:
            self.toast("The Mix queue is empty.", "warning", 2.5)

    def _play_prev_mix(self) -> None:
        cur_track = self.snap["track"]
        with self.mix_lock:
            if not self.mix_history:
                prev_tr = None
            else:
                prev_tr = self.mix_history.pop()
                if cur_track:
                    self.mix_queue.insert(0, cur_track)
                self.mix_pending_play = False
        if prev_tr is None:
            self.toast("No earlier Mix track.", timeout=2.0)
            return
        self.audio.play_track(prev_tr)
        self.toast(f"Mix previous: {fit_text(prev_tr['title'], 44)}", timeout=2.0)

    def _play_from_playlist(self, pl_idx: int, tr_idx: int) -> None:
        if not (0 <= pl_idx < len(self.playlists)):
            return
        tracks = self.playlists[pl_idx]["tracks"]
        if not (0 <= tr_idx < len(tracks)):
            return
        self.play_pl_idx = pl_idx
        self.play_track_idx = tr_idx
        self._reset_mix_state()
        self.audio.play_track(tracks[tr_idx])
        self.refresh_playlists()
        self.refresh_tracks()

    def _play_yt(self, idx: int) -> None:
        if not (0 <= idx < len(self.yt_results)):
            return
        chosen = self.yt_results[idx]
        self.play_pl_idx = None
        self.play_track_idx = None
        self._reset_mix_state(chosen)
        self.audio.play_track(chosen)
        if self.autoplay_mix:
            self._fetch_mix_async(chosen)
        self.refresh_playlists()
        self.refresh_tracks()

    def _advance_track(self, step: int, auto: bool = False) -> None:
        loop_mode = LOOP_MODES[self.loop_idx]
        if self.play_pl_idx is None or not (0 <= self.play_pl_idx < len(self.playlists)):
            if auto and loop_mode == "ONE":
                if self.snap["track"]:
                    self.audio.play_track(self.snap["track"])
                return
            if step < 0:
                elapsed = self.snap["pos"] / self.snap["sr"] if self.snap["sr"] else 0.0
                if elapsed > 3.0:
                    self.audio.seek_to(0.0)
                else:
                    self._play_prev_mix()
                return
            if auto and not self.autoplay_mix:
                return
            self._play_next_mix()
            return

        tracks = self.playlists[self.play_pl_idx]["tracks"]
        if not tracks:
            return
        cur = self.play_track_idx if self.play_track_idx is not None else 0

        if auto and loop_mode == "ONE":
            self._play_from_playlist(self.play_pl_idx, cur)
            return
        if step < 0:
            elapsed = self.snap["pos"] / self.snap["sr"] if self.snap["sr"] else 0.0
            if elapsed > 3.0:
                self.audio.seek_to(0.0)
                return

        if self.shuffle and len(tracks) > 1:
            nxt = random.choice([i for i in range(len(tracks)) if i != cur])
        else:
            nxt = cur + step
            if nxt >= len(tracks):
                if auto and loop_mode == "OFF":
                    return
                nxt = 0
            elif nxt < 0:
                nxt = len(tracks) - 1
        self._play_from_playlist(self.play_pl_idx, nxt)

    # ----------------------------------------------------------- frame tick --- #
    def _tick(self) -> None:
        self._frame += 1
        snap = self.audio.snapshot()
        if snap["ended"]:
            with self.audio.lock:
                self.audio.track_ended = False
            self.snap = snap
            self._advance_track(1, auto=True)
            snap = self.audio.snapshot()
        self.snap = snap

        with self.mix_lock:
            start_mix = self.mix_pending_play and not self.mix_loading and len(self.mix_queue) > 0
        if start_mix:
            self._play_next_mix()
            self.snap = snap = self.audio.snapshot()

        tabs = self.query_one("#tabs", TabbedContent)
        if tabs.active == "tab-lyrics":
            self.lyrics.ensure_loaded(snap["track"], allow_online=True)

        self.query_one("#viz", Visualizer).step(snap)

        if self._frame % 4 == 0:
            self.ly = self.lyrics.snapshot()
            for sel in ("#nowplaying", "#seek", "#volume", "#lyrics"):
                self.query_one(sel).refresh()
            self._update_status_bar()
            self._update_libinfo()
            self._update_chips(snap)
            err = snap["error"]
            if err and err != self._last_error:
                self.toast(err, "error", 5.0)
            self._last_error = err

    def _update_status_bar(self) -> None:
        st = self.sys_status.snapshot()
        t = Text(no_wrap=True, overflow="ellipsis", justify="right")
        last = st["last"]
        if st["checking"] and not st["history"]:
            dot, col = "●", C_CYAN
            body = f"PING {st['host']}  ..."
        elif last is None:
            dot, col = "●", C_RED
            body = f"PING {st['host']}  timeout"
        else:
            col = C_ACCENT if last < 80 else (C_AMBER if last < 200 else C_RED)
            dot = "●"
            body = f"PING {st['host']}  {last:>5.1f} ms" if last < 10 else f"PING {st['host']}  {last:>5.0f} ms"
        t.append(dot + " ", Style(color=col))
        t.append(body, Style(color=C_TEXT))
        if st["history"]:
            vals = [h for h in st["history"][-12:]]
            spark = "".join(
                "×" if v is None else BLOCKS[1 + min(7, int(v / 40.0))] for v in vals
            )
            t.append("  " + spark, Style(color=col))
            if st["avg"] is None:
                t.append("  avg --", Style(color=C_MUTED))
            else:
                t.append(f"  avg {st['avg']:.1f} ms" if st["avg"] < 10 else f"  avg {st['avg']:.0f} ms", Style(color=C_MUTED))
            t.append(f"  loss {st['loss']:.0f}%", Style(color=C_RED if st["loss"] > 0 else C_MUTED))
        t.append("   │   ", Style(color=LINE))
        ff_col = C_ACCENT if st["ffmpeg_ok"] else (C_CYAN if st["checking"] else C_RED)
        t.append("● ", Style(color=ff_col))
        t.append(f"FFmpeg {st['ffmpeg_label']}", Style(color=C_TEXT))
        t.append("   │   ", Style(color=LINE))
        t.append("● ", Style(color=C_ACCENT if st["ytdlp_ok"] else C_RED))
        t.append(f"yt-dlp {'OK' if st['ytdlp_ok'] else 'Missing'}", Style(color=C_TEXT))
        self.query_one("#status", StatusBar).update(t)

    def _update_libinfo(self) -> None:
        total = sum(len(pl["tracks"]) for pl in self.playlists)
        with self.mix_lock:
            cnt, busy = len(self.mix_queue), self.mix_loading
        if self.play_pl_idx is None and self.autoplay_mix:
            mix = ("Mix: searching..." if busy else f"Mix: {cnt} queued", C_CYAN if busy else C_ACCENT)
        elif self.autoplay_mix:
            mix = ("Mix: standby", C_MUTED)
        else:
            mix = ("Mix: off", C_MUTED)
        t = Text()
        t.append("● Unsaved changes\n" if self.dirty else "● All changes saved\n", Style(color=C_AMBER if self.dirty else C_ACCENT))
        t.append(f"{len(self.playlists)} playlists · {total} tracks\n", Style(color=C_MUTED))
        t.append(mix[0], Style(color=mix[1]))
        self.query_one("#libinfo", Static).update(t)

    def _update_chips(self, snap: dict) -> None:
        playing = snap["mode"] != "none" and not snap["paused"] and not snap["loading"]
        play = self.query_one("#c-play", Chip)
        play.update(" ❚❚ " if playing else " ▶ ")
        self.query_one("#c-shuf", Chip).set_class(self.shuffle, "on")
        rep = self.query_one("#c-rep", Chip)
        rep.update(f"↻ Repeat {LOOP_MODES[self.loop_idx]}")
        rep.set_class(self.loop_idx != 2, "on")
        self.query_one("#c-mix", Chip).set_class(self.autoplay_mix, "on")

    # -------------------------------------------------------------- actions --- #
    def action_play_pause(self) -> None:
        snap = self.snap
        if snap["mode"] == "none" and not snap["loading"]:
            self._play_from_playlist(self.view_pl_idx, self.track_sel)
        else:
            self.audio.toggle_pause()

    def action_play_selected(self) -> None:
        self._play_from_playlist(self.view_pl_idx, self.track_sel)

    def action_play_yt(self) -> None:
        tbl = self.query_one("#yt-results", ListTable)
        self._play_yt(tbl.cursor_row)

    def action_next(self) -> None:
        self._advance_track(1)

    def action_prev(self) -> None:
        self._advance_track(-1)

    def action_seek(self, delta: float) -> None:
        self.audio.seek(float(delta))

    def action_volume_up(self) -> None:
        self.audio.change_volume(0.05)

    def action_volume_down(self) -> None:
        self.audio.change_volume(-0.05)

    def action_toggle_mute(self) -> None:
        self.audio.toggle_mute()

    def action_cycle_visual(self) -> None:
        viz = self.query_one("#viz", Visualizer)
        viz.set_mode(viz.mode + 1)

    def action_toggle_shuffle(self) -> None:
        self.shuffle = not self.shuffle

    def action_cycle_repeat(self) -> None:
        self.loop_idx = (self.loop_idx + 1) % len(LOOP_MODES)

    def action_toggle_mix(self) -> None:
        self.autoplay_mix = not self.autoplay_mix
        if self.autoplay_mix:
            tr = self.snap["track"]
            with self.mix_lock:
                need = (
                    self.play_pl_idx is None and not self.mix_queue and not self.mix_loading
                    and tr is not None and tr.get("source") == "youtube"
                )
            if need and tr is not None:
                self._fetch_mix_async(tr)
            self.toast("YouTube Mix autoplay: ON", timeout=1.8)
        else:
            with self.mix_lock:
                self.mix_pending_play = False
            self.toast("YouTube Mix autoplay: OFF", "warning", 1.8)

    def action_recheck(self) -> None:
        self.sys_status.refresh()
        self.toast("Re-checking connection, ffmpeg and yt-dlp...", timeout=1.5)

    def action_save(self) -> None:
        self._save_now()

    def action_back(self) -> None:
        focused = self.focused
        tabs = self.query_one("#tabs", TabbedContent)
        if isinstance(focused, Input):
            self.query_one("#yt-results" if tabs.active == "tab-yt" and self.yt_results else "#tracks").focus()
            if tabs.active == "tab-yt" and not self.yt_results:
                tabs.active = "tab-tracks"
        elif tabs.active != "tab-tracks":
            tabs.active = "tab-tracks"

    def action_show_tab(self, name: str) -> None:
        tabs = self.query_one("#tabs", TabbedContent)
        target = f"tab-{name}"
        # pressing L again while on lyrics returns to the track list
        if name == "lyrics" and tabs.active == target and not isinstance(self.focused, Input):
            target = "tab-tracks"
        tabs.active = target
        self.call_after_refresh(self._focus_for_tab, target)

    def action_focus_search(self) -> None:
        self.query_one("#tabs", TabbedContent).active = "tab-yt"
        self.call_after_refresh(self.query_one("#yt-input").focus)

    async def action_quit(self) -> None:
        if self.dirty:
            def after(choice: str | None) -> None:
                if choice == "save":
                    self._save_now()
                    self.exit()
                elif choice == "discard":
                    self.exit()

            self.push_screen(
                ChoiceModal(
                    "You have unsaved changes.",
                    [("Save & quit", "save", "success"), ("Discard & quit", "discard", "error"), ("Cancel", "cancel", "default")],
                ),
                after,
            )
        else:
            self.exit()

    # ---- playlists / tracks management ---------------------------------- #
    def action_new_playlist(self) -> None:
        def cb(name: str | None) -> None:
            if not name:
                return
            self.playlists.append({"id": uuid.uuid4().hex[:8], "name": name, "tracks": []})
            self.view_pl_idx = len(self.playlists) - 1
            self.track_sel = 0
            self.dirty = True
            self.refresh_playlists()
            self.refresh_tracks()
            self.toast(f"Playlist '{name}' created.")

        self.push_screen(PromptModal("New playlist name", placeholder="e.g. Late night drive"), cb)

    def action_rename_playlist(self) -> None:
        pl = self.active_playlist()
        if pl is None:
            return

        def cb(name: str | None) -> None:
            if name:
                pl["name"] = name
                self.dirty = True
                self.refresh_playlists()
                self.refresh_tracks()

        self.push_screen(PromptModal("Rename playlist", value=pl["name"]), cb)

    def _confirm_delete(self, message: str, then) -> None:
        def cb(choice: str | None) -> None:
            if choice == "yes":
                then()

        self.push_screen(ChoiceModal(message, [("Delete", "yes", "error"), ("Cancel", "cancel", "default")]), cb)

    def action_delete_playlist(self) -> None:
        pl = self.active_playlist()
        if pl is None:
            return

        def do() -> None:
            removed = self.playlists.pop(self.view_pl_idx)
            if self.play_pl_idx == self.view_pl_idx:
                self.play_pl_idx = self.play_track_idx = None
            elif self.play_pl_idx is not None and self.play_pl_idx > self.view_pl_idx:
                self.play_pl_idx -= 1
            self._clamp_selections()
            self.dirty = True
            self.refresh_playlists()
            self.refresh_tracks()
            self.toast(f"Playlist '{removed['name']}' deleted.", "warning")

        self._confirm_delete(f"Delete playlist '{pl['name']}' and its {len(pl['tracks'])} tracks?", do)

    def action_delete_track(self) -> None:
        pl = self.active_playlist()
        if not pl or not pl["tracks"]:
            return
        idx = self.track_sel
        if not (0 <= idx < len(pl["tracks"])):
            return

        def do() -> None:
            removed = pl["tracks"].pop(idx)
            if self.play_pl_idx == self.view_pl_idx and self.play_track_idx is not None:
                if self.play_track_idx == idx:
                    self.play_track_idx = None
                elif self.play_track_idx > idx:
                    self.play_track_idx -= 1
            self._clamp_selections()
            self.dirty = True
            self.refresh_playlists()
            self.refresh_tracks()
            self.toast(f"Removed '{fit_text(str(removed.get('title', '')), 40)}'.", "warning")

        self._confirm_delete(f"Remove '{fit_text(str(pl['tracks'][idx].get('title', '')), 40)}' from this playlist?", do)

    def action_delete_context(self) -> None:
        if getattr(self.focused, "id", "") == "playlists":
            self.action_delete_playlist()
        else:
            self.action_delete_track()

    # ---- local files ---------------------------------------------------- #
    def action_browse_files(self) -> None:
        def cb(paths: list | None) -> None:
            if paths:
                self._add_local_paths([Path(p) for p in paths])

        self.push_screen(FileBrowser(self.last_browse_dir), cb)

    def action_fb_goto(self, name: str) -> None:
        screen = self.screen
        if isinstance(screen, FileBrowser):
            screen.go_quick(name)

    def action_add_path(self) -> None:
        def cb(val: str | None) -> None:
            if not val:
                return
            p = Path(val.strip().strip('"').strip("'")).expanduser()
            files = scan_audio(p)
            if files:
                self._add_local_paths(files)
            else:
                self.toast("That path has no supported audio files.", "error")

        self.push_screen(PromptModal("Path to an audio file or folder", placeholder="/home/me/Music  or  C:\\Music\\song.mp3"), cb)

    def _add_local_paths(self, paths: list[Path]) -> None:
        pl = self.active_playlist()
        if pl is None:
            pl = {"id": uuid.uuid4().hex[:8], "name": "Local Music", "tracks": []}
            self.playlists.append(pl)
            self.view_pl_idx = len(self.playlists) - 1
        existing = {t.get("path") for t in pl["tracks"] if t.get("source") == "local"}
        added = 0
        for p in paths:
            try:
                resolved = str(p.resolve())
            except OSError:
                continue
            if resolved in existing or p.suffix.lower() not in LOCAL_EXT:
                continue
            pl["tracks"].append(build_local_track(p))
            existing.add(resolved)
            added += 1
            self.last_browse_dir = p.parent
        if added:
            self.dirty = True
            self.refresh_playlists()
            self.refresh_tracks()
            self.toast(f"Added {added} track(s) to '{pl['name']}'.")
        else:
            self.toast("Nothing new to add (duplicates or unsupported files).", "warning")

    # ---- YouTube -> playlist -------------------------------------------- #
    def action_add_yt(self) -> None:
        tabs = self.query_one("#tabs", TabbedContent)
        if tabs.active != "tab-yt" or not self.yt_results:
            return
        idx = self.query_one("#yt-results", ListTable).cursor_row
        if not (0 <= idx < len(self.yt_results)):
            return
        track = dict(self.yt_results[idx])

        def after(choice: int | None) -> None:
            if choice is None:
                return
            if choice == -1:
                def named(name: str | None) -> None:
                    if name:
                        self.playlists.append({"id": uuid.uuid4().hex[:8], "name": name, "tracks": []})
                        self.refresh_playlists()
                        self._add_track_to_playlist(len(self.playlists) - 1, track)

                self.push_screen(PromptModal("New playlist name"), named)
            else:
                self._add_track_to_playlist(choice, track)

        self.push_screen(PickPlaylistModal(self.playlists, track["title"], self.view_pl_idx), after)

    def _add_track_to_playlist(self, pl_idx: int, track: dict) -> None:
        if not (0 <= pl_idx < len(self.playlists)):
            return
        pl = self.playlists[pl_idx]
        vid = track.get("video_id")
        if vid and any(t.get("video_id") == vid for t in pl["tracks"]):
            self.toast(f"Already in '{pl['name']}'.", "warning")
            return
        pl["tracks"].append(dict(track))
        self.dirty = True
        self.refresh_playlists()
        self.refresh_tracks()
        self.toast(f"Added to '{pl['name']}'.")

    # ---- lyrics --------------------------------------------------------- #
    def action_lyrics_search(self) -> None:
        track = self.snap["track"]
        if not track:
            self.toast("Play a track first.", "warning")
            return

        def cb(q: str | None) -> None:
            if q:
                self.lyrics.search_online(track, custom_query=q)

        self.push_screen(PromptModal("Search lyrics on LRCLIB", value=clean_track_query(track)), cb)

    def action_lyrics_import(self) -> None:
        track = self.snap["track"]
        if not track:
            self.toast("Play a track first.", "warning")
            return

        def cb(val: str | None) -> None:
            if not val:
                return
            p = Path(val.strip().strip('"').strip("'")).expanduser()
            ok, msg = self.lyrics.load_manual_file(track, p)
            if ok:
                self._update_playing_track_meta("lyrics_path", str(p.resolve()))
                self._update_playing_track_meta("lyrics_offset", 0.0)
            self.toast(msg, "information" if ok else "error", 4.0)

        self.push_screen(PromptModal("Path to a lyrics file (.lrc / .txt)"), cb)

    def action_lyrics_save(self) -> None:
        track = self.snap["track"]
        if not track:
            self.toast("Nothing is playing.", "warning")
            return
        ok, out_path, msg = self.lyrics.save_current_to_disk(track)
        if ok and out_path is not None:
            self._update_playing_track_meta("lyrics_path", str(out_path.resolve()))
            self._update_playing_track_meta("lyrics_offset", 0.0)
            self.toast(f"{msg}  (press S to save the library)", timeout=4.0)
        else:
            self.toast(msg, "warning", 3.5)

    def action_lyrics_offset(self, delta: float) -> None:
        if float(delta) == 0.0:
            off = self.lyrics.reset_offset()
        else:
            off = self.lyrics.adjust_offset(float(delta))
        self._update_playing_track_meta("lyrics_offset", off)
        self.toast(f"Lyrics offset: {off:+.1f}s", timeout=1.5)


# --------------------------------------------------------------------------- #
def main() -> None:
    lib_path = Path(__file__).resolve().parent / "library.json"
    import_target = sys.argv[1] if len(sys.argv) > 1 else None
    app = TermifyApp(lib_path=lib_path, import_target=import_target)
    try:
        app.run()
    finally:
        app.sys_status.stop()
        app.audio.close()


if __name__ == "__main__":
    main()