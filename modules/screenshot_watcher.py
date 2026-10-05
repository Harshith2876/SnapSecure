"""Zero-Disk Event-Driven Screenshot Surveillance Watcher.

Listens for Windows clipboard updates via native Win32 API and file additions
in the default Screenshots directory via watchdog without polling loops.
Deduplicates captured screenshots via SHA-256 and holds them strictly in RAM_STORE.
Includes Tier 1 Foreground Window Title Sniffer with cross-platform safety.
"""

import hashlib
import io
import os
import sys
import threading
import time
import webbrowser
from typing import Dict, Optional

from PIL import Image, ImageGrab
from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from modules.memory_store import RAM_STORE

IS_WINDOWS = sys.platform == "win32"

if IS_WINDOWS:
    import ctypes
    import win32api
    import win32con
    import win32gui

    try:
        user32 = ctypes.windll.user32
    except Exception:
        user32 = None

    WM_CLIPBOARDUPDATE = 0x031D
    WM_DESTROY = 0x0002
else:
    user32 = None
    WM_CLIPBOARDUPDATE = 0
    WM_DESTROY = 0


ENTERTAINMENT_KEYWORDS = (
    "spotify", "vlc", "netflix", "youtube", "media player", "disney",
    "prime video", "steam", "twitch", "itunes", "groove music"
)

INFRASTRUCTURE_KEYWORDS = (
    "terminal", "code", ".env", "postman", "aws", "bank", "chrome",
    "firefox", "edge", "cmd", "powershell", "bash", "putty", "dbeaver",
    "datagrip", "insomnia", "intellij", "pycharm", "sublime", "notepad"
)


def get_active_window_title() -> str:
    """Inspect the foreground window title via Win32 API with cross-platform fallback."""
    if IS_WINDOWS:
        try:
            hwnd = win32gui.GetForegroundWindow()
            if hwnd:
                return (win32gui.GetWindowText(hwnd) or "").strip()
        except Exception:
            pass
    return ""


def check_window_tier(title: str) -> dict:
    """Tier 1 Sniffer: Classify active window context (<0.1ms)."""
    t_lower = (title or "").lower()
    is_entertainment = any(kw in t_lower for kw in ENTERTAINMENT_KEYWORDS)
    is_infra = any(kw in t_lower for kw in INFRASTRUCTURE_KEYWORDS)
    bypass = is_entertainment and not is_infra
    return {
        "title": title,
        "is_entertainment": is_entertainment,
        "is_infrastructure": is_infra,
        "bypass": bypass,
    }


class ScreenshotWatcher:
    """Event-driven Windows screenshot watcher with 0% idle CPU and RAM deduplication."""

    def __init__(self, host: str = "127.0.0.1", port: int = 5000, dedup_ttl: float = 10.0):
        self.host = host
        self.port = port
        self.dedup_ttl = dedup_ttl
        self._recent_hashes: Dict[str, float] = {}
        self._hash_lock = threading.Lock()
        self._running = False
        self._clipboard_thread: Optional[threading.Thread] = None
        self._observer: Optional[Observer] = None
        self._hwnd: Optional[int] = None

    def _hash_image(self, image: Image.Image) -> str:
        """Compute fast SHA-256 digest of raw image bytes in memory."""
        try:
            raw_bytes = image.convert("RGB").tobytes()
        except Exception:
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            raw_bytes = buf.getvalue()
        return hashlib.sha256(raw_bytes).hexdigest()

    def _is_duplicate_and_record(self, hash_val: str) -> bool:
        """Return True if image hash was already processed within dedup_ttl."""
        now = time.time()
        with self._hash_lock:
            # Clean up old hashes
            expired = [h for h, ts in self._recent_hashes.items() if (now - ts) > self.dedup_ttl]
            for h in expired:
                del self._recent_hashes[h]

            if hash_val in self._recent_hashes:
                return True
            self._recent_hashes[hash_val] = now
            return False

    def _handle_detected_image(
        self, image: Image.Image, source: str = "clipboard", force_scan: bool = False
    ) -> None:
        """Handle newly captured screenshot strictly in RAM with Tier 1 gate check."""
        if image is None:
            return

        try:
            # Tier 1 Sniffer: Active Foreground Window Check (<0.1ms)
            window_title = get_active_window_title()
            tier = check_window_tier(window_title)

            if tier["bypass"] and not force_scan:
                print(f" [Tier 1 Sniffer] Immediate bypass (<0.1ms) for harmless window: '{window_title}'")
                return

            if tier["is_infrastructure"]:
                print(f" [Tier 1 Sniffer] Flagged target infrastructure window: '{window_title}'")

            img_hash = self._hash_image(image)
            if self._is_duplicate_and_record(img_hash):
                return

            # Store in RAM with zero disk writes
            scan_id = RAM_STORE.put(image)
            print(f" [*] Screenshot captured via {source}! Scan ID: {scan_id} (Window: '{window_title}')")

            # Trigger immediate desktop notification toast
            self._show_notification(scan_id)
        except Exception as exc:
            pass

    def _show_notification(self, scan_id: str) -> None:
        """Display an immediate desktop notification popup."""
        toast_thread = threading.Thread(
            target=self._render_toast_ui,
            args=(scan_id,),
            daemon=True,
            name=f"SnapSecureToast-{scan_id[:8]}"
        )
        toast_thread.start()

    def _render_toast_ui(self, scan_id: str) -> None:
        """Render a dark-mode styled desktop popup in the bottom-right corner."""
        try:
            import tkinter as tk
        except ImportError:
            return

        def on_click(event=None):
            try:
                # Trigger single-frame shoulder surfer check on notification click
                try:
                    from src.surveillance.camera_trigger import capture_and_check_surfer
                    capture_and_check_surfer(event_type="watchdog_notification_click", async_exec=True)
                except Exception:
                    pass
                target_url = f"http://{self.host}:{self.port}/surveillance/{scan_id}?from_notification=1"
                webbrowser.open(target_url)
            finally:
                root.destroy()

        def on_close(event=None):
            root.destroy()

        try:
            root = tk.Tk()
            root.withdraw()
            root.title("SnapSecure")
            root.overrideredirect(True)
            root.attributes("-topmost", True)

            # Toast Dimensions & Positioning (bottom-right desktop corner)
            toast_w = 340
            toast_h = 110
            screen_w = root.winfo_screenwidth()
            screen_h = root.winfo_screenheight()
            pos_x = screen_w - toast_w - 24
            pos_y = screen_h - toast_h - 64
            root.geometry(f"{toast_w}x{toast_h}+{pos_x}+{pos_y}")

            # Styling colors matching SnapSecure theme
            bg_color = "#080c14"
            border_color = "#69f0c7"
            text_primary = "#eef4ff"
            text_muted = "#92a2c1"

            root.configure(bg=border_color)

            # Inner container with padding to create a subtle glow border
            container = tk.Frame(root, bg=bg_color, bd=0)
            container.pack(fill=tk.BOTH, expand=True, padx=1, pady=1)

            # Header bar
            header = tk.Frame(container, bg=bg_color)
            header.pack(fill=tk.X, padx=14, pady=(10, 2))

            title_lbl = tk.Label(
                header,
                text="🛡️ SnapSecure Surveillance",
                font=("Segoe UI", 10, "bold"),
                fg=border_color,
                bg=bg_color,
            )
            title_lbl.pack(side=tk.LEFT)

            close_btn = tk.Label(
                header,
                text="✕",
                font=("Segoe UI", 9, "bold"),
                fg=text_muted,
                bg=bg_color,
                cursor="hand2",
            )
            close_btn.pack(side=tk.RIGHT)
            close_btn.bind("<Button-1>", on_close)

            # Body message
            body_lbl = tk.Label(
                container,
                text="New screenshot detected.\nClick to scan for sensitive information.",
                font=("Segoe UI", 9),
                fg=text_primary,
                bg=bg_color,
                justify=tk.LEFT,
                anchor="w",
            )
            body_lbl.pack(fill=tk.X, padx=14, pady=(2, 6))

            # Clickable trigger across labels and container
            for widget in (container, header, title_lbl, body_lbl):
                widget.bind("<Button-1>", on_click)
                widget.config(cursor="hand2")

            # Auto-dismiss after 12 seconds
            root.after(12000, root.destroy)

            root.deiconify()
            root.mainloop()
        except Exception as e:
            print(f"\n[!] Desktop Toast UI failed to render: {e}")
            print(f"[*] FALLBACK: Screenshot detected! Open this link manually:")
            print(f"[*] http://{self.host}:{self.port}/surveillance/{scan_id}\n")

    # ---------------------------------------------------------
    # Native Windows API Clipboard Listener
    # ---------------------------------------------------------
    def _create_clipboard_listener_window(self) -> None:
        """Register a hidden message-only window and attach clipboard listener."""
        if not IS_WINDOWS:
            return

        try:
            import pythoncom
            pythoncom.CoInitialize()
        except ImportError:
            pass

        class_name = f"SnapSecureClipboardWatcher_{os.getpid()}_{int(time.time())}"
        wc = win32gui.WNDCLASS()
        wc.lpfnWndProc = self._wnd_proc
        wc.lpszClassName = class_name
        wc.hInstance = win32api.GetModuleHandle(None)

        try:
            atom = win32gui.RegisterClass(wc)
        except Exception:
            pass

        self._hwnd = win32gui.CreateWindowEx(
            0, class_name, "SnapSecureClipboardWatcherWindow", 0, 0, 0, 0, 0,
            win32con.HWND_MESSAGE, 0, wc.hInstance, None,
        )
        if user32 and self._hwnd:
            user32.AddClipboardFormatListener(self._hwnd)
        win32gui.PumpMessages()

    def _wnd_proc(self, hwnd, msg, wparam, lparam):
        """Window message handler for clipboard update notifications."""
        if msg == WM_CLIPBOARDUPDATE:
            self._on_clipboard_update()
            return 0
        elif msg == WM_DESTROY:
            if user32 and self._hwnd:
                try:
                    user32.RemoveClipboardFormatListener(self._hwnd)
                except Exception:
                    pass
            if IS_WINDOWS:
                win32gui.PostQuitMessage(0)
            return 0
        if IS_WINDOWS:
            return win32gui.DefWindowProc(hwnd, msg, wparam, lparam)
        return 0

    def _on_clipboard_update(self) -> None:
        """Handle WM_CLIPBOARDUPDATE event."""
        for attempt in range(6):
            try:
                time.sleep(0.15)
                img = ImageGrab.grabclipboard()
                if isinstance(img, Image.Image):
                    self._handle_detected_image(img, source="clipboard")
                    return
            except Exception as e:
                print(f"[DEBUG] Clipboard lock / read fail (Attempt {attempt+1}): {e}")
                time.sleep(0.1)

    # ---------------------------------------------------------
    # Watchdog Filesystem Watcher (Screenshots Directory)
    # ---------------------------------------------------------
    def _start_filesystem_watcher(self) -> None:
        """Monitor %USERPROFILE%/Pictures/Screenshots for saved screenshots."""
        user_profile = os.environ.get("USERPROFILE", os.path.expanduser("~"))
        screenshots_dir = os.path.join(user_profile, "Pictures", "Screenshots")

        try:
            os.makedirs(screenshots_dir, exist_ok=True)
        except Exception:
            pass

        watch_target = screenshots_dir if os.path.exists(screenshots_dir) else os.path.join(user_profile, "Pictures")
        if not os.path.exists(watch_target):
            return

        watcher_self = self

        class ScreenshotFileHandler(FileSystemEventHandler):
            def on_created(self, event):
                if event.is_directory:
                    return
                self._process(event.src_path)

            def on_modified(self, event):
                if event.is_directory:
                    return
                self._process(event.src_path)

            def _process(self, file_path):
                ext = os.path.splitext(file_path)[1].lower()
                if ext not in (".png", ".jpg", ".jpeg", ".bmp", ".webp"):
                    return

                for attempt in range(8):
                    try:
                        time.sleep(0.25)
                        if os.path.getsize(file_path) > 0:
                            with Image.open(file_path) as img:
                                ram_img = img.copy()
                            watcher_self._handle_detected_image(ram_img, source="filesystem")
                            return
                    except Exception as e:
                        time.sleep(0.2)

        self._observer = Observer()
        self._observer.schedule(ScreenshotFileHandler(), path=watch_target, recursive=False)
        self._observer.start()

    # ---------------------------------------------------------
    # Lifecycle Controls
    # ---------------------------------------------------------
    def start(self) -> None:
        """Start both native clipboard and filesystem listeners."""
        if self._running:
            return
        self._running = True

        if IS_WINDOWS:
            self._clipboard_thread = threading.Thread(
                target=self._create_clipboard_listener_window,
                daemon=True,
                name="SnapSecureClipboardListener"
            )
            self._clipboard_thread.start()

        try:
            self._start_filesystem_watcher()
        except Exception:
            pass

    def stop(self) -> None:
        """Stop watcher listeners cleanly."""
        self._running = False
        if self._observer:
            try:
                self._observer.stop()
                self._observer.join(timeout=1.0)
            except Exception:
                pass

        if IS_WINDOWS and self._hwnd:
            try:
                if user32:
                    user32.RemoveClipboardFormatListener(self._hwnd)
                win32gui.PostMessage(self._hwnd, WM_DESTROY, 0, 0)
            except Exception:
                pass
