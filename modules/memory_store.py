"""In-memory thread-safe storage for screenshot surveillance.

Privacy guarantee: Screenshots and analysis results exist strictly in RAM.
No image buffers or temporary files are written to disk.
Expiration is evaluated lazily on access to maintain 0% idle CPU usage.
"""

import io
import os
import threading
import time
import uuid
from typing import Any, Dict, Optional
from PIL import Image


class MemoryStore:
    """Thread-safe in-memory store for screenshot sessions with lazy expiration."""

    def __init__(self, default_ttl: int = 1800, max_items: int = 30):
        self._store: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.RLock()
        self.default_ttl = int(os.environ.get("SNAPSECURE_SCAN_TTL", str(default_ttl)))
        self.max_items = int(os.environ.get("SNAPSECURE_MAX_SCANS", str(max_items)))

    def _cleanup_expired_locked(self) -> None:
        """Purge expired sessions on-demand without background timer threads."""
        now = time.time()
        expired_keys = [
            sid for sid, data in self._store.items()
            if (now - data.get("created_at", now)) > data.get("ttl", self.default_ttl)
        ]
        for sid in expired_keys:
            self._store.pop(sid, None)

        # Enforce max bounds if store exceeds limit
        while len(self._store) > self.max_items:
            oldest_key = next(iter(self._store))
            self._store.pop(oldest_key, None)

    def put(self, image: Image.Image, scan_id: Optional[str] = None, ttl: Optional[int] = None) -> str:
        """Store a new screenshot session in RAM with lazy cleanup."""
        if scan_id is None:
            scan_id = str(uuid.uuid4())
        
        session_data = {
            "image": image,
            "status": "WAITING_FOR_USER",  # WAITING_FOR_USER | PROCESSING | READY | FAILED
            "results": None,
            "error": None,
            "created_at": time.time(),
            "ttl": ttl or self.default_ttl,
        }

        with self._lock:
            self._cleanup_expired_locked()
            self._store[scan_id] = session_data

        return scan_id

    def get_session(self, scan_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve full session dictionary if valid and not expired."""
        with self._lock:
            self._cleanup_expired_locked()
            session = self._store.get(scan_id)
            if session:
                return session
            return None

    def get(self, scan_id: str) -> Optional[Image.Image]:
        """Retrieve PIL.Image for a given scan_id."""
        session = self.get_session(scan_id)
        if session:
            return session.get("image")
        return None

    def update_status(
        self,
        scan_id: str,
        status: str,
        results: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> bool:
        """Update the processing status, results, or error for a session."""
        with self._lock:
            session = self._store.get(scan_id)
            if not session:
                return False
            session["status"] = status
            if results is not None:
                session["results"] = results
            if error is not None:
                session["error"] = error
            return True

    def pop(self, scan_id: str) -> Optional[Dict[str, Any]]:
        """Remove and return session from RAM."""
        with self._lock:
            self._cleanup_expired_locked()
            return self._store.pop(scan_id, None)

    def get_png_bytes(self, scan_id: str) -> Optional[bytes]:
        """Get PNG encoded bytes of the stored image directly from RAM."""
        session = self.get_session(scan_id)
        if not session:
            return None
        
        # If preview_png is cached in results, prefer it
        results = session.get("results")
        if results and results.get("preview_png"):
            return results["preview_png"]

        # Otherwise encode original PIL image on the fly to in-memory BytesIO
        img = session.get("image")
        if img is None:
            return None
        
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
        return buffer.getvalue()

    def clear(self) -> None:
        """Purge all sessions from RAM."""
        with self._lock:
            self._store.clear()

    def __len__(self) -> int:
        with self._lock:
            self._cleanup_expired_locked()
            return len(self._store)

    def __contains__(self, scan_id: str) -> bool:
        with self._lock:
            self._cleanup_expired_locked()
            return scan_id in self._store


# Global singleton instance
RAM_STORE = MemoryStore()
