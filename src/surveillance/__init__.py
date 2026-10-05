"""SnapSecure surveillance package."""

from src.surveillance.camera_trigger import (
    capture_and_check_surfer,
    async_capture_and_check_surfer,
    capture_single_camera_frame,
    detect_faces,
    is_collab_mode,
    set_collab_mode,
    toggle_collab_mode,
    get_surveillance_state,
    get_incident_log,
)

__all__ = [
    "capture_and_check_surfer",
    "async_capture_and_check_surfer",
    "capture_single_camera_frame",
    "detect_faces",
    "is_collab_mode",
    "set_collab_mode",
    "toggle_collab_mode",
    "get_surveillance_state",
    "get_incident_log",
]
