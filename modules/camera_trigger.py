"""
Proxy module exposing camera_trigger from src.surveillance.camera_trigger.
Allows importing from either 'modules.camera_trigger' or 'src.surveillance.camera_trigger'.
"""

import sys
import os

# Ensure project root is in sys.path
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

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
    clear_incident_log,
    check_for_bystanders,
    async_bystander_check,
    detect_faces_in_frame,
    capture_single_webcam_frame,
    _camera_lock,
    _last_trigger_times,
    DEBOUNCE_COOLDOWN_SECONDS,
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
    "clear_incident_log",
    "check_for_bystanders",
    "async_bystander_check",
    "detect_faces_in_frame",
    "capture_single_webcam_frame",
    "_camera_lock",
    "_last_trigger_times",
    "DEBOUNCE_COOLDOWN_SECONDS",
]
