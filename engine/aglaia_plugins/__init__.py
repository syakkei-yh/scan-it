"""Image preprocessing helpers and optional Aglaia plugins for Scan It!."""
from .physical_paper_detector import (
    detect_spread_gutter_x,
    split_spread_image,
)
from .scansnap_tone_renderer import render_scansnap_page
from .vertical_spine_dewarper import build_six_point_sample_map

__all__ = [
    "build_six_point_sample_map",
    "detect_spread_gutter_x",
    "render_scansnap_page",
    "split_spread_image",
]

try:
    from .physical_paper_detector import PhysicalPaperDetector
    from .scansnap_tone_renderer import ScanSnapToneProcessor
    from .vertical_spine_dewarper import VerticalSpineDewarper

    __all__ = [
        "PhysicalPaperDetector",
        "ScanSnapToneProcessor",
        "VerticalSpineDewarper",
        *__all__,
    ]
except ImportError:
    pass
