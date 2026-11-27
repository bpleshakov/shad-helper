"""Find one new native video view for an unresolved illustration."""

import re
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import pymupdf

from . import video
from .illustration_stitching import MAX_FRAME_SECONDS, recovered_scroll
from .jobs import fingerprint, sha256_file, write_json


def _file_key(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=8)
def _recording(path, digest, file_key):
    # Hash a large recording once per revision, including across neighboring observations.
    return video.probe_video(path) if sha256_file(path) == digest else None


def _scroll_direction(detail):
    # Downward motion of the original marks reveals the top of the page.
    top = re.search(r"верх|\b(?:top|upper)\b", detail, re.IGNORECASE)
    bottom = re.search(r"нижн|снизу|внизу|\bниз\b|\b(?:bottom|lower)\b", detail, re.IGNORECASE)
    return int(bool(top)) - int(bool(bottom))


def recovery_frame(media, reference, known_paths, observation, detail, folder):
    """Select locally. Only the crop verifier can establish identity and completeness."""
    def skip(reason):
        write_json(folder / "selection.json", {"status": "skipped", "reason": reason})

    if not media.get("path"):
        return skip("Original recording unavailable")
    try:
        import cv2
    except ImportError:
        return skip("OpenCV unavailable")
    try:
        path = Path(media["path"])
        key = _file_key(path)
        metadata = _recording(path, media["sha256"], key)
        if not metadata:
            return skip("Recording does not match the original video")
        if metadata["rotation"] % 360:
            return skip("Rotated video stream")
        timestamp = reference["timestamp"]
        start = max(media["clip_start"], metadata["start"], timestamp - MAX_FRAME_SECONDS)
        end = min(media["clip_end"], metadata["end"], timestamp + MAX_FRAME_SECONDS)
        if start >= end:
            return skip("Empty search interval")
        width = min(480, metadata["width"])
        height = max(1, round(width * metadata["height"] / metadata["width"]))
        box = observation["box"]
        left, top, right, bottom = (round(value * size) for value, size in zip(box, (width, height) * 2))
        if min(right - left, bottom - top) < 4:
            return skip("Figure is too small to distinguish views locally")

        def region(gray):
            return cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)[top:bottom, left:right]

        known = [region(cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)) for image in dict.fromkeys(known_paths)]
        threshold = video.SELECTION_SETTINGS["settled_change_fraction"]

        def novel(view):
            return all(video._difference(previous, view)[0] >= threshold for previous in known)

        scroll = observation["source_kind"] == "printed"
        direction = _scroll_direction(detail) if scroll else 0
        # Track a strip at the missing edge. Matching overlap can reveal a large scroll
        # even when most of the two frames differs. Compare with every view already shown.
        first = known[0]
        strip_height = max(2, len(first) // 4)
        edge = 0 if direction > 0 else len(first) - strip_height
        strip = first[edge:edge + strip_height]

        def revealed(view):
            if not direction:
                return abs(video._scroll(first, view))
            if strip.std() < 5:
                return 0
            match = cv2.matchTemplate(view, strip, cv2.TM_CCOEFF_NORMED)
            _, confidence, _, (_, y) = cv2.minMaxLoc(match)
            return direction * (y - edge) if confidence >= 0.75 else 0

        seen_extent = max(revealed(view) for view in known) if direction else 0
        candidates = {}
        for moment, gray in video._proxy_frames(path, metadata, start, end):
            if not start <= moment < end or moment == timestamp:
                continue
            view = region(gray)
            if not novel(view):
                continue
            extent = revealed(view)
            if direction and extent <= seen_extent + 1:
                continue
            # Neighboring moments at the same scroll offset supply the same rows.
            bucket = round(extent / 4) if scroll else 0
            candidates.setdefault(bucket, []).append((extent, -abs(moment - timestamp), moment))

        moments = []
        for bucket in sorted(candidates, reverse=True)[:4]:
            views = candidates[bucket]
            best = max(views)
            moments.append(best[2])
            if scroll and bucket:
                # A thumbnail offset can hide a fractional-pixel shift. Test another
                # native moment showing the same rows before giving up that overlap.
                other = max(views, key=lambda view: (view[0], abs(view[2] - best[2])))
                if other != best:
                    moments.append(other[2])

        sample = folder / "sample.png"
        probe = folder / "probe.png"
        selected = None
        original = pymupdf.Pixmap(known_paths[0]) if scroll else None
        for moment in moments:
            video._native_frame(path, metadata, moment, probe)
            native_view = region(cv2.imread(str(probe), cv2.IMREAD_GRAYSCALE))
            if not novel(native_view) or (direction and revealed(native_view) <= seen_extent + 1):
                continue
            pixels = pymupdf.Pixmap(probe)
            frame = {"visual_id": f"frame_{metadata['stream_index']}_{round(moment * 1000000):012d}",
                     "timestamp": moment, "sha256": sha256_file(probe), "size": [pixels.width, pixels.height]}
            record = {"frame": frame, "media_sha256": media["sha256"], "detail_to_verify": detail}
            joint = recovered_scroll(original, pixels, box) if scroll else None
            if joint is not None:
                assembled, alignment = joint
                image = folder / "assembled.png"
                assembled.save(image)
                combined = {"visual_id": "scroll_" + fingerprint((reference, frame, alignment))[:24],
                            "timestamp": moment, "sha256": sha256_file(image),
                            "size": [assembled.width, assembled.height]}
                selected = image, {**record, "frame": combined, "sample": frame, "scroll": alignment}
                shutil.copyfile(probe, sample)
                break
            if selected is None:
                shutil.copyfile(probe, sample)
                selected = sample, record
            if not scroll:
                break
        probe.unlink(missing_ok=True)
        if selected is None or _file_key(path) != key:
            return skip("No new view from the original recording")
        image, record = selected
        write_json(folder / "selection.json", {**record, "status": "selected", "search_interval": [start, end]})
        return (image, record["frame"]), record
    except (KeyError, OSError, ValueError, RuntimeError, subprocess.SubprocessError,
            cv2.error, pymupdf.mupdf.FzErrorBase) as error:
        return skip(str(error))
