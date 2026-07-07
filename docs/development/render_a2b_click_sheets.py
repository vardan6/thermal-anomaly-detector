#!/usr/bin/env python3
"""Render static HITL click sheets for the A2B correspondence pack."""

from __future__ import annotations

import argparse
import html
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PACK = ROOT / "docs/development/a2b-panel-face-correspondence-pack.json"
DEFAULT_OUT_DIR = ROOT / "docs/development/a2b-click-sheets"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Render static HTML reviewer click sheets for A2B HITL correspondence slots."
    )
    parser.add_argument("--pack", type=Path, default=DEFAULT_PACK, help=f"Pack JSON path. Default: {DEFAULT_PACK}")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Directory for generated HTML. Default: {DEFAULT_OUT_DIR}",
    )
    args = parser.parse_args()

    pack_path = args.pack.resolve()
    out_dir = args.out_dir.resolve()
    pack = json.loads(pack_path.read_text(encoding="utf-8"))
    frames = pack.get("frames", [])
    if not isinstance(frames, list):
        raise ValueError("Pack field 'frames' must be a list")

    out_dir.mkdir(parents=True, exist_ok=True)
    frame_pages = []
    for index, frame in enumerate(frames, start=1):
        filename = f"{index:02d}-{slugify(str(frame.get('frame_id', f'frame-{index}')))}.html"
        output_path = out_dir / filename
        output_path.write_text(render_frame_page(pack, frame, index, len(frames), out_dir), encoding="utf-8")
        frame_pages.append((frame, filename))

    index_path = out_dir / "index.html"
    index_path.write_text(render_index(pack, pack_path, frame_pages), encoding="utf-8")
    print(f"Rendered {len(frame_pages)} frame click sheets and index to {out_dir}")
    return 0


def render_index(pack: dict[str, Any], pack_path: Path, frame_pages: list[tuple[dict[str, Any], str]]) -> str:
    rows = []
    for frame, filename in frame_pages:
        slots = frame.get("correspondence_slots", [])
        missing = sum(1 for slot in slots if slot.get("status") == "missing_hitl_click")
        rows.append(
            "<tr>"
            f"<td><a href=\"{escape_attr(filename)}\">{escape(frame.get('frame_id', filename))}</a></td>"
            f"<td>{escape(frame.get('rgb_path', ''))}</td>"
            f"<td>{escape(frame.get('thermal_path', ''))}</td>"
            f"<td>{len(slots)}</td>"
            f"<td>{missing}</td>"
            "</tr>"
        )

    return document(
        title="A2B HITL click sheets",
        body=f"""
<main>
  <h1>A2B HITL click sheets</h1>
  <p>Pack: <code>{escape(str(pack_path))}</code></p>
  <p>Status: <code>{escape(pack.get("status", ""))}</code></p>
  <table>
    <thead>
      <tr><th>Frame</th><th>RGB image</th><th>Thermal image</th><th>Slots</th><th>Missing</th></tr>
    </thead>
    <tbody>
      {''.join(rows)}
    </tbody>
  </table>
</main>
""",
    )


def render_frame_page(
    pack: dict[str, Any],
    frame: dict[str, Any],
    frame_number: int,
    frame_count: int,
    out_dir: Path,
) -> str:
    slots = frame.get("correspondence_slots", [])
    if not isinstance(slots, list):
        raise ValueError(f"Frame {frame.get('frame_id', frame_number)!r} has non-list correspondence_slots")

    rgb_path = ROOT / frame.get("rgb_path", "")
    thermal_path = ROOT / frame.get("thermal_path", "")
    rgb_rel = rel_url(rgb_path, out_dir)
    thermal_rel = rel_url(thermal_path, out_dir)
    geometry = pack.get("image_geometry_px", {})
    rgb_geometry = geometry.get("rgb", {})
    thermal_geometry = geometry.get("thermal", {})
    frame_slug = slugify(str(frame.get("frame_id", f"frame-{frame_number}")))
    completed_download_filename = f"a2b-completed-clicks-{frame_slug}.json"

    return document(
        title=f"A2B click sheet {frame_number}: {frame.get('frame_id', '')}",
        body=f"""
<main>
  <nav><a href="index.html">Index</a></nav>
  <h1>{escape(frame.get('frame_id', f'Frame {frame_number}'))}</h1>
  <section class="meta">
    <div><strong>Frame</strong> {frame_number} / {frame_count}</div>
    <div><strong>RGB timestamp</strong> <code>{escape(frame.get('rgb_timestamp_from_filename', ''))}</code></div>
    <div><strong>Thermal timestamp</strong> <code>{escape(frame.get('thermal_timestamp_from_filename', ''))}</code></div>
    <div><strong>Pack geometry</strong> RGB {escape(dim_text(rgb_geometry))}; thermal {escape(dim_text(thermal_geometry))}</div>
  </section>
  <section class="workspace">
    <section class="images" aria-label="Click images">
      {image_panel("rgb", "RGB", rgb_rel, frame.get("rgb_path", ""))}
      {image_panel("thermal", "Thermal", thermal_rel, frame.get("thermal_path", ""))}
    </section>
    <aside class="review">
      <h2>Slots</h2>
      <p class="hint">Select a slot, click RGB and thermal pixels. Copy one fragment or export all completed clicks for this frame.</p>
      <div id="slots">
        {render_slot_groups(slots)}
      </div>
      <h2>Selected fragment</h2>
      <pre id="fragment" aria-live="polite"></pre>
      <button id="copy" type="button">Copy JSON fragment</button>
      <span id="copy-status" role="status"></span>
      <h2>Completed clicks export</h2>
      <p class="hint">Includes only slots with both RGB and thermal coordinates.</p>
      <textarea id="completed-export" aria-label="Completed click records" readonly></textarea>
      <button id="copy-completed" type="button">Copy completed clicks</button>
      <button id="download-completed" type="button">Download completed clicks</button>
      <span id="completed-count" role="status"></span>
    </aside>
  </section>
</main>
<script id="slot-data" type="application/json">{json_for_script(slots)}</script>
<script>
const frameId = {json.dumps(frame.get("frame_id", ""))};
const completedDownloadFilename = {json.dumps(completed_download_filename)};
const slots = JSON.parse(document.getElementById("slot-data").textContent);
const state = new Map(slots.map((slot) => [slot.slot_id, {{
  slot_id: slot.slot_id,
  depth_band: slot.depth_band,
  side: slot.side,
  feature_kind: slot.feature_kind,
  rgb_xy_px: slot.rgb_xy_px,
  thermal_xy_px: slot.thermal_xy_px
}}]));

function selectedSlotId() {{
  const checked = document.querySelector('input[name="slot"]:checked');
  return checked ? checked.value : null;
}}

function setSelected(slotId) {{
  const input = document.querySelector(`input[name="slot"][value="${{CSS.escape(slotId)}}"]`);
  if (input) input.checked = true;
  renderFragment();
}}

function imageClick(event) {{
  const slotId = selectedSlotId();
  if (!slotId) return;
  const image = event.currentTarget;
  const rect = image.getBoundingClientRect();
  const x = Math.max(0, Math.min(image.naturalWidth - 1, Math.round((event.clientX - rect.left) * image.naturalWidth / rect.width)));
  const y = Math.max(0, Math.min(image.naturalHeight - 1, Math.round((event.clientY - rect.top) * image.naturalHeight / rect.height)));
  const slot = state.get(slotId);
  slot[`${{image.dataset.kind}}_xy_px`] = [x, y];
  document.querySelector(`[data-coord="${{slotId}}-${{image.dataset.kind}}"]`).textContent = `[${{x}}, ${{y}}]`;
  renderFragment();
  renderCompletedExport();
}}

function fragmentFor(slotId) {{
  if (!slotId) return {{}};
  const slot = state.get(slotId);
  return {{
    frame_id: frameId,
    slot_id: slot.slot_id,
    depth_band: slot.depth_band,
    side: slot.side,
    feature_kind: slot.feature_kind,
    rgb_xy_px: slot.rgb_xy_px,
    thermal_xy_px: slot.thermal_xy_px
  }};
}}

function hasCoordinatePair(value) {{
  return Array.isArray(value)
    && value.length === 2
    && Number.isInteger(value[0])
    && Number.isInteger(value[1]);
}}

function completedRecords() {{
  return Array.from(state.values())
    .filter((slot) => hasCoordinatePair(slot.rgb_xy_px) && hasCoordinatePair(slot.thermal_xy_px))
    .map((slot) => ({{
      frame_id: frameId,
      slot_id: slot.slot_id,
      rgb_xy_px: slot.rgb_xy_px,
      thermal_xy_px: slot.thermal_xy_px
    }}));
}}

function renderFragment() {{
  const slotId = selectedSlotId();
  document.getElementById("fragment").textContent = JSON.stringify(fragmentFor(slotId), null, 2);
}}

function renderCompletedExport() {{
  const records = completedRecords();
  document.getElementById("completed-export").value = JSON.stringify(records, null, 2);
  document.getElementById("completed-count").textContent = `${{records.length}} completed`;
}}

document.querySelectorAll(".click-image").forEach((image) => image.addEventListener("click", imageClick));
document.querySelectorAll('input[name="slot"]').forEach((input) => input.addEventListener("change", renderFragment));
document.getElementById("copy").addEventListener("click", async () => {{
  const text = document.getElementById("fragment").textContent;
  try {{
    await navigator.clipboard.writeText(text);
    document.getElementById("copy-status").textContent = "Copied";
  }} catch (error) {{
    document.getElementById("copy-status").textContent = "Select the fragment and copy manually";
  }}
}});
document.getElementById("copy-completed").addEventListener("click", async () => {{
  const text = document.getElementById("completed-export").value;
  try {{
    await navigator.clipboard.writeText(text);
    document.getElementById("completed-count").textContent = `${{completedRecords().length}} completed; copied`;
  }} catch (error) {{
    document.getElementById("completed-count").textContent = "Select the export and copy manually";
  }}
}});
document.getElementById("download-completed").addEventListener("click", () => {{
  const text = document.getElementById("completed-export").value;
  const blob = new Blob([text], {{ type: "application/json" }});
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = completedDownloadFilename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
  document.getElementById("completed-count").textContent = `${{completedRecords().length}} completed; downloaded`;
}});

if (slots.length) setSelected(slots[0].slot_id);
renderCompletedExport();
</script>
""",
    )


def image_panel(kind: str, label: str, src: str, source_path: str) -> str:
    return f"""
<figure class="image-panel">
  <figcaption>{escape(label)} <code>{escape(source_path)}</code></figcaption>
  <img class="click-image" data-kind="{escape_attr(kind)}" src="{escape_attr(src)}" alt="{escape_attr(label)} frame">
</figure>
"""


def render_slot_groups(slots: list[dict[str, Any]]) -> str:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for slot in slots:
        key = (
            str(slot.get("depth_band", "unknown")),
            str(slot.get("side", "unknown")),
            str(slot.get("status", "unknown")),
        )
        grouped[key].append(slot)

    groups = []
    for key in sorted(grouped):
        depth_band, side, status = key
        items = []
        for slot in grouped[key]:
            slot_id = str(slot.get("slot_id", ""))
            items.append(
                f"""
<label class="slot">
  <input type="radio" name="slot" value="{escape_attr(slot_id)}">
  <span class="slot-id">{escape(slot_id)}</span>
  <span>RGB <code data-coord="{escape_attr(slot_id)}-rgb">{coord_text(slot.get("rgb_xy_px"))}</code></span>
  <span>Thermal <code data-coord="{escape_attr(slot_id)}-thermal">{coord_text(slot.get("thermal_xy_px"))}</code></span>
</label>
"""
            )
        groups.append(
            f"""
<section class="slot-group">
  <h3>{escape(depth_band)} / {escape(side)} / {escape(status)}</h3>
  {''.join(items)}
</section>
"""
        )
    return "".join(groups)


def document(title: str, body: str) -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{escape(title)}</title>
  <style>
    :root {{ color-scheme: light; font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
    body {{ margin: 0; background: #f7f7f4; color: #202124; }}
    main {{ max-width: 1800px; margin: 0 auto; padding: 24px; }}
    h1 {{ margin: 0 0 16px; font-size: 28px; }}
    h2 {{ margin: 18px 0 8px; font-size: 18px; }}
    h3 {{ margin: 12px 0 6px; font-size: 14px; }}
    a {{ color: #1558c0; }}
    code, pre {{ font-family: ui-monospace, SFMono-Regular, Consolas, "Liberation Mono", monospace; }}
    table {{ width: 100%; border-collapse: collapse; background: #fff; }}
    th, td {{ border: 1px solid #d8d8d0; padding: 8px; text-align: left; vertical-align: top; }}
    th {{ background: #ecece4; }}
    .meta {{ display: flex; flex-wrap: wrap; gap: 10px 18px; margin-bottom: 18px; font-size: 14px; }}
    .workspace {{ display: grid; grid-template-columns: minmax(0, 1fr) 420px; gap: 20px; align-items: start; }}
    .images {{ display: grid; grid-template-columns: repeat(2, minmax(280px, 1fr)); gap: 16px; }}
    .image-panel {{ margin: 0; background: #fff; border: 1px solid #d8d8d0; }}
    .image-panel figcaption {{ padding: 8px 10px; font-size: 13px; border-bottom: 1px solid #d8d8d0; overflow-wrap: anywhere; }}
    .click-image {{ display: block; width: 100%; height: auto; cursor: crosshair; }}
    .review {{ position: sticky; top: 0; background: #fff; border: 1px solid #d8d8d0; padding: 14px; max-height: calc(100vh - 28px); overflow: auto; }}
    .hint {{ margin: 0 0 10px; font-size: 13px; color: #555; }}
    .slot-group {{ border-top: 1px solid #e5e5dd; padding-top: 4px; }}
    .slot {{ display: grid; grid-template-columns: 22px minmax(120px, 1fr); gap: 4px 8px; align-items: start; padding: 7px 0; font-size: 13px; }}
    .slot span:not(.slot-id) {{ grid-column: 2; color: #555; }}
    .slot-id {{ font-weight: 650; overflow-wrap: anywhere; }}
    pre {{ min-height: 160px; padding: 10px; background: #f4f4ef; border: 1px solid #d8d8d0; white-space: pre-wrap; overflow-wrap: anywhere; }}
    textarea {{ box-sizing: border-box; width: 100%; min-height: 190px; padding: 10px; background: #f4f4ef; border: 1px solid #d8d8d0; font: 12px ui-monospace, SFMono-Regular, Consolas, "Liberation Mono", monospace; resize: vertical; }}
    button {{ padding: 8px 12px; border: 1px solid #8c8c84; background: #fff; cursor: pointer; }}
    #copy-status, #completed-count {{ margin-left: 10px; font-size: 13px; color: #555; }}
    @media (max-width: 1100px) {{
      .workspace {{ grid-template-columns: 1fr; }}
      .review {{ position: static; max-height: none; }}
    }}
    @media (max-width: 760px) {{
      main {{ padding: 14px; }}
      .images {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
{body}
</body>
</html>
"""


def dim_text(geometry: dict[str, Any]) -> str:
    width = geometry.get("width", "?")
    height = geometry.get("height", "?")
    return f"{width}x{height}"


def coord_text(value: Any) -> str:
    if not isinstance(value, list) or len(value) != 2:
        return "null"
    return f"[{value[0]}, {value[1]}]"


def rel_url(path: Path, out_dir: Path) -> str:
    return Path(os.path.relpath(path, out_dir)).as_posix()


def slugify(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-")
    return slug or "frame"


def json_for_script(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False).replace("</", "<\\/")


def escape(value: Any) -> str:
    return html.escape(str(value), quote=False)


def escape_attr(value: Any) -> str:
    return html.escape(str(value), quote=True)


if __name__ == "__main__":
    raise SystemExit(main())
