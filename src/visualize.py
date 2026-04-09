"""
Visualization Layer
===================
Generates an interactive Leaflet map as a standalone HTML file.

Built with raw Leaflet.js (no Folium) for reliable rendering.

Features:
  - Confidence-based color coding (green/orange/red circles)
  - Rich popups with detection analysis
  - Toggleable layers by confidence level
  - Heatmap overlay
  - Satellite / Street / Dark tile layers
  - Auto-fits to detection bounds
  - Summary stats panel
"""

import json
import logging
from pathlib import Path
from typing import List

from config import MAP_OUTPUT_FILE
from utils import GeoDetection

logger = logging.getLogger(__name__)


def _detection_to_dict(det: GeoDetection, idx: int) -> dict:
    """Convert a GeoDetection to a JSON-serializable dict."""
    est_size_m2 = det.area_px * 100
    est_length_m = (det.area_px ** 0.5) * 10

    if det.confidence >= 0.7:
        color = "#2ecc71"
        level = "high"
        label = "HIGH"
    elif det.confidence >= 0.4:
        color = "#e67e22"
        level = "medium"
        label = "MEDIUM"
    else:
        color = "#e74c3c"
        level = "low"
        label = "LOW"

    return {
        "id": idx,
        "lat": round(det.latitude, 6),
        "lon": round(det.longitude, 6),
        "confidence": round(det.confidence, 3),
        "conf_pct": round(det.confidence * 100),
        "color": color,
        "level": level,
        "label": label,
        "radius": round(6 + det.confidence * 8),
        "peak_intensity": det.peak_intensity,
        "mean_intensity": round(det.mean_intensity, 1),
        "contrast_ratio": round(det.contrast_ratio, 1),
        "area_px": round(det.area_px),
        "est_size_m2": round(est_size_m2),
        "est_length_m": round(est_length_m),
        "pixel_x": det.pixel_x,
        "pixel_y": det.pixel_y,
    }


def build_map(
    geo_detections: List[GeoDetection],
    output_path: Path = MAP_OUTPUT_FILE,
) -> Path:
    """
    Build a standalone HTML map with Leaflet.js.

    Parameters
    ----------
    geo_detections : List[GeoDetection]
        Ship detections with geographic coordinates and metrics.
    output_path : Path
        Where to save the HTML map file.

    Returns
    -------
    Path
        Path to the generated HTML file.
    """
    # Convert detections to JSON
    detections_json = [
        _detection_to_dict(d, i) for i, d in enumerate(geo_detections, 1)
    ]

    # Compute stats
    n_total = len(geo_detections)
    n_high = sum(1 for d in geo_detections if d.confidence >= 0.7)
    n_med = sum(1 for d in geo_detections if 0.4 <= d.confidence < 0.7)
    n_low = sum(1 for d in geo_detections if d.confidence < 0.4)
    avg_conf = (
        sum(d.confidence for d in geo_detections) / n_total
        if n_total > 0 else 0
    )

    # Compute bounds
    if geo_detections:
        lats = [d.latitude for d in geo_detections]
        lons = [d.longitude for d in geo_detections]
        bounds = [
            [min(lats) - 0.1, min(lons) - 0.1],
            [max(lats) + 0.1, max(lons) + 0.1],
        ]
        center = [sum(lats) / len(lats), sum(lons) / len(lons)]
        logger.info(
            f"Detection bounds: lat [{min(lats):.4f}, {max(lats):.4f}] "
            f"lon [{min(lons):.4f}, {max(lons):.4f}]"
        )
    else:
        bounds = [[-60, -180], [60, 180]]
        center = [0, 0]

    html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Ship Detections - Maritime Surveillance</title>
    <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
    <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
    <script src="https://unpkg.com/leaflet.heat@0.2.0/dist/leaflet-heat.js"></script>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        html, body {{ height: 100%; }}
        #map {{ height: 100%; width: 100%; }}

        .info-panel {{
            position: fixed;
            bottom: 20px;
            left: 20px;
            background: rgba(15, 23, 42, 0.92);
            color: #e2e8f0;
            padding: 16px 20px;
            border-radius: 12px;
            font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
            font-size: 13px;
            line-height: 1.7;
            z-index: 1000;
            min-width: 200px;
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255,255,255,0.1);
        }}
        .info-panel h3 {{
            font-size: 15px;
            margin-bottom: 8px;
            color: #fff;
        }}
        .info-panel .stat {{ display: flex; justify-content: space-between; }}
        .info-panel .stat b {{ color: #fff; }}
        .info-panel .divider {{
            border-top: 1px solid rgba(255,255,255,0.15);
            margin: 8px 0;
        }}
        .dot {{ display: inline-block; width: 10px; height: 10px;
                border-radius: 50%; margin-right: 6px; }}

        .filter-panel {{
            position: fixed;
            top: 20px;
            right: 20px;
            background: rgba(15, 23, 42, 0.92);
            color: #e2e8f0;
            padding: 14px 18px;
            border-radius: 12px;
            font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
            font-size: 13px;
            z-index: 1000;
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255,255,255,0.1);
        }}
        .filter-panel label {{
            display: block;
            cursor: pointer;
            padding: 3px 0;
            user-select: none;
        }}
        .filter-panel label:hover {{ color: #fff; }}
        .filter-panel input {{ margin-right: 8px; cursor: pointer; }}

        .leaflet-popup-content-wrapper {{
            border-radius: 10px !important;
            box-shadow: 0 4px 20px rgba(0,0,0,0.3) !important;
        }}
    </style>
</head>
<body>
    <div id="map"></div>

    <div class="info-panel">
        <h3>&#x1F6F0;&#xFE0F; Detection Summary</h3>
        <div class="stat">
            <span>&#x1F6A2; Total ships</span>
            <b>{n_total}</b>
        </div>
        <div class="stat">
            <span><span class="dot" style="background:#2ecc71"></span>High conf</span>
            <b>{n_high}</b>
        </div>
        <div class="stat">
            <span><span class="dot" style="background:#e67e22"></span>Medium conf</span>
            <b>{n_med}</b>
        </div>
        <div class="stat">
            <span><span class="dot" style="background:#e74c3c"></span>Low conf</span>
            <b>{n_low}</b>
        </div>
        <div class="divider"></div>
        <div class="stat">
            <span>Avg confidence</span>
            <b>{avg_conf:.0%}</b>
        </div>
        <div style="font-size:11px; color:#94a3b8; margin-top:8px;">
            Click any marker for analysis
        </div>
    </div>

    <div class="filter-panel">
        <div style="font-weight:600; margin-bottom:8px; color:#fff;">Filters</div>
        <label>
            <input type="checkbox" id="cb-high" checked onchange="updateFilters()">
            <span class="dot" style="background:#2ecc71"></span>High ({n_high})
        </label>
        <label>
            <input type="checkbox" id="cb-medium" checked onchange="updateFilters()">
            <span class="dot" style="background:#e67e22"></span>Medium ({n_med})
        </label>
        <label>
            <input type="checkbox" id="cb-low" checked onchange="updateFilters()">
            <span class="dot" style="background:#e74c3c"></span>Low ({n_low})
        </label>
        <div class="divider"></div>
        <label>
            <input type="checkbox" id="cb-heat" onchange="toggleHeat()">
            Heatmap overlay
        </label>
    </div>

    <script>
        // Detection data
        var detections = {json.dumps(detections_json)};
        var bounds = {json.dumps(bounds)};

        // Initialize map
        var map = L.map('map', {{ zoomControl: true }});

        // Tile layers
        var osmTiles = L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{
            attribution: '&copy; OpenStreetMap contributors',
            maxZoom: 19
        }});
        var satTiles = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}', {{
            attribution: '&copy; Esri',
            maxZoom: 19
        }});
        var darkTiles = L.tileLayer('https://{{s}}.basemaps.cartocdn.com/dark_all/{{z}}/{{x}}/{{y}}{{r}}.png', {{
            attribution: '&copy; CartoDB',
            maxZoom: 19
        }});

        // Default tile layer
        satTiles.addTo(map);

        // Layer control
        L.control.layers({{
            'Satellite': satTiles,
            'Street': osmTiles,
            'Dark': darkTiles
        }}, {{}}, {{ position: 'topleft' }}).addTo(map);

        // Fit map to detection bounds
        map.fitBounds(bounds);

        // Create markers
        var markers = [];
        var heatData = [];

        detections.forEach(function(d) {{
            var popupHtml = '<div style="font-family:Segoe UI,system-ui,sans-serif;font-size:12px;min-width:250px;line-height:1.6">'
                + '<div style="font-size:15px;font-weight:700;margin-bottom:8px;border-bottom:2px solid #e0e0e0;padding-bottom:6px">'
                + '&#x1F6A2; Detection #' + d.id + '</div>'
                + '<div style="margin-bottom:10px">'
                + '<b>Confidence:</b> ' + d.conf_pct + '%'
                + ' <span style="color:' + d.color + ';font-weight:bold">(' + d.label + ')</span>'
                + '<div style="background:#e0e0e0;border-radius:4px;height:8px;margin-top:4px;overflow:hidden">'
                + '<div style="background:' + d.color + ';width:' + d.conf_pct + '%;height:100%;border-radius:4px"></div>'
                + '</div></div>'
                + '<div style="background:#f5f5f5;padding:8px;border-radius:6px;margin-bottom:8px">'
                + '<div style="font-weight:600;margin-bottom:4px">&#x1F4CA; Why detected:</div>'
                + '<div>Peak brightness: <b>' + d.peak_intensity + '</b>/255</div>'
                + '<div>Mean brightness: <b>' + d.mean_intensity + '</b>/255</div>'
                + '<div>Contrast vs background: <b>' + d.contrast_ratio + '&times;</b></div>'
                + '<div>Ship area: <b>' + d.area_px + '</b> px (~' + d.est_size_m2.toLocaleString() + ' m&sup2;)</div>'
                + '<div>Est. length: <b>~' + d.est_length_m + 'm</b></div>'
                + '</div>'
                + '<div style="font-size:11px;color:#666">'
                + '&#x1F4CD; ' + d.lat + '&deg;, ' + d.lon + '&deg;<br>'
                + '&#x1F5BC;&#xFE0F; Pixel: (' + d.pixel_x + ', ' + d.pixel_y + ')'
                + '</div></div>';

            var circle = L.circleMarker([d.lat, d.lon], {{
                radius: d.radius,
                color: d.color,
                fillColor: d.color,
                fillOpacity: 0.8,
                weight: 2,
                opacity: 1
            }}).bindPopup(popupHtml, {{ maxWidth: 300 }})
              .bindTooltip('Ship #' + d.id + ' | ' + d.conf_pct + '% | ' + d.contrast_ratio + '&times;',
                           {{ direction: 'top', offset: [0, -8] }});

            circle._detLevel = d.level;
            markers.push(circle);
            circle.addTo(map);

            heatData.push([d.lat, d.lon, d.confidence]);
        }});

        // Heatmap layer (off by default)
        var heatLayer = L.heatLayer(heatData, {{
            radius: 20,
            blur: 25,
            minOpacity: 0.3,
            gradient: {{ 0.2: '#3b82f6', 0.5: '#eab308', 0.8: '#ef4444', 1.0: '#dc2626' }}
        }});

        // Filter functions
        function updateFilters() {{
            var showHigh = document.getElementById('cb-high').checked;
            var showMed = document.getElementById('cb-medium').checked;
            var showLow = document.getElementById('cb-low').checked;

            markers.forEach(function(m) {{
                var show = (m._detLevel === 'high' && showHigh)
                        || (m._detLevel === 'medium' && showMed)
                        || (m._detLevel === 'low' && showLow);
                if (show) {{
                    if (!map.hasLayer(m)) map.addLayer(m);
                }} else {{
                    if (map.hasLayer(m)) map.removeLayer(m);
                }}
            }});
        }}

        function toggleHeat() {{
            if (document.getElementById('cb-heat').checked) {{
                heatLayer.addTo(map);
            }} else {{
                map.removeLayer(heatLayer);
            }}
        }}

        console.log('Ship detections loaded:', detections.length);
        console.log('Bounds:', bounds);
        console.log('First detection:', detections[0]);
    </script>
</body>
</html>"""

    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

    logger.info(f"Map saved: {output_path} ({n_total} detections)")
    return output_path