import json
import urllib.request
from json import JSONDecodeError

from config import CHICAGO_BOUNDARIES_GEOJSON, RAW_BOUNDARIES_GEOJSON, ensure_dirs


def fetch_boundaries() -> dict:
    request = urllib.request.Request(
        CHICAGO_BOUNDARIES_GEOJSON,
        headers={"User-Agent": "crime-alert-mvp/1.0"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = response.read().decode("utf-8")
    try:
        data = json.loads(payload)
    except JSONDecodeError as exc:
        start = max(exc.pos - 120, 0)
        end = min(exc.pos + 300, len(payload))
        preview = repr(payload[start:end])
        raise RuntimeError(f"Boundary endpoint did not return JSON. Preview: {preview}") from exc

    if isinstance(data, dict) and data.get("type") == "FeatureCollection":
        return data

    if isinstance(data, list):
        features = []
        for record in data:
            geometry = record.get("the_geom") or record.get("geometry")
            if not geometry:
                continue
            properties = {k: v for k, v in record.items() if k not in {"the_geom", "geometry"}}
            features.append({"type": "Feature", "geometry": geometry, "properties": properties})
        return {"type": "FeatureCollection", "features": features}

    raise RuntimeError(f"Unexpected boundary payload type: {type(data).__name__}")


def main() -> None:
    ensure_dirs()
    geojson = fetch_boundaries()
    RAW_BOUNDARIES_GEOJSON.write_text(json.dumps(geojson), encoding="utf-8")
    print(f"Saved {len(geojson.get('features', []))} community boundaries to {RAW_BOUNDARIES_GEOJSON}")


if __name__ == "__main__":
    main()
