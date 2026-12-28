from __future__ import annotations
import argparse
import numpy as np
from shapely.geometry import LineString, MultiLineString
from roadseg.geometry import to_wkt_multilinestring, parse_wkt_geometry
from roadseg.targets import build_targets
from roadseg.postprocess import skeleton_to_multilinestring


def main():
    parser = argparse.ArgumentParser(description="Synthetic WKT/raster/line extraction sanity tests.")
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--mpp", type=float, default=0.5)
    args = parser.parse_args()
    h, w = args.height, args.width
    cases = {
        "horizontal": LineString([(20, 40), (220, 40)]),
        "vertical": LineString([(50, 20), (50, 220)]),
        "diagonal": LineString([(15, 15), (230, 230)]),
        "boundary": LineString([(0, 128), (255, 128)]),
        "junction": MultiLineString([[(20, 128), (235, 128)], [(128, 20), (128, 235)]]),
    }
    for name, geom in cases.items():
        wkt_text = to_wkt_multilinestring(geom)
        parsed = parse_wkt_geometry(wkt_text)
        targets = build_targets(parsed, h, w, args.mpp)
        assert targets["centerline"].shape == (h, w)
        assert targets["centerline"].sum() > 0
        assert targets["heatmap"].max() <= 1.0 + 1e-6
        print(f"{name:10s} pixels={int(targets['centerline'].sum()):5d} "
              f"orientation_valid={int(targets['orientation_mask'].sum()):5d} WKT={wkt_text[:90]}")
    empty = parse_wkt_geometry("MULTILINESTRING EMPTY")
    empty_targets = build_targets(empty, h, w, args.mpp)
    assert empty_targets["centerline"].sum() == 0
    assert np.all(empty_targets["heatmap"] == 0)
    print("Empty geometry: PASS")
    print("Synthetic checks passed. This does not verify real Train.csv coordinate semantics; overlay real samples.")

if __name__ == "__main__":
    main()
