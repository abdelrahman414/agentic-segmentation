import { describe, expect, it } from "vitest";
import { buildOverlay, colorFor, decodeLabels, measure } from "./labels";

// 3x2 image:  1 1 0
//             0 2 2
const raw = new Uint16Array([1, 1, 0, 0, 2, 2]);
const b64 = btoa(String.fromCharCode(...new Uint8Array(raw.buffer)));

describe("labels", () => {
  it("decodes little-endian uint16", () => {
    expect([...decodeLabels(b64, 3, 2)]).toEqual([1, 1, 0, 0, 2, 2]);
  });

  it("rejects a size mismatch", () => {
    expect(() => decodeLabels(b64, 4, 2)).toThrow();
  });

  it("gives different colours to neighbouring ids", () => {
    expect(colorFor(1)).not.toEqual(colorFor(2));
  });

  it("hides removed objects in the overlay", () => {
    const px = buildOverlay(raw, 3, 2, new Set([2]));
    expect(px[0 * 4 + 3]).toBeGreaterThan(0); // object 1 visible
    expect(px[4 * 4 + 3]).toBe(0);           // object 2 removed
    expect(px[2 * 4 + 3]).toBe(0);           // background
  });

  it("measures area and centroid, skipping removed objects", () => {
    expect(measure(raw, 3, new Set())).toEqual([
      { id: 1, area_px: 2, centroid_x: 0.5, centroid_y: 0 },
      { id: 2, area_px: 2, centroid_x: 1.5, centroid_y: 1 },
    ]);
    expect(measure(raw, 3, new Set([1])).map((r) => r.id)).toEqual([2]);
  });
});
