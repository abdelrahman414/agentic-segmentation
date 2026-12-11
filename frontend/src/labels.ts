// Pure helpers for label images (0 = background, 1..N = objects). Unit-tested in labels.test.ts.

export function decodeLabels(b64: string, width: number, height: number): Uint16Array {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  if (bytes.length !== width * height * 2) throw new Error("label size does not match image size");
  // backend sends little-endian uint16; read explicitly so it works on any platform
  const view = new DataView(bytes.buffer);
  const out = new Uint16Array(width * height);
  for (let i = 0; i < out.length; i++) out[i] = view.getUint16(i * 2, true);
  return out;
}

/** Stable, well-separated colour per label id (golden-angle hue steps). */
export function colorFor(id: number): [number, number, number] {
  const h = (id * 137.508) % 360;
  const s = 0.75, l = 0.55;
  const k = (n: number) => (n + h / 30) % 12;
  const a = s * Math.min(l, 1 - l);
  const f = (n: number) => l - a * Math.max(-1, Math.min(k(n) - 3, Math.min(9 - k(n), 1)));
  return [Math.round(f(0) * 255), Math.round(f(8) * 255), Math.round(f(4) * 255)];
}

/** RGBA overlay: filled objects at `alpha`, removed objects hidden, outlines opaque. */
export function buildOverlay(
  labels: Uint16Array, width: number, height: number, removed: Set<number>, alpha = 0.4,
): Uint8ClampedArray {
  const px = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      const id = labels[i];
      if (id === 0 || removed.has(id)) continue;
      const edge =
        x === 0 || y === 0 || x === width - 1 || y === height - 1 ||
        labels[i - 1] !== id || labels[i + 1] !== id || labels[i - width] !== id || labels[i + width] !== id;
      const [r, g, b] = colorFor(id);
      px.set([r, g, b, Math.round((edge ? 1 : alpha) * 255)], i * 4);
    }
  }
  return px;
}

export interface ObjectRow {
  id: number;
  area_px: number;
  centroid_x: number;
  centroid_y: number;
}

/** Per-object measurements for export, skipping objects the user removed. */
export function measure(labels: Uint16Array, width: number, removed: Set<number>): ObjectRow[] {
  const acc = new Map<number, { n: number; sx: number; sy: number }>();
  for (let i = 0; i < labels.length; i++) {
    const id = labels[i];
    if (id === 0 || removed.has(id)) continue;
    const a = acc.get(id) ?? { n: 0, sx: 0, sy: 0 };
    a.n++; a.sx += i % width; a.sy += Math.floor(i / width);
    acc.set(id, a);
  }
  return [...acc.entries()]
    .sort(([a], [b]) => a - b)
    .map(([id, a]) => ({
      id, area_px: a.n,
      centroid_x: +(a.sx / a.n).toFixed(1), centroid_y: +(a.sy / a.n).toFixed(1),
    }));
}
