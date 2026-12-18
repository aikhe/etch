/** All fields are optional; `undefined` and `null` use the engine defaults. */
export interface TraceOptions {
  preset?: Preset | null;
  /** Cell size in source pixels for `pixel` (`>= 1`). Omitted detects the grid automatically. */
  pixelSize?: number | null;
  detail?: "low" | "normal" | "high" | "ultra" | null;
  /** Maximum color count `2..=256`, or an exact palette of 1..=256 hex strings. */
  colors?: number | string[] | null;
  /** Curve smoothing, `0` (sharp) to `1` (smooth). */
  smooth?: number | null;
  background?: "fill" | "remove" | "keep" | null;
  layout?: "stacked" | "cutouts" | null;
  /** Seam treatment in stacked layout: `tuck` (default), `stroke`, or `none`. */
  seam?: "tuck" | "stroke" | "none" | null;
  /** Solid fills only; overrides `gradients` and `strokes`. */
  flat?: boolean | null;
  /** Defaults to on for the `shaded` and `photo` presets. */
  gradients?: boolean | null;
  /** Centerline strokes for thin ink (stacked layout only). Defaults to on for `lineart`. */
  strokes?: boolean | null;
  /** Crop the SVG viewBox to the drawn shapes. */
  trim?: boolean | null;
  maxPaths?: number | null;
  /** SVG decimal places, `0..=4`. */
  precision?: number | null;
  /** Multiplies SVG output coordinates. Exclusive with `width`. */
  scale?: number | null;
  /** Target SVG width in pixels. Exclusive with `scale`. */
  width?: number | null;
  /** Compact SVG markup. */
  minify?: boolean | null;
}

export type Preset = "auto" | "icon" | "lineart" | "cel" | "shaded" | "photo" | "pixel";

export interface TraceStats {
  /** The preset used, with `auto` resolved. */
  preset: Exclude<Preset, "auto">;
  workWidth: number;
  workHeight: number;
  colors: number;
  regions: number;
  chains: number;
  paths: number;
  cubics: number;
  lines: number;
  gradients: number;
}

export interface TraceSvgResult {
  svg: string;
  stats: TraceStats;
}

export interface TraceSceneResult extends TraceSvgResult {
  /** `#rrggbb` colors of the traced regions. */
  palette: string[];
  scene: Scene;
}

export type Point = [number, number];

/**
 * The drawing in paint order, in source image pixels. The `trim`, `scale`, `width`, `precision`
 * and `minify` options shape the SVG text only (except with `preset: "pixel"`, where
 * `precision: 0` also omits half-pixel tucks and seam strokes from `scene`).
 */
export interface Scene {
  width: number;
  height: number;
  /** Paint of the full-canvas backdrop. */
  background: Paint | null;
  gradients: Gradient[];
  layers: Layer[];
}

export type Paint =
  | { kind: "solid"; color: string; opacity?: number }
  /** `index` points into `Scene.gradients`. */
  | { kind: "gradient"; index: number };

export interface Stop {
  offset: number;
  color: string;
}

export type Gradient =
  | { kind: "linear"; from: Point; to: Point; stops: Stop[] }
  /**
   * The unit circle maps to the ellipse `center + u * axes[0] + v * axes[1]`. `focus`, where
   * offset 0 sits, is in those unit circle coordinates (SVG `fx`/`fy`); absent means the center.
   */
  | { kind: "radial"; center: Point; axes: [Point, Point]; focus?: Point; stops: Stop[] };

export interface Layer {
  paint: Paint;
  items: Item[];
}

/**
 * One shape. With `stroke: null` the subpaths are closed fills; otherwise they are open paths
 * stroked at that width with round caps and joins. `prim` is the exact shape the outline in
 * `subpaths` approximates.
 */
export interface Item {
  evenodd: boolean;
  stroke: number | null;
  prim: Primitive | null;
  subpaths: Subpath[];
}

export type Primitive =
  | { kind: "ellipse"; center: Point; radius: Point }
  /** `r` is the corner radius. */
  | { kind: "rect"; min: Point; max: Point; r: number };

export interface Subpath {
  start: Point;
  segs: Segment[];
}

export type Segment =
  | { kind: "line"; to: Point }
  | { kind: "cubic"; c1: Point; c2: Point; to: Point };
