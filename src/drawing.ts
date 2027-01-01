import { Mat, cast, check, components, integer, requireImage, round, type Point, type Scalar } from "./mat.js"

export const FILLED = -1
export type Path = readonly Point[]

function point(p: Point) {
  check(
    Number.isFinite(p.x) && Number.isFinite(p.y) && Math.max(Math.abs(p.x), Math.abs(p.y)) <= 0x7fffffff,
    "Expected finite pixel coordinates",
  )
  return { x: round(p.x), y: round(p.y) }
}
function painter(img: Mat, color: Scalar) {
  requireImage(img)
  const n = img.channels(),
    values = components(color, n).map((v) => cast(v, img.depth()))
  return (x: number, y: number) => {
    if (x < 0 || y < 0 || x >= img.cols || y >= img.rows) return
    const i = (y * img.cols + x) * n
    for (let c = 0; c < n; c++) img.data[i + c] = values[c]
  }
}

export function line(img: Mat, pt1: Point, pt2: Point, color: Scalar, thickness = 1) {
  integer(thickness, "thickness", 1, 32767)
  const paint = painter(img, color)
  let a = point(pt1),
    b = point(pt2)
  if (a.x > b.x) [a, b] = [b, a]
  const dx = b.x - a.x,
    dy = Math.abs(b.y - a.y),
    sign = b.y >= a.y ? 1 : -1
  if (thickness === 1) {
    const steep = dy > dx,
      len = steep ? dy : dx,
      minor = steep ? dx : dy
    const start = steep ? (sign > 0 ? -a.y : a.y - img.rows + 1) : -a.x
    const end = steep ? (sign > 0 ? img.rows - 1 - a.y : a.y) : img.cols - 1 - a.x
    for (let t = Math.max(0, start); t <= Math.min(len, end); t++) {
      const v = len ? Math.floor((2 * t * minor + len - 1) / (2 * len)) : 0
      paint(a.x + (steep ? v : t), a.y + sign * (steep ? t : v))
    }
  } else {
    const r = Math.ceil(thickness / 2),
      den = dx * dx + dy * dy
    const top = Math.max(0, Math.min(a.y, b.y) - r),
      bottom = Math.min(img.rows - 1, Math.max(a.y, b.y) + r)
    for (let y = top; y <= bottom; y++)
      for (let x = Math.max(0, a.x - r); x <= Math.min(img.cols - 1, b.x + r); x++) {
        const t = den ? Math.max(0, Math.min(1, ((x - a.x) * dx + (y - a.y) * sign * dy) / den)) : 0
        if ((x - a.x - t * dx) ** 2 + (y - a.y - t * sign * dy) ** 2 <= r * r) paint(x, y)
      }
  }
  return img
}
export function rectangle(img: Mat, pt1: Point, pt2: Point, color: Scalar, thickness = 1) {
  const a = point(pt1),
    b = point(pt2)
  if (thickness === FILLED) {
    const paint = painter(img, color)
    const x0 = Math.max(0, Math.min(a.x, b.x)),
      x1 = Math.min(img.cols - 1, Math.max(a.x, b.x))
    const y0 = Math.max(0, Math.min(a.y, b.y)),
      y1 = Math.min(img.rows - 1, Math.max(a.y, b.y))
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) paint(x, y)
    return img
  }
  return polylines(img, [[a, { x: a.x, y: b.y }, b, { x: b.x, y: a.y }]], true, color, thickness)
}
export function circle(img: Mat, center: Point, radius: number, color: Scalar, thickness = 1) {
  const paint = painter(img, color),
    p = point(center)
  integer(radius, "radius", 0, 0x7fffffff)
  if (thickness !== FILLED) integer(thickness, "thickness", 1, 32767)
  const pad = thickness > 1 ? Math.ceil(thickness / 2) : 0,
    outer = radius + pad
  const inner = thickness === FILLED ? 0 : Math.max(0, radius - pad)
  for (let y = Math.max(0, p.y - outer); y <= Math.min(img.rows - 1, p.y + outer); y++) {
    const dy = Math.abs(y - p.y),
      half = Math.floor(Math.sqrt(outer ** 2 - dy ** 2))
    for (let x = Math.max(0, p.x - half); x <= Math.min(img.cols - 1, p.x + half); x++) {
      const dx = Math.abs(x - p.x)
      if (thickness === 1) {
        if (dx === half || dy === Math.floor(Math.sqrt(radius ** 2 - dx ** 2))) paint(x, y)
      } else if (dx * dx + dy * dy >= inner * inner) paint(x, y)
    }
  }
  return img
}
export function polylines(img: Mat, paths: readonly Path[], closed: boolean, color: Scalar, thickness = 1) {
  for (const path of paths) {
    for (let j = 1; j < path.length; j++) line(img, path[j - 1], path[j], color, thickness)
    if (closed && path.length) line(img, path[path.length - 1], path[0], color, thickness)
  }
  return img
}
export function fillPoly(img: Mat, paths: readonly Path[], color: Scalar) {
  const paint = painter(img, color),
    polygons = paths.map((path) => path.map(point))
  // Pair scan-line crossings across all paths so nested contours leave holes.
  for (let y = 0; y < img.rows; y++) {
    const crossings: number[] = []
    for (const poly of polygons)
      for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
        const a = poly[j],
          b = poly[i]
        if (a.y > y !== b.y > y) crossings.push(a.x + ((y - a.y) * (b.x - a.x)) / (b.y - a.y))
      }
    crossings.sort((a, b) => a - b)
    for (let k = 0; k < crossings.length; k += 2) {
      for (let x = Math.max(0, Math.ceil(crossings[k])); x <= Math.min(img.cols - 1, crossings[k + 1]); x++)
        paint(x, y)
    }
  }
  return polylines(img, polygons, true, color)
}
export function drawContours(
  img: Mat,
  contours: readonly Path[],
  contourIdx: number,
  color: Scalar,
  thickness = 1,
) {
  integer(contourIdx, "contourIdx", -1, contours.length - 1)
  const paths = contourIdx < 0 ? contours : [contours[contourIdx]]
  return thickness === FILLED ? fillPoly(img, paths, color) : polylines(img, paths, true, color, thickness)
}
