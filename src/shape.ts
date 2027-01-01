import { Mat, check, requireImage, type Point, type Rect } from "./mat.js"

export type Curve = readonly Point[]
const cross = (a: Point, b: Point, c: Point) => (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
const distance2 = (a: Point, b: Point) => (a.x - b.x) ** 2 + (a.y - b.y) ** 2

export function boundingRect(points: Curve | Mat): Rect {
  let x = Infinity,
    y = Infinity,
    right = -Infinity,
    bottom = -Infinity
  function include(px: number, py: number) {
    x = Math.min(x, px)
    y = Math.min(y, py)
    right = Math.max(right, px)
    bottom = Math.max(bottom, py)
  }
  if (points instanceof Mat) {
    requireImage(points, 1)
    for (let i = 0; i < points.total(); i++) {
      if (points.data[i] !== 0) include(i % points.cols, Math.floor(i / points.cols))
    }
  } else {
    for (const p of points) include(Math.floor(p.x), Math.floor(p.y))
  }
  if (x === Infinity) return { x: 0, y: 0, width: 0, height: 0 }
  return { x, y, width: right - x + 1, height: bottom - y + 1 }
}
export function contourArea(contour: Curve, oriented = false) {
  let twice = 0
  for (let i = 0, j = contour.length - 1; i < contour.length; j = i++)
    twice += contour[j].x * contour[i].y - contour[i].x * contour[j].y
  return (oriented ? twice : Math.abs(twice)) / 2
}
export function arcLength(curve: Curve, closed: boolean) {
  let length = 0
  for (let i = closed ? 0 : 1; i < curve.length; i++)
    length += Math.sqrt(distance2(curve[i], curve[(i + curve.length - 1) % curve.length]))
  return length
}
export function convexHull(points: Curve, clockwise = false) {
  const sorted = Array.from(points).sort((a, b) => a.x - b.x || a.y - b.y)
  const unique = sorted.filter((p, i) => !i || distance2(p, sorted[i - 1]) !== 0)
  if (unique.length <= 1) return unique
  function chain(path: Curve) {
    const result: Point[] = []
    for (const p of path) {
      while (result.length >= 2 && cross(result[result.length - 2], result[result.length - 1], p) <= 0)
        result.pop()
      result.push(p)
    }
    result.pop()
    return result
  }
  const hull = chain(unique).concat(chain(unique.reverse()))
  return clockwise ? hull.reverse() : hull
}

function segmentDistance2(p: Point, a: Point, b: Point) {
  const len = distance2(a, b)
  if (len === 0) return distance2(p, a)
  const t = Math.max(0, Math.min(1, ((p.x - a.x) * (b.x - a.x) + (p.y - a.y) * (b.y - a.y)) / len))
  return (p.x - a.x - t * (b.x - a.x)) ** 2 + (p.y - a.y - t * (b.y - a.y)) ** 2
}

export function pointPolygonTest(contour: Curve, pt: Point, measureDist = false) {
  let inside = false,
    best = Infinity
  for (let i = 0, j = contour.length - 1; i < contour.length; j = i++) {
    const a = contour[j],
      b = contour[i]
    const area = cross(a, b, pt)
    if (
      area === 0 &&
      pt.x >= Math.min(a.x, b.x) &&
      pt.x <= Math.max(a.x, b.x) &&
      pt.y >= Math.min(a.y, b.y) &&
      pt.y <= Math.max(a.y, b.y)
    )
      return 0
    const crossesRay = a.y <= pt.y ? b.y > pt.y && area > 0 : b.y <= pt.y && area < 0
    if (crossesRay) inside = !inside
    if (measureDist) best = Math.min(best, segmentDistance2(pt, a, b))
  }
  return (inside ? 1 : -1) * (measureDist ? Math.sqrt(best) : 1)
}

/** Iterative Douglas–Peucker approximation, with two initial spans for a ring. */
export function approxPolyDP(curve: Curve, epsilon: number, closed: boolean) {
  check(Number.isFinite(epsilon) && epsilon >= 0, "Expected a nonnegative finite epsilon")
  if (curve.length < 2) return curve.slice()
  const points = curve.slice()
  if (closed && distance2(points[0], points[points.length - 1]) === 0) points.pop()
  const keep = new Set<number>([0]),
    spans: [number, number][] = []
  if (closed) {
    let far = 0
    for (let i = 1; i < points.length; i++)
      if (distance2(points[0], points[i]) > distance2(points[0], points[far])) far = i
    if (distance2(points[0], points[far]) <= epsilon ** 2) return [points[0]]
    keep.add(far)
    spans.push([0, far], [far, points.length])
    points.push(points[0])
  } else {
    keep.add(points.length - 1)
    spans.push([0, points.length - 1])
  }
  while (spans.length) {
    const [start, end] = spans.pop()!
    let far = -1,
      best = epsilon ** 2
    for (let i = start + 1; i < end; i++) {
      const d = segmentDistance2(points[i], points[start], points[end])
      if (d > best) {
        far = i
        best = d
      }
    }
    if (far >= 0) {
      keep.add(far)
      spans.push([start, far], [far, end])
    }
  }
  return points.filter((_, i) => keep.has(i))
}

export function moments(input: Mat | Curve, binaryImage = false) {
  let m00 = 0,
    m10 = 0,
    m01 = 0,
    m20 = 0,
    m11 = 0,
    m02 = 0,
    m30 = 0,
    m21 = 0,
    m12 = 0,
    m03 = 0
  if (input instanceof Mat) {
    requireImage(input, 1)
    for (let y = 0; y < input.rows; y++)
      for (let x = 0; x < input.cols; x++) {
        const v = input.data[y * input.cols + x],
          w = binaryImage ? Number(v !== 0) : v
        m00 += w
        m10 += w * x
        m01 += w * y
        m20 += w * x * x
        m11 += w * x * y
        m02 += w * y * y
        m30 += w * x * x * x
        m21 += w * x * x * y
        m12 += w * x * y * y
        m03 += w * y * y * y
      }
  } else {
    // Integrate monomials over the signed triangle from the origin to each edge.
    const sign = Math.sign(contourArea(input, true))
    for (let i = 0, j = input.length - 1; i < input.length; j = i++) {
      const { x: a, y: b } = input[j],
        { x: c, y: d } = input[i],
        w = sign * (a * d - b * c)
      m00 += w / 2
      m10 += (w * (a + c)) / 6
      m01 += (w * (b + d)) / 6
      m20 += (w * (a * a + a * c + c * c)) / 12
      m02 += (w * (b * b + b * d + d * d)) / 12
      m11 += (w * (2 * a * b + a * d + b * c + 2 * c * d)) / 24
      m30 += (w * (a + c) * (a * a + c * c)) / 20
      m03 += (w * (b + d) * (b * b + d * d)) / 20
      m21 += (w * (a * a * (3 * b + d) + 2 * a * c * (b + d) + c * c * (b + 3 * d))) / 60
      m12 += (w * (b * b * (3 * a + c) + 2 * b * d * (a + c) + d * d * (a + 3 * c))) / 60
    }
  }
  const inv = m00 === 0 ? 0 : 1 / m00,
    x = m10 * inv,
    y = m01 * inv
  const mu20 = m20 - x * m10,
    mu11 = m11 - x * m01,
    mu02 = m02 - y * m01
  const mu30 = m30 - x * (3 * mu20 + x * m10),
    mu03 = m03 - y * (3 * mu02 + y * m01)
  const mu21 = m21 - 2 * x * mu11 - y * m20,
    mu12 = m12 - 2 * y * mu11 - x * m02
  const s2 = inv * inv,
    s3 = s2 * Math.sqrt(Math.abs(inv))
  return {
    m00,
    m10,
    m01,
    m20,
    m11,
    m02,
    m30,
    m21,
    m12,
    m03,
    mu20,
    mu11,
    mu02,
    mu30,
    mu21,
    mu12,
    mu03,
    nu20: mu20 * s2,
    nu11: mu11 * s2,
    nu02: mu02 * s2,
    nu30: mu30 * s3,
    nu21: mu21 * s3,
    nu12: mu12 * s3,
    nu03: mu03 * s3,
  }
}
