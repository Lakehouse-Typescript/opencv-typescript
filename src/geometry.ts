import {
  Mat,
  CV_8U,
  CV_64F,
  cast,
  check,
  components,
  integer,
  requireImage,
  round,
  type Point,
  type Size,
  type Scalar,
} from "./mat.js"
import { BORDER_CONSTANT, BORDER_REPLICATE, borderInterpolate } from "./border.js"

export const INTER_NEAREST = 0,
  INTER_LINEAR = 1,
  INTER_CUBIC = 2,
  INTER_AREA = 3,
  WARP_INVERSE_MAP = 16
export const ROTATE_90_CLOCKWISE = 0,
  ROTATE_180 = 1,
  ROTATE_90_COUNTERCLOCKWISE = 2

function transformAxes(src: Mat, swap: boolean, reverseX: boolean, reverseY: boolean) {
  requireImage(src)
  const out = new Mat(swap ? src.cols : src.rows, swap ? src.rows : src.cols, src.type()),
    n = src.channels()
  for (let y = 0; y < out.rows; y++)
    for (let x = 0; x < out.cols; x++) {
      const tx = reverseX ? out.cols - x - 1 : x,
        ty = reverseY ? out.rows - y - 1 : y
      const i = (swap ? tx * src.cols + ty : ty * src.cols + tx) * n
      for (let c = 0; c < n; c++) out.data[(y * out.cols + x) * n + c] = src.data[i + c]
    }
  return out
}
export function flip(src: Mat, flipCode: number) {
  check(Number.isFinite(flipCode), "Expected a finite flip code")
  return transformAxes(src, false, flipCode !== 0, flipCode <= 0)
}
export function transpose(src: Mat) {
  return transformAxes(src, true, false, false)
}
export function rotate(src: Mat, rotateCode: number) {
  integer(rotateCode, "rotation code", 0, 2)
  return transformAxes(
    src,
    rotateCode !== ROTATE_180,
    rotateCode !== ROTATE_90_COUNTERCLOCKWISE,
    rotateCode !== ROTATE_90_CLOCKWISE,
  )
}

function cubic(t: number) {
  const x = Math.abs(t),
    a = -0.75
  return x <= 1 ? ((a + 2) * x - (a + 3)) * x * x + 1 : ((a * x - 5 * a) * x + 8 * a) * x - 4 * a
}
function sampler(src: Mat, interpolation: number, border: number, value: Scalar) {
  requireImage(src)
  integer(interpolation, "interpolation", 0, 2)
  integer(border, "border type", 0, 4)
  const n = src.channels(),
    fill = components(value, n).map((v) => cast(v, src.depth()))
  function get(x: number, y: number, c: number) {
    x = borderInterpolate(x, src.cols, border)
    y = borderInterpolate(y, src.rows, border)
    return x < 0 || y < 0 ? fill[c] : src.data[(y * src.cols + x) * n + c]
  }
  return (x: number, y: number, c: number) => {
    if (interpolation === INTER_NEAREST) return get(round(x), round(y), c)
    const ix = Math.floor(x),
      iy = Math.floor(y),
      fx = x - ix,
      fy = y - iy
    if (interpolation === INTER_LINEAR) {
      const a = (1 - fx) * get(ix, iy, c) + fx * get(ix + 1, iy, c)
      const b = (1 - fx) * get(ix, iy + 1, c) + fx * get(ix + 1, iy + 1, c)
      return (1 - fy) * a + fy * b
    }
    let sum = 0
    for (let j = -1; j <= 2; j++)
      for (let i = -1; i <= 2; i++) sum += get(ix + i, iy + j, c) * cubic(fx - i) * cubic(fy - j)
    return sum
  }
}

function destination(src: Mat, { width, height }: Size) {
  return new Mat(integer(height, "height", 1), integer(width, "width", 1), src.type())
}
export function resize(src: Mat, dsize: Size, interpolation = INTER_LINEAR) {
  requireImage(src)
  integer(interpolation, "interpolation", 0, 3)
  const dst = destination(src, dsize),
    n = src.channels(),
    sx = src.cols / dst.cols,
    sy = src.rows / dst.rows
  const sample = sampler(
    src,
    interpolation === INTER_AREA ? INTER_LINEAR : interpolation,
    BORDER_REPLICATE,
    0,
  )
  for (let y = 0; y < dst.rows; y++)
    for (let x = 0; x < dst.cols; x++)
      for (let c = 0; c < n; c++) {
        let v = 0
        if (interpolation === INTER_AREA) {
          const left = x * sx,
            right = Math.min(src.cols, (x + 1) * sx),
            top = y * sy,
            bottom = Math.min(src.rows, (y + 1) * sy)
          for (let j = Math.floor(top); j < bottom; j++)
            for (let i = Math.floor(left); i < right; i++) {
              const weight =
                (Math.min(i + 1, right) - Math.max(i, left)) * (Math.min(j + 1, bottom) - Math.max(j, top))
              v += weight * src.data[(j * src.cols + i) * n + c]
            }
          v /= sx * sy
        } else if (interpolation === INTER_NEAREST) v = sample(Math.floor(x * sx), Math.floor(y * sy), c)
        else v = sample((x + 0.5) * sx - 0.5, (y + 0.5) * sy - 0.5, c)
        dst.data[(y * dst.cols + x) * n + c] = cast(v, src.depth())
      }
  return dst
}

export function getRotationMatrix2D(center: Point, angle: number, scale = 1) {
  const a = (angle * Math.PI) / 180,
    cos = scale * Math.cos(a),
    sin = scale * Math.sin(a)
  return Mat.fromArray(2, 3, CV_64F, [
    cos,
    sin,
    (1 - cos) * center.x - sin * center.y,
    -sin,
    cos,
    sin * center.x + (1 - cos) * center.y,
  ])
}

function fit(src: readonly Point[], dst: readonly Point[], count: number) {
  check(src.length === count && dst.length === count, "Expected " + count + " point pairs")
  const rows: number[][] = []
  for (let i = 0; i < count; i++) {
    const { x, y } = src[i],
      u = dst[i].x,
      v = dst[i].y
    const a = [x, y, 1, 0, 0, 0],
      b = [0, 0, 0, x, y, 1]
    if (count === 4) {
      a.push(-x * u, -y * u)
      b.push(-x * v, -y * v)
    }
    rows.push([...a, u], [...b, v])
  }
  const n = rows.length
  for (let i = 0; i < n; i++) {
    let best = i
    for (let j = i + 1; j < n; j++) if (Math.abs(rows[j][i]) > Math.abs(rows[best][i])) best = j
    ;[rows[i], rows[best]] = [rows[best], rows[i]]
    const pivot = rows[i][i]
    check(Math.abs(pivot) > Number.EPSILON && Number.isFinite(pivot), "Degenerate point configuration")
    for (let k = i; k <= n; k++) rows[i][k] /= pivot
    for (let j = 0; j < n; j++)
      if (i !== j) {
        const factor = rows[j][i]
        for (let k = i; k <= n; k++) rows[j][k] -= factor * rows[i][k]
      }
  }
  const coeff = rows.map((row) => row[n])
  if (count === 4) coeff.push(1)
  check(coeff.every(Number.isFinite), "Expected finite point coordinates")
  return Mat.fromArray(count - 1, 3, CV_64F, coeff)
}
export function getAffineTransform(src: readonly Point[], dst: readonly Point[]) {
  return fit(src, dst, 3)
}
export function getPerspectiveTransform(src: readonly Point[], dst: readonly Point[]) {
  return fit(src, dst, 4)
}

function matrix(m: Mat, rows: number) {
  check(m.rows === rows && m.cols === 3 && m.channels() === 1, "Expected a " + rows + " × 3 transformation")
  const a = Array.from(m.data)
  check(a.every(Number.isFinite), "Expected finite transform coefficients")
  if (rows === 2) a.push(0, 0, 1)
  return a
}
function inverse([a, b, c, d, e, f, g, h, i]: number[]) {
  const cofactors = [
    e * i - f * h,
    c * h - b * i,
    b * f - c * e,
    f * g - d * i,
    a * i - c * g,
    c * d - a * f,
    d * h - e * g,
    b * g - a * h,
    a * e - b * d,
  ]
  const det = a * cofactors[0] + b * cofactors[3] + c * cofactors[6]
  check(det !== 0 && Number.isFinite(det), "Singular transformation")
  return cofactors.map((v) => v / det)
}
export function invertAffineTransform(m: Mat) {
  return Mat.fromArray(2, 3, CV_64F, inverse(matrix(m, 2)).slice(0, 6))
}
export function perspectiveTransform(points: readonly Point[], m: Mat): Point[] {
  const a = matrix(m, 3)
  return points.map(({ x, y }) => {
    const w = a[6] * x + a[7] * y + a[8]
    return w ? { x: (a[0] * x + a[1] * y + a[2]) / w, y: (a[3] * x + a[4] * y + a[5]) / w } : { x: 0, y: 0 }
  })
}

function warp(
  src: Mat,
  m: Mat,
  rows: number,
  dsize: Size,
  flags: number,
  borderMode: number,
  borderValue: Scalar,
) {
  integer(flags, "warp flags", 0, WARP_INVERSE_MAP + INTER_CUBIC)
  const transform = matrix(m, rows),
    a = flags & WARP_INVERSE_MAP ? transform : inverse(transform)
  const interpolation = flags & 15,
    sample = sampler(src, interpolation, borderMode, borderValue)
  const dst = destination(src, dsize),
    n = src.channels()
  // OpenCV's warp tables use 32 fractional positions per pixel.
  const factor = interpolation === INTER_NEAREST ? 1 : 32
  for (let y = 0; y < dst.rows; y++)
    for (let x = 0; x < dst.cols; x++) {
      const w = a[6] * x + a[7] * y + a[8],
        k = w ? factor / w : 0
      const sx = round((a[0] * x + a[1] * y + a[2]) * k) / factor,
        sy = round((a[3] * x + a[4] * y + a[5]) * k) / factor
      for (let c = 0; c < n; c++) {
        const v = sample(sx, sy, c)
        dst.data[(y * dst.cols + x) * n + c] = cast(src.depth() === CV_8U ? Math.round(v) : v, src.depth())
      }
    }
  return dst
}
export function warpAffine(
  src: Mat,
  m: Mat,
  dsize: Size,
  flags = INTER_LINEAR,
  borderMode = BORDER_CONSTANT,
  borderValue: Scalar = 0,
) {
  return warp(src, m, 2, dsize, flags, borderMode, borderValue)
}
export function warpPerspective(
  src: Mat,
  m: Mat,
  dsize: Size,
  flags = INTER_LINEAR,
  borderMode = BORDER_CONSTANT,
  borderValue: Scalar = 0,
) {
  return warp(src, m, 3, dsize, flags, borderMode, borderValue)
}
