import {
  Mat,
  CV_8U,
  CV_16S,
  CV_16U,
  CV_32S,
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
// Byte warps use 15-bit coefficients. Balance the rounding error on a
// lower-right tap so every constant neighborhood retains its intensity.
function cubicWeights(fx: number, fy: number, byte: boolean) {
  const weights = new Float32Array(16)
  let total = 0
  for (let j = 0; j < 4; j++)
    for (let i = 0; i < 4; i++) {
      const weight = Math.fround(cubic(fx + 1 - i) * cubic(fy + 1 - j))
      weights[4 * j + i] = byte ? round(weight * 32768) : weight
      total += weights[4 * j + i]
    }
  if (byte && total !== 32768) {
    let tap = 10
    for (const k of [11, 14, 15])
      if (total < 32768 ? weights[k] > weights[tap] : weights[k] < weights[tap]) tap = k
    weights[tap] += 32768 - total
  }
  return weights
}
function sampler(src: Mat, interpolation: number, border: number, value: Scalar, warp = false) {
  requireImage(src)
  integer(interpolation, "interpolation", 0, 2)
  integer(border, "border type", 0, 4)
  const table: Float32Array[] | undefined = warp && interpolation === INTER_CUBIC ? [] : undefined
  const byte = src.depth() === CV_8U
  const single = warp && (src.depth() === CV_16U || src.depth() === CV_16S)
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
      if (single) {
        let sum = Math.fround(get(ix, iy, c) * (1 - fx) * (1 - fy))
        sum = Math.fround(sum + Math.fround(get(ix + 1, iy, c) * fx * (1 - fy)))
        sum = Math.fround(sum + Math.fround(get(ix, iy + 1, c) * (1 - fx) * fy))
        return Math.fround(sum + Math.fround(get(ix + 1, iy + 1, c) * fx * fy))
      }
      const a = (1 - fx) * get(ix, iy, c) + fx * get(ix + 1, iy, c)
      const b = (1 - fx) * get(ix, iy + 1, c) + fx * get(ix + 1, iy + 1, c)
      return (1 - fy) * a + fy * b
    }
    let sum = 0
    if (table) {
      const weights = (table[fy * 1024 + fx * 32] ??= cubicWeights(fx, fy, byte))
      let k = 0
      const interior = ix >= 1 && iy >= 1 && ix + 2 < src.cols && iy + 2 < src.rows
      for (let j = -1; j <= 2; j++) {
        let row = single && !interior ? sum : 0
        for (let i = -1; i <= 2; i++) {
          const term = get(ix + i, iy + j, c) * weights[k++]
          row = single ? Math.fround(row + Math.fround(term)) : row + term
        }
        sum = single ? (interior ? Math.fround(sum + row) : row) : sum + row
      }
      return byte ? sum / 32768 : sum
    }
    for (let j = -1; j <= 2; j++)
      for (let i = -1; i <= 2; i++) sum += get(ix + i, iy + j, c) * cubic(fx - i) * cubic(fy - j)
    return sum
  }
}

function destination(src: Mat, { width, height }: Size) {
  return new Mat(integer(height, "height", 1), integer(width, "width", 1), src.type())
}

// When either axis grows, INTER_AREA interpolates the two adjacent samples on
// each axis. The weights come from the next source edge in destination units.
function areaWeight(position: number, index: number, ratio: number) {
  const overlap = Math.fround(position + 1 - (index + 1) * ratio)
  return overlap <= 0 ? 0 : overlap % 1
}
function weightedPair(a: number, b: number, fraction: number, depth: number) {
  if (depth === CV_32S) return a * (1 - fraction) + b * fraction
  const left = Math.fround(1 - fraction)
  if (depth === CV_64F) return a * left + b * fraction
  return Math.fround(Math.fround(a * left) + Math.fround(b * fraction))
}
function enlargeArea(src: Mat, dst: Mat) {
  const n = src.channels(),
    rx = dst.cols / src.cols,
    ry = dst.rows / src.rows,
    depth = src.depth()
  for (let y = 0; y < dst.rows; y++) {
    const iy = Math.floor(y * (1 / ry)),
      bottom = Math.min(iy + 1, src.rows - 1),
      fy = areaWeight(y, iy, ry),
      wy = round(fy * 2048)
    for (let x = 0; x < dst.cols; x++) {
      const ix = Math.floor(x * (1 / rx)),
        next = ix < src.cols - 1 ? n : 0,
        fx = areaWeight(x, ix, rx),
        wx = round(fx * 2048)
      for (let c = 0; c < n; c++) {
        const top = (iy * src.cols + ix) * n + c,
          low = (bottom * src.cols + ix) * n + c,
          out = (y * dst.cols + x) * n + c
        if (depth === CV_8U) {
          // OpenCV combines 11-bit weights in two passes, dropping four bits
          // after the horizontal pass and keeping two for the final rounding.
          const a = (src.data[top] * (2048 - wx) + src.data[top + next] * wx) >> 4,
            b = (src.data[low] * (2048 - wx) + src.data[low + next] * wx) >> 4
          dst.data[out] = (((a * (2048 - wy)) >> 16) + ((b * wy) >> 16) + 2) >> 2
        } else {
          const a = weightedPair(src.data[top], src.data[top + next], fx, depth),
            b = weightedPair(src.data[low], src.data[low + next], fx, depth)
          dst.data[out] = cast(weightedPair(a, b, fy, depth), depth)
        }
      }
    }
  }
  return dst
}

function shrinkArea(src: Mat, dst: Mat, sx: number, sy: number) {
  const n = src.channels(),
    depth = src.depth(),
    whole = Number.isInteger(sx) && Number.isInteger(sy),
    half =
      sx === 2 &&
      sy === 2 &&
      (n === 1 || n === 3 || n === 4) &&
      (depth === CV_8U || depth === CV_16U || depth === CV_16S),
    precision = depth === CV_64F || depth === CV_32S ? (v: number) => v : Math.fround
  for (let y = 0; y < dst.rows; y++) {
    const top = y * sy,
      bottom = Math.min(src.rows, top + sy)
    for (let x = 0; x < dst.cols; x++) {
      const left = x * sx,
        right = Math.min(src.cols, left + sx)
      for (let c = 0; c < n; c++) {
        let sum = 0
        for (let j = Math.floor(top); j < bottom; j++) {
          let row = 0
          for (let i = Math.floor(left); i < right; i++) {
            const value = src.data[(j * src.cols + i) * n + c]
            if (whole) row += value
            else {
              const wx = Math.fround((Math.min(i + 1, right) - Math.max(i, left)) / sx)
              row = precision(row + precision(wx * value))
            }
          }
          if (whole) sum += row
          else {
            const wy = Math.fround((Math.min(j + 1, bottom) - Math.max(j, top)) / sy)
            sum = precision(sum + precision(wy * row))
          }
        }
        // The dedicated 2 × 2 integer kernel rounds half values upward.
        if (whole) sum = half ? Math.round(sum / 4) : precision(sum * precision(1 / (sx * sy)))
        dst.data[(y * dst.cols + x) * n + c] = cast(sum, depth)
      }
    }
  }
  return dst
}

export function resize(src: Mat, dsize: Size, interpolation = INTER_LINEAR) {
  requireImage(src)
  integer(interpolation, "interpolation", 0, 3)
  const dst = destination(src, dsize),
    n = src.channels(),
    sx = src.cols / dst.cols,
    sy = src.rows / dst.rows
  if (sx === 1 && sy === 1) {
    dst.data.set(src.data)
    return dst
  }
  if (interpolation === INTER_AREA)
    return sx < 1 || sy < 1 ? enlargeArea(src, dst) : shrinkArea(src, dst, sx, sy)
  const sample = sampler(src, interpolation, BORDER_REPLICATE, 0)
  for (let y = 0; y < dst.rows; y++)
    for (let x = 0; x < dst.cols; x++)
      for (let c = 0; c < n; c++) {
        const v =
          interpolation === INTER_NEAREST
            ? sample(Math.floor(x * sx), Math.floor(y * sy), c)
            : sample((x + 0.5) * sx - 0.5, (y + 0.5) * sy - 0.5, c)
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
    sample = sampler(src, interpolation, borderMode, borderValue, true)
  const dst = destination(src, dsize),
    n = src.channels()
  // OpenCV's warp tables use 32 fractional positions per pixel.
  const factor = interpolation === INTER_NEAREST ? 1 : 32,
    step = 1024 / factor
  for (let y = 0; y < dst.rows; y++) {
    // Affine coordinates accumulate the row and column terms separately at
    // 10 fractional bits. A tie goes toward the next sample, even below zero.
    const x0 = round((a[1] * y + a[2]) * 1024) + step / 2,
      y0 = round((a[4] * y + a[5]) * 1024) + step / 2
    for (let x = 0; x < dst.cols; x++) {
      let sx: number, sy: number
      if (rows === 2) {
        sx = Math.floor((x0 + round(a[0] * x * 1024)) / step) / factor
        sy = Math.floor((y0 + round(a[3] * x * 1024)) / step) / factor
      } else {
        const w = a[6] * x + a[7] * y + a[8],
          k = w ? factor / w : 0
        sx = round((a[0] * x + a[1] * y + a[2]) * k) / factor
        sy = round((a[3] * x + a[4] * y + a[5]) * k) / factor
      }
      for (let c = 0; c < n; c++) {
        const v = sample(sx, sy, c)
        dst.data[(y * dst.cols + x) * n + c] = cast(src.depth() === CV_8U ? Math.round(v) : v, src.depth())
      }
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
