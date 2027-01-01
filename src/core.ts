import {
  Mat,
  CV_8U,
  CV_32F,
  CV_8UC1,
  CV_MAKETYPE,
  cast,
  check,
  components,
  integer,
  requireImage,
  sameSize,
  validateMask,
  type Scalar,
  type Point,
} from "./mat.js"

export function split(src: Mat): Mat[] {
  const planes = Array.from({ length: src.channels() }, () => new Mat(src.rows, src.cols, src.depth()))
  for (let p = 0, i = 0; p < src.total(); p++) for (const plane of planes) plane.data[p] = src.data[i++]
  return planes
}
export function merge(planes: readonly Mat[]): Mat {
  check(planes.length > 0, "Expected at least one channel")
  const first = planes[0]
  requireImage(first, 1)
  for (const plane of planes) sameSize(first, plane)
  const out = new Mat(first.rows, first.cols, CV_MAKETYPE(first.depth(), planes.length))
  for (let p = 0, i = 0; p < first.total(); p++) for (const plane of planes) out.data[i++] = plane.data[p]
  return out
}

export type Operand = Mat | Scalar
function combine(a: Mat, b: Operand, fn: (x: number, y: number) => number, mask?: Mat) {
  if (mask) validateMask(a, mask)
  if (b instanceof Mat) sameSize(a, b)
  const n = a.channels(),
    d = a.depth(),
    other = b instanceof Mat ? b.data : components(b, n)
  const out = new Mat(a.rows, a.cols, a.type())
  for (let i = 0; i < a.data.length; i++) {
    if (!mask || mask.data[Math.floor(i / n)]) out.data[i] = cast(fn(a.data[i], other[i % other.length]), d)
  }
  return out
}
export const add = (a: Mat, b: Operand, mask?: Mat) => combine(a, b, (x, y) => x + y, mask)
export const subtract = (a: Mat, b: Operand, mask?: Mat) => combine(a, b, (x, y) => x - y, mask)
export const absdiff = (a: Mat, b: Operand) => combine(a, b, (x, y) => Math.abs(x - y))
export const multiply = (a: Mat, b: Operand, scale = 1) => combine(a, b, (x, y) => x * y * scale)
export const divide = (a: Mat, b: Operand, scale = 1) =>
  combine(a, b, (x, y) => (y === 0 && a.depth() < CV_32F ? 0 : (x * scale) / y))
export const addWeighted = (a: Mat, alpha: number, b: Mat, beta: number, gamma = 0) =>
  combine(a, b, (x, y) => x * alpha + y * beta + gamma)
export function convertScaleAbs(src: Mat, alpha = 1, beta = 0) {
  const out = new Mat(src.rows, src.cols, CV_MAKETYPE(CV_8U, src.channels()))
  for (let i = 0; i < src.data.length; i++) out.data[i] = cast(Math.abs(alpha * src.data[i] + beta), CV_8U)
  return out
}
function bitwise(a: Mat, b: Operand, op: (x: number, y: number) => number, mask?: Mat) {
  requireImage(a, undefined, CV_8U)
  return combine(a, b, (x, y) => op(x, cast(y, CV_8U)), mask)
}
export const bitwise_and = (a: Mat, b: Operand, mask?: Mat) => bitwise(a, b, (x, y) => x & y, mask)
export const bitwise_or = (a: Mat, b: Operand, mask?: Mat) => bitwise(a, b, (x, y) => x | y, mask)
export const bitwise_xor = (a: Mat, b: Operand, mask?: Mat) => bitwise(a, b, (x, y) => x ^ y, mask)
export const bitwise_not = (a: Mat, mask?: Mat) => bitwise_xor(a, 255, mask)

export function inRange(src: Mat, lower: Scalar, upper: Scalar) {
  const n = src.channels(),
    lo = components(lower, n),
    hi = components(upper, n)
  const out = new Mat(src.rows, src.cols, CV_8UC1)
  outer: for (let p = 0; p < src.total(); p++) {
    for (let c = 0; c < n; c++) {
      const x = src.data[p * n + c]
      if (!(x >= lo[c] && x <= hi[c])) continue outer
    }
    out.data[p] = 255
  }
  return out
}
export function countNonZero(src: Mat) {
  requireImage(src, 1)
  let count = 0
  const data = src.data
  for (let i = 0; i < data.length; i++) if (data[i] !== 0) count++
  return count
}
export function findNonZero(src: Mat): Point[] {
  requireImage(src, 1)
  const points: Point[] = []
  for (let i = 0; i < src.total(); i++)
    if (src.data[i] !== 0) points.push({ x: i % src.cols, y: Math.floor(i / src.cols) })
  return points
}

export function minMaxLoc(src: Mat, mask?: Mat) {
  requireImage(src, 1)
  if (mask) validateMask(src, mask)
  let minVal = Infinity,
    maxVal = -Infinity,
    min = -1,
    max = -1
  for (let i = 0; i < src.total(); i++) {
    if (mask && !mask.data[i]) continue
    const v = src.data[i]
    if (Number.isNaN(v)) continue
    if (min < 0 || v < minVal) {
      minVal = v
      min = i
    }
    if (max < 0 || v > maxVal) {
      maxVal = v
      max = i
    }
  }
  const location = (i: number) =>
    i < 0 ? { x: -1, y: -1 } : { x: i % src.cols, y: Math.floor(i / src.cols) }
  return {
    minVal: min < 0 ? 0 : minVal,
    maxVal: max < 0 ? 0 : maxVal,
    minLoc: location(min),
    maxLoc: location(max),
  }
}

export function meanStdDev(src: Mat, mask?: Mat) {
  if (mask) validateMask(src, mask)
  const channels = src.channels(),
    mean = Array<number>(channels).fill(0),
    m2 = mean.slice()
  let count = 0
  for (let p = 0; p < src.total(); p++) {
    if (mask && !mask.data[p]) continue
    count++
    for (let c = 0; c < channels; c++) {
      const v = src.data[p * channels + c],
        delta = v - mean[c]
      mean[c] += delta / count
      m2[c] += delta * (v - mean[c])
    }
  }
  return { mean, stddev: m2.map((v) => (count ? Math.sqrt(v / count) : 0)) }
}
export function mean(src: Mat, mask?: Mat) {
  return meanStdDev(src, mask).mean
}

export const NORM_INF = 1,
  NORM_L1 = 2,
  NORM_L2 = 4,
  NORM_L2SQR = 5,
  NORM_MINMAX = 32
export function norm(src: Mat, normType?: number): number
export function norm(src: Mat, other: Mat, normType?: number): number
export function norm(src: Mat, arg: number | Mat = NORM_L2, type = NORM_L2) {
  const normType = typeof arg === "number" ? arg : type
  const other = arg instanceof Mat ? arg : undefined
  if (other) sameSize(src, other)
  check([NORM_INF, NORM_L1, NORM_L2, NORM_L2SQR].includes(normType), "Unsupported norm")
  let total = 0
  for (let i = 0; i < src.data.length; i++) {
    const d = Math.abs(src.data[i] - (other?.data[i] ?? 0))
    if (normType === NORM_INF) total = Math.max(total, d)
    else total += normType === NORM_L1 ? d : d * d
  }
  return normType === NORM_L2 ? Math.sqrt(total) : total
}
export function normalize(src: Mat, alpha = 1, beta = 0, normType = NORM_L2, depth = -1) {
  requireImage(src)
  if (normType === NORM_MINMAX) {
    let min = Infinity,
      max = -Infinity
    for (const v of src.data) {
      min = Math.min(min, v)
      max = Math.max(max, v)
    }
    const scale = max === min ? 0 : Math.abs(beta - alpha) / (max - min)
    return src.convertTo(depth, scale, Math.min(alpha, beta) - min * scale)
  }
  const length = norm(src, normType)
  return src.convertTo(depth, length ? alpha / length : 0)
}

/** Histogram of one channel over [low, high). */
export function calcHist(
  src: Mat,
  channel = 0,
  bins = 256,
  range: readonly [number, number] = [0, 256],
  mask?: Mat,
) {
  integer(channel, "channel", 0, src.channels() - 1)
  integer(bins, "bins", 1, 1 << 24)
  const [lo, hi] = range
  check(Number.isFinite(hi - lo) && hi > lo, "Expected a finite increasing range")
  if (mask) validateMask(src, mask)
  const hist = new Float64Array(bins)
  for (let p = 0; p < src.total(); p++) {
    if (mask && !mask.data[p]) continue
    const v = src.data[p * src.channels() + channel]
    if (v >= lo && v < hi) hist[Math.min(bins - 1, Math.floor(((v - lo) * bins) / (hi - lo)))]++
  }
  return hist
}
export function equalizeHist(src: Mat) {
  requireImage(src, 1, CV_8U)
  const hist = calcHist(src),
    first = hist.findIndex((v) => v > 0)
  if (hist[first] === src.total()) return src.clone()
  const scale = 255 / (src.total() - hist[first]),
    table = new Uint8Array(256)
  let sum = 0
  for (let i = first + 1; i < 256; i++) table[i] = cast((sum += hist[i]) * scale, CV_8U)
  return LUT(src, table)
}
export function LUT(src: Mat, table: ArrayLike<number>) {
  requireImage(src, undefined, CV_8U)
  check(table.length === 256, "Expected 256 lookup values")
  const out = new Mat(src.rows, src.cols, src.type())
  for (let i = 0; i < src.data.length; i++) out.data[i] = cast(table[src.data[i]], CV_8U)
  return out
}
