import { Mat, CV_8U, CV_32F, check, integer, requireImage, round, validateMask, type Point } from "./mat.js"
import { boxFilter, Sobel } from "./filters.js"
import { BORDER_DEFAULT } from "./border.js"

function corners(src: Mat, blockSize: number, ksize: number, k: number | undefined, borderType: number) {
  requireImage(src, 1)
  check(src.depth() === CV_8U || src.depth() === CV_32F, "Expected a grayscale 8U or 32F image")
  integer(blockSize, "blockSize", 1, 32767)
  const scale = 1 / (2 ** (ksize - 1) * blockSize * (src.depth() === CV_8U ? 255 : 1))
  const dx = Sobel(src, CV_32F, 1, 0, ksize, scale, 0, borderType)
  const dy = Sobel(src, CV_32F, 0, 1, ksize, scale, 0, borderType)
  const xy = new Mat(src.rows, src.cols, CV_32F)
  for (let i = 0; i < src.total(); i++) {
    const x = dx.data[i],
      y = dy.data[i]
    xy.data[i] = x * y
    dx.data[i] = x * x
    dy.data[i] = y * y
  }
  const sum = (m: Mat) => boxFilter(m, CV_32F, blockSize, false, borderType).data
  const xx = sum(dx),
    yy = sum(dy),
    cross = sum(xy)
  for (let i = 0; i < src.total(); i++) {
    const a = xx[i],
      b = cross[i],
      c = yy[i]
    xy.data[i] =
      k === undefined ? (a + c - Math.sqrt((a - c) ** 2 + 4 * b * b)) / 2 : a * c - b * b - k * (a + c) ** 2
  }
  return xy
}
export function cornerMinEigenVal(src: Mat, blockSize: number, ksize = 3, borderType = BORDER_DEFAULT) {
  return corners(src, blockSize, ksize, undefined, borderType)
}
export function cornerHarris(
  src: Mat,
  blockSize: number,
  ksize: number,
  k: number,
  borderType = BORDER_DEFAULT,
) {
  check(Number.isFinite(k), "Expected a finite Harris coefficient")
  return corners(src, blockSize, ksize, k, borderType)
}

export function goodFeaturesToTrack(
  src: Mat,
  maxCorners: number,
  qualityLevel: number,
  minDistance: number,
  mask?: Mat,
  blockSize = 3,
  useHarrisDetector = false,
  k = 0.04,
): Point[] {
  integer(maxCorners, "maxCorners")
  check(
    qualityLevel > 0 && qualityLevel <= 1 && minDistance >= 0 && Number.isFinite(minDistance),
    "Expected quality in (0, 1] and nonnegative minimum distance",
  )
  if (mask) validateMask(src, mask)
  const score = corners(src, blockSize, 3, useHarrisDetector ? k : undefined, BORDER_DEFAULT).data
  const w = src.cols,
    candidates: number[] = []
  let best = 0
  for (let i = 0; i < score.length; i++) if (!mask || mask.data[i]) best = Math.max(best, score[i])
  for (let y = 1; y < src.rows - 1; y++) {
    columns: for (let x = 1; x < w - 1; x++) {
      const i = y * w + x,
        v = score[i]
      if (v <= best * qualityLevel || (mask && !mask.data[i])) continue
      for (let j = -1; j <= 1; j++)
        for (let t = -1; t <= 1; t++) if (score[i + j * w + t] > v) continue columns
      candidates.push(i)
    }
  }
  candidates.sort((a, b) => score[b] - score[a] || b - a)
  const result: Point[] = [],
    cell = Math.max(1, Math.ceil(minDistance)),
    grid = new Map<number, Point[]>()
  const stride = Math.ceil(w / cell) + 2
  outer: for (const i of candidates) {
    const p = { x: i % w, y: Math.floor(i / w) },
      key = Math.floor(p.y / cell) * stride + Math.floor(p.x / cell)
    if (minDistance > 1) {
      for (let j = -1; j <= 1; j++)
        for (let t = -1; t <= 1; t++) {
          const neighbors = grid.get(key + j * stride + t)
          if (neighbors?.some((q) => (q.x - p.x) ** 2 + (q.y - p.y) ** 2 < minDistance ** 2)) continue outer
        }
      const bucket = grid.get(key) ?? []
      bucket.push(p)
      grid.set(key, bucket)
    }
    result.push(p)
    if (result.length === maxCorners) break
  }
  return result
}

export interface PolarLine {
  rho: number
  theta: number
  votes: number
}
/** Standard Hough transform. Theta is the normal angle in radians. */
export function HoughLines(edges: Mat, rho: number, theta: number, threshold: number): PolarLine[] {
  requireImage(edges, 1, CV_8U)
  check(
    rho > 0 && Number.isFinite(rho) && theta > 0 && theta <= Math.PI,
    "Expected positive rho and theta in (0, π]",
  )
  integer(threshold, "threshold")
  const radius = edges.cols + edges.rows
  let angles = Math.floor(Math.PI / theta) + 1
  if (angles > 1 && Math.abs(Math.PI - (angles - 1) * theta) < theta / 2) angles--
  const bins = round((2 * radius + 1) / rho),
    stride = bins + 2,
    center = (bins - 1) >> 1
  check(
    bins >= 1 && stride * (angles + 2) <= 64_000_000,
    "Choose a Hough resolution with 1 to 64 million accumulator cells",
  )
  const votes = new Int32Array(stride * (angles + 2))
  const pixels: number[] = []
  for (let i = 0; i < edges.total(); i++) if (edges.data[i]) pixels.push(i)
  for (let a = 0; a < angles; a++) {
    const cos = Math.cos(a * theta) / rho,
      sin = Math.sin(a * theta) / rho
    for (const i of pixels) {
      const bin = round((i % edges.cols) * cos + Math.floor(i / edges.cols) * sin) + center
      if (bin >= 0 && bin < bins) votes[(a + 1) * stride + bin + 1]++
    }
  }
  const lines: PolarLine[] = []
  for (let a = 0; a < angles; a++)
    for (let b = 0; b < bins; b++) {
      const i = (a + 1) * stride + b + 1,
        v = votes[i]
      if (
        v > threshold &&
        v > votes[i - 1] &&
        v >= votes[i + 1] &&
        v > votes[i - stride] &&
        v >= votes[i + stride]
      )
        lines.push({ rho: (b - (bins - 1) / 2) * rho, theta: a * theta, votes: v })
    }
  return lines.sort((a, b) => b.votes - a.votes)
}
