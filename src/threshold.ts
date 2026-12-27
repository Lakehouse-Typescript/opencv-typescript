import { Mat, CV_8U, CV_16U, CV_32F, CV_32S, CV_64F, cast, check, integer, requireImage } from "./mat.js"
import { calcHist } from "./core.js"
import { blur, GaussianBlur } from "./filters.js"
import { BORDER_REPLICATE } from "./border.js"

export const THRESH_BINARY = 0,
  THRESH_BINARY_INV = 1,
  THRESH_TRUNC = 2,
  THRESH_TOZERO = 3,
  THRESH_TOZERO_INV = 4,
  THRESH_OTSU = 8
export const ADAPTIVE_THRESH_MEAN_C = 0,
  ADAPTIVE_THRESH_GAUSSIAN_C = 1

function otsu(src: Mat) {
  requireImage(src, 1)
  check(src.depth() === CV_8U || src.depth() === CV_16U, "Otsu requires 8U or 16U pixels")
  const bins = src.depth() === CV_8U ? 256 : 65536,
    hist = calcHist(src, 0, bins, [0, bins])
  const sum = hist.reduce((s, count, i) => s + i * count, 0)
  let best = 0,
    bestScore = 0,
    weight = 0,
    partial = 0
  for (let i = 0; i < bins; i++) {
    weight += hist[i]
    partial += i * hist[i]
    if (weight === 0) continue
    const remaining = src.total() - weight
    if (remaining === 0) break
    const score = (partial * src.total() - sum * weight) ** 2 / (weight * remaining)
    if (score > bestScore) {
      bestScore = score
      best = i
    }
  }
  return best
}

export function threshold(src: Mat, thresh: number, maxval = 255, type = THRESH_BINARY) {
  requireImage(src)
  integer(type, "threshold type", 0, 12)
  const mode = type & 7
  check(mode <= THRESH_TOZERO_INV, "Unsupported threshold mode")
  if (type & THRESH_OTSU) thresh = otsu(src)
  if (src.depth() < CV_32F) thresh = Math.floor(thresh)
  check(Number.isFinite(thresh) && Number.isFinite(maxval), "Expected finite threshold and maximum")
  const dst = new Mat(src.rows, src.cols, src.type()),
    high = cast(maxval, src.depth()),
    cut = cast(thresh, src.depth())
  for (let i = 0; i < src.data.length; i++) {
    const v = src.data[i],
      above = v > thresh
    switch (mode) {
      case THRESH_BINARY:
        dst.data[i] = above ? high : 0
        break
      case THRESH_BINARY_INV:
        dst.data[i] = above ? 0 : high
        break
      case THRESH_TRUNC:
        dst.data[i] = above ? cut : v
        break
      case THRESH_TOZERO:
        dst.data[i] = above ? v : 0
        break
      case THRESH_TOZERO_INV:
        dst.data[i] = above ? 0 : v
        break
    }
  }
  return { threshold: thresh, dst }
}

export function adaptiveThreshold(
  src: Mat,
  maxval: number,
  method: number,
  type: number,
  blockSize: number,
  C: number,
) {
  requireImage(src, 1, CV_8U)
  integer(blockSize, "blockSize", 3, 32767)
  check(blockSize % 2 === 1 && Number.isFinite(C), "Expected an odd block size and finite C")
  integer(method, "adaptive method", 0, 1)
  integer(type, "adaptive threshold mode", 0, 1)
  const local =
    method === ADAPTIVE_THRESH_MEAN_C
      ? blur(src, blockSize, BORDER_REPLICATE)
      : GaussianBlur(src.convertTo(CV_32F), blockSize, 0, 0, BORDER_REPLICATE).convertTo(CV_8U)
  const delta = type === THRESH_BINARY ? Math.ceil(C) : Math.floor(C),
    high = cast(maxval, CV_8U)
  for (let i = 0; i < src.total(); i++) {
    const above = src.data[i] > local.data[i] - delta
    local.data[i] = above === (type === THRESH_BINARY) ? high : 0
  }
  return local
}

/** Summed-area table with an extra zero row and column. */
export function integral(src: Mat, depth = src.depth() === CV_8U ? CV_32S : CV_64F) {
  requireImage(src, 1)
  check([CV_32S, CV_32F, CV_64F].includes(depth), "Expected a 32S, 32F or 64F integral image")
  const out = new Mat(src.rows + 1, src.cols + 1, depth)
  for (let y = 0; y < src.rows; y++) {
    let sum = 0
    for (let x = 0; x < src.cols; x++) {
      sum += src.data[y * src.cols + x]
      out.data[(y + 1) * out.cols + x + 1] = sum + out.data[y * out.cols + x + 1]
    }
  }
  return out
}
