import { Mat, CV_8U, cast, check, integer, requireImage, round, type Size } from "./mat.js"
import { kernelSize } from "./border.js"
import { subtract } from "./core.js"

export const MORPH_RECT = 0,
  MORPH_CROSS = 1,
  MORPH_ELLIPSE = 2,
  MORPH_DIAMOND = 3
export const MORPH_ERODE = 0,
  MORPH_DILATE = 1,
  MORPH_OPEN = 2,
  MORPH_CLOSE = 3,
  MORPH_GRADIENT = 4,
  MORPH_TOPHAT = 5,
  MORPH_BLACKHAT = 6

export function getStructuringElement(shape: number, ksize: Size | number) {
  integer(shape, "shape", 0, 3)
  const { width, height } = kernelSize(ksize),
    a = width >> 1,
    b = height >> 1
  const dst = new Mat(height, width, CV_8U)
  for (let y = 0; y < height; y++) {
    const dy = Math.abs(y - b)
    let r = width
    if (shape === MORPH_CROSS && dy > 0) r = 0
    if (shape === MORPH_ELLIPSE) r = b ? round(a * Math.sqrt(1 - (dy / b) ** 2)) : 0
    if (shape === MORPH_DIAMOND) r = b - dy
    for (let x = 0; x < width; x++) dst.data[y * width + x] = +(Math.abs(x - a) <= r)
  }
  return dst
}

function morph(src: Mat, kernel: Mat | number, iterations: number, isMax: boolean) {
  requireImage(src)
  integer(iterations, "iterations")
  if (typeof kernel === "number") kernel = getStructuringElement(MORPH_RECT, kernel)
  requireImage(kernel, 1, CV_8U)
  const dx: number[] = [],
    dy: number[] = []
  for (let i = 0; i < kernel.total(); i++)
    if (kernel.data[i]) {
      dx.push((i % kernel.cols) - (kernel.cols >> 1))
      dy.push(Math.floor(i / kernel.cols) - (kernel.rows >> 1))
    }
  check(dx.length > 0, "Expected a nonzero structuring element")
  if (iterations === 0) return src.clone()
  const n = src.channels()
  let current = src
  for (let t = 0; t < iterations; t++) {
    const dst = new Mat(src.rows, src.cols, src.type())
    for (let y = 0; y < src.rows; y++)
      for (let x = 0; x < src.cols; x++)
        for (let c = 0; c < n; c++) {
          let best = isMax ? -Infinity : Infinity
          for (let k = 0; k < dx.length; k++) {
            const sx = x + dx[k],
              sy = y + dy[k]
            if (sx < 0 || sy < 0 || sx >= src.cols || sy >= src.rows) continue
            const v = current.data[(sy * src.cols + sx) * n + c]
            best = isMax ? Math.max(best, v) : Math.min(best, v)
          }
          dst.data[(y * src.cols + x) * n + c] = cast(best, src.depth())
        }
    current = dst
  }
  return current
}
export function erode(src: Mat, kernel: Mat | number = 3, iterations = 1) {
  return morph(src, kernel, iterations, false)
}
export function dilate(src: Mat, kernel: Mat | number = 3, iterations = 1) {
  return morph(src, kernel, iterations, true)
}
export function morphologyEx(src: Mat, op: number, kernel: Mat | number = 3, iterations = 1): Mat {
  const min = (img: Mat) => erode(img, kernel, iterations),
    max = (img: Mat) => dilate(img, kernel, iterations)
  switch (op) {
    case MORPH_ERODE:
      return min(src)
    case MORPH_DILATE:
      return max(src)
    case MORPH_OPEN:
      return max(min(src))
    case MORPH_CLOSE:
      return min(max(src))
    case MORPH_GRADIENT:
      return subtract(max(src), min(src))
    case MORPH_TOPHAT:
      return subtract(src, max(min(src)))
    case MORPH_BLACKHAT:
      return subtract(min(max(src)), src)
    default:
      throw new RangeError("Unsupported morphology operation")
  }
}
