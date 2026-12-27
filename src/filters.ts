import {
  Mat,
  CV_8U,
  CV_16U,
  CV_32S,
  CV_64F,
  CV_MAKETYPE,
  round,
  cast,
  check,
  integer,
  requireImage,
  type Size,
} from "./mat.js"
import { borderInterpolate, BORDER_DEFAULT, BORDER_REPLICATE, kernelSize } from "./border.js"

function output(src: Mat, ddepth: number) {
  requireImage(src)
  return new Mat(src.rows, src.cols, CV_MAKETYPE(ddepth === -1 ? src.depth() : ddepth, src.channels()))
}

/** Correlation with a centered single-channel kernel. */
export function filter2D(src: Mat, ddepth: number, kernel: Mat, delta = 0, borderType = BORDER_DEFAULT) {
  requireImage(kernel, 1)
  integer(borderType, "borderType", 0, 4)
  const dst = output(src, ddepth),
    n = src.channels(),
    ax = kernel.cols >> 1,
    ay = kernel.rows >> 1
  for (let y = 0; y < src.rows; y++)
    for (let x = 0; x < src.cols; x++)
      for (let c = 0; c < n; c++) {
        let sum = delta
        for (let j = 0; j < kernel.rows; j++) {
          const sy = borderInterpolate(y + j - ay, src.rows, borderType)
          if (sy < 0) continue
          for (let i = 0; i < kernel.cols; i++) {
            const sx = borderInterpolate(x + i - ax, src.cols, borderType)
            if (sx >= 0) sum += src.data[(sy * src.cols + sx) * n + c] * kernel.data[j * kernel.cols + i]
          }
        }
        dst.data[(y * src.cols + x) * n + c] = cast(sum, dst.depth())
      }
  return dst
}

function separable(
  src: Mat,
  ddepth: number,
  kx: ArrayLike<number>,
  ky: ArrayLike<number>,
  scale: number,
  delta: number,
  border: number,
  halfUp = false,
) {
  integer(border, "borderType", 0, 4)
  const dst = output(src, ddepth),
    tmp = new Float64Array(src.data.length),
    n = src.channels(),
    stride = n * src.cols
  for (let y = 0; y < src.rows; y++)
    for (let x = 0; x < src.cols; x++) {
      const p = y * stride + x * n
      for (let k = 0; k < kx.length; k++) {
        const sx = borderInterpolate(x + k - (kx.length >> 1), src.cols, border)
        if (sx < 0) continue
        for (let c = 0; c < n; c++) tmp[p + c] += src.data[y * stride + sx * n + c] * kx[k]
      }
    }
  const line = new Float64Array(stride)
  for (let y = 0; y < src.rows; y++) {
    line.fill(0)
    for (let k = 0; k < ky.length; k++) {
      const sy = borderInterpolate(y + k - (ky.length >> 1), src.rows, border)
      if (sy < 0) continue
      for (let i = 0; i < stride; i++) line[i] += tmp[sy * stride + i] * ky[k]
    }
    for (let i = 0; i < stride; i++) {
      const v = line[i] * scale + delta
      dst.data[y * stride + i] = cast(halfUp ? Math.round(v) : v, dst.depth())
    }
  }
  return dst
}
export function sepFilter2D(
  src: Mat,
  ddepth: number,
  kernelX: Mat,
  kernelY: Mat,
  delta = 0,
  borderType = BORDER_DEFAULT,
) {
  for (const k of [kernelX, kernelY]) {
    requireImage(k, 1)
    check(k.cols === 1 || k.rows === 1, "Expected a one-dimensional kernel")
  }
  return separable(src, ddepth, kernelX.data, kernelY.data, 1, delta, borderType)
}
export function boxFilter(
  src: Mat,
  ddepth: number,
  ksize: Size | number,
  normalize = true,
  borderType = BORDER_DEFAULT,
) {
  const { width, height } = kernelSize(ksize)
  const scale = normalize ? 1 / (width * height) : 1
  // Sliding sums are exact for 8- and 16-bit inputs, even with the largest kernel.
  // Keep independent window sums for floating-point and wider integer inputs.
  if (src.depth() >= CV_32S)
    return separable(
      src,
      ddepth,
      new Float64Array(width).fill(1),
      new Float64Array(height).fill(1),
      scale,
      0,
      borderType,
    )
  integer(borderType, "borderType", 0, 4)
  const dst = output(src, ddepth),
    n = src.channels(),
    stride = src.cols * n,
    columns = new Float64Array(stride),
    sums = new Float64Array(n),
    left = width >> 1,
    top = height >> 1
  function updateRow(y: number, sign: number) {
    const row = borderInterpolate(y, src.rows, borderType)
    if (row < 0) return
    for (let i = 0; i < stride; i++) columns[i] += sign * src.data[row * stride + i]
  }
  function updateColumn(x: number, sign: number) {
    const column = borderInterpolate(x, src.cols, borderType)
    if (column < 0) return
    for (let c = 0; c < n; c++) sums[c] += sign * columns[column * n + c]
  }
  for (let j = -top; j < height - top; j++) updateRow(j, 1)
  for (let y = 0; y < src.rows; y++) {
    if (y) {
      updateRow(y - top - 1, -1)
      updateRow(y - top - 1 + height, 1)
    }
    sums.fill(0)
    for (let i = -left; i < width - left; i++) updateColumn(i, 1)
    for (let x = 0; x < src.cols; x++) {
      if (x) {
        updateColumn(x - left - 1, -1)
        updateColumn(x - left - 1 + width, 1)
      }
      for (let c = 0; c < n; c++) dst.data[y * stride + x * n + c] = cast(sums[c] * scale, dst.depth())
    }
  }
  return dst
}
export function blur(src: Mat, ksize: Size | number, borderType = BORDER_DEFAULT) {
  return boxFilter(src, -1, ksize, true, borderType)
}

const smallKernels: Record<number, number[]> = {
  1: [1],
  3: [1, 2, 1],
  5: [1, 4, 6, 4, 1],
  7: [2, 7, 14, 18, 14, 7, 2],
  9: [4, 13, 30, 51, 60, 51, 30, 13, 4],
}
export function getGaussianKernel(ksize: number, sigma: number) {
  kernelSize(ksize, true)
  check(Number.isFinite(sigma), "Expected a finite sigma")
  const s = sigma > 0 ? sigma : 0.15 * ksize + 0.35
  const values =
    (sigma <= 0 && smallKernels[ksize]) ||
    Array.from({ length: ksize }, (_, i) => Math.exp(-0.5 * ((i - (ksize >> 1)) / s) ** 2))
  const sum = values.reduce((a, b) => a + b, 0)
  return Mat.fromArray(
    ksize,
    1,
    CV_64F,
    values.map((v) => v / sum),
  )
}
// Round the cumulative weights so quantization error moves to the next
// coefficient. Mirroring the two halves keeps the kernel symmetric with sum 1.
function fixedGaussian(k: Mat, levels: number) {
  let cumulative = 0,
    rounded = 0
  const center = k.rows >> 1
  for (let i = 0; i < center; i++) {
    cumulative += k.data[i]
    const next = round(cumulative * levels) / levels
    k.data[i] = k.data[k.rows - 1 - i] = next - rounded
    rounded = next
  }
  k.data[center] = 1 - 2 * rounded
}

export function GaussianBlur(
  src: Mat,
  ksize: Size | number,
  sigmaX = 0,
  sigmaY = 0,
  borderType = BORDER_DEFAULT,
) {
  if (sigmaY <= 0) sigmaY = sigmaX
  const auto = (k: number, s: number) => {
    if (k !== 0 || s <= 0) return k
    const size = Math.round(s * (src.depth() === CV_8U ? 6 : 8) + 1)
    return size % 2 === 0 ? size + 1 : size
  }
  const w = typeof ksize === "number" ? ksize : ksize.width,
    h = typeof ksize === "number" ? ksize : ksize.height
  const kx = getGaussianKernel(auto(w, sigmaX), sigmaX),
    ky = getGaussianKernel(auto(h, sigmaY), sigmaY)
  const levels = src.depth() === CV_8U ? 256 : src.depth() === CV_16U ? 65536 : 0
  if (levels) {
    fixedGaussian(kx, levels)
    fixedGaussian(ky, levels)
  }
  return separable(src, -1, kx.data, ky.data, 1, 0, borderType, !!levels)
}

export function medianBlur(src: Mat, ksize: number) {
  requireImage(src)
  kernelSize(ksize, true)
  if (ksize === 1) return src.clone()
  const radius = ksize >> 1,
    n = src.channels(),
    dst = output(src, -1)
  if (src.depth() === CV_8U) {
    // Slide one column at a time, keeping the window histogram across the row.
    const hist = new Uint32Array(256)
    for (let y = 0; y < src.rows; y++)
      for (let c = 0; c < n; c++) {
        hist.fill(0)
        const column = (x: number, increment: number) => {
          const sx = borderInterpolate(x, src.cols, BORDER_REPLICATE)
          for (let j = y - radius; j <= y + radius; j++) {
            const sy = borderInterpolate(j, src.rows, BORDER_REPLICATE)
            hist[src.data[(sy * src.cols + sx) * n + c]] += increment
          }
        }
        for (let i = -radius; i <= radius; i++) column(i, 1)
        for (let x = 0; x < src.cols; x++) {
          let v = 0,
            count = hist[0]
          while (count <= (ksize * ksize) >> 1) count += hist[++v]
          dst.data[(y * src.cols + x) * n + c] = v
          if (x + 1 < src.cols) {
            column(x - radius, -1)
            column(x + radius + 1, 1)
          }
        }
      }
  } else {
    check(ksize <= 5, "Select a 3 or 5 pixel median kernel for this depth")
    const window = new Float64Array(ksize * ksize)
    for (let y = 0; y < src.rows; y++)
      for (let x = 0; x < src.cols; x++)
        for (let c = 0; c < n; c++) {
          let p = 0
          for (let j = -radius; j <= radius; j++)
            for (let i = -radius; i <= radius; i++) {
              const sy = borderInterpolate(y + j, src.rows, BORDER_REPLICATE),
                sx = borderInterpolate(x + i, src.cols, BORDER_REPLICATE)
              window[p++] = src.data[(sy * src.cols + sx) * n + c]
            }
          dst.data[(y * src.cols + x) * n + c] = window.sort()[window.length >> 1]
        }
  }
  return dst
}

function derivative(order: number, size: number) {
  if (size === 1 && order) size = 3
  integer(order, "derivative order", 0, size - 1)
  // Repeated convolution of [1,1] and [-1,1] gives the Sobel coefficients.
  let coefficients = [1]
  for (let i = 1; i < size; i++) {
    const next = Array<number>(i + 1).fill(0),
      sign = i <= order ? -1 : 1
    for (let k = 0; k < i; k++) {
      next[k] += sign * coefficients[k]
      next[k + 1] += coefficients[k]
    }
    coefficients = next
  }
  return coefficients
}
export function Sobel(
  src: Mat,
  ddepth: number,
  dx: number,
  dy: number,
  ksize = 3,
  scale = 1,
  delta = 0,
  borderType = BORDER_DEFAULT,
) {
  check(
    [1, 3, 5, 7].includes(ksize) && dx + dy > 0,
    "Expected Sobel size 1, 3, 5 or 7 and a positive derivative order",
  )
  return separable(src, ddepth, derivative(dx, ksize), derivative(dy, ksize), scale, delta, borderType)
}
export function Scharr(
  src: Mat,
  ddepth: number,
  dx: number,
  dy: number,
  scale = 1,
  delta = 0,
  borderType = BORDER_DEFAULT,
) {
  check(
    (dx === 1 && dy === 0) || (dx === 0 && dy === 1),
    "Scharr requires a first derivative in one direction",
  )
  const smooth = [3, 10, 3],
    diff = [-1, 0, 1]
  return separable(src, ddepth, dx ? diff : smooth, dy ? diff : smooth, scale, delta, borderType)
}
export function Laplacian(
  src: Mat,
  ddepth: number,
  ksize = 1,
  scale = 1,
  delta = 0,
  borderType = BORDER_DEFAULT,
) {
  const x = Sobel(src, CV_64F, 2, 0, ksize, 1, 0, borderType),
    y = Sobel(src, CV_64F, 0, 2, ksize, 1, 0, borderType)
  const dst = output(src, ddepth)
  for (let i = 0; i < src.data.length; i++)
    dst.data[i] = cast((x.data[i] + y.data[i]) * scale + delta, dst.depth())
  return dst
}
