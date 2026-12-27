import { Mat, CV_8U, CV_16S, check, requireImage } from "./mat.js"
import { BORDER_REPLICATE } from "./border.js"
import { Sobel } from "./filters.js"

/** Gradient thinning followed by 8-connected hysteresis. */
export function Canny(
  src: Mat,
  threshold1: number,
  threshold2: number,
  apertureSize = 3,
  L2gradient = false,
) {
  requireImage(src, undefined, CV_8U)
  check([3, 5, 7].includes(apertureSize), "Expected Canny aperture 3, 5 or 7")
  check(Number.isFinite(threshold1) && Number.isFinite(threshold2), "Expected finite edge thresholds")
  const scale = apertureSize === 7 ? 1 / 16 : 1
  function cutoff(value: number) {
    const t = value * scale
    return Math.floor(L2gradient && t > 0 ? Math.min(32767, t) ** 2 : t)
  }
  const low = cutoff(Math.min(threshold1, threshold2)),
    high = cutoff(Math.max(threshold1, threshold2))
  const gx = Sobel(src, CV_16S, 1, 0, apertureSize, scale, 0, BORDER_REPLICATE).data
  const gy = Sobel(src, CV_16S, 0, 1, apertureSize, scale, 0, BORDER_REPLICATE).data
  const stride = src.cols + 2,
    n = src.channels()
  const mag = new Float64Array((src.rows + 2) * stride)
  const directions = new Int8Array(mag.length)
  for (let y = 0; y < src.rows; y++)
    for (let x = 0; x < src.cols; x++) {
      const idx = (y + 1) * stride + x + 1,
        offset = (y * src.cols + x) * n
      for (let c = 0; c < n; c++) {
        const dx = gx[offset + c],
          dy = gy[offset + c],
          ax = Math.abs(dx),
          ay = Math.abs(dy)
        const m = L2gradient ? dx * dx + dy * dy : ax + ay
        if (m <= mag[idx]) continue
        mag[idx] = m
        // Compare to the fixed-point tangents of 22.5 and 67.5 degrees.
        directions[idx] = ay * 32768 < ax * 13573 ? 0 : ay * 32768 > ax * 79109 ? 1 : dx * dy < 0 ? -2 : 2
      }
    }
  const flags = new Uint8Array(mag.length),
    stack = new Int32Array(src.total())
  let top = 0
  for (let y = 1; y <= src.rows; y++)
    for (let x = 1; x <= src.cols; x++) {
      const i = y * stride + x,
        m = mag[i],
        d = directions[i]
      if (m <= low) continue
      const step = d === 0 ? 1 : d === 1 ? stride : stride + Math.sign(d)
      if (m <= mag[i - step] || m < mag[i + step] || (Math.abs(d) === 2 && m === mag[i + step])) continue
      if (m > high) {
        flags[i] = 255
        stack[top++] = i
      } else flags[i] = 1
    }
  const neighbors = [-stride - 1, -stride, -stride + 1, -1, 1, stride - 1, stride, stride + 1]
  while (top) {
    const i = stack[--top]
    for (const delta of neighbors)
      if (flags[i + delta] === 1) {
        flags[i + delta] = 255
        stack[top++] = i + delta
      }
  }
  const dst = new Mat(src.rows, src.cols, CV_8U)
  for (let y = 0; y < src.rows; y++)
    for (let x = 0; x < src.cols; x++) {
      if (flags[(y + 1) * stride + x + 1] === 255) dst.data[y * src.cols + x] = 255
    }
  return dst
}
