import { Mat, CV_8U, CV_32F, check, integer, requireImage } from "./mat.js"

export const TM_SQDIFF = 0,
  TM_SQDIFF_NORMED = 1,
  TM_CCORR = 2,
  TM_CCORR_NORMED = 3,
  TM_CCOEFF = 4,
  TM_CCOEFF_NORMED = 5

/** Dense sliding-window scores. Each location denotes the template's top-left pixel. */
export function matchTemplate(image: Mat, templ: Mat, method = TM_CCOEFF_NORMED) {
  requireImage(image)
  requireImage(templ)
  check(
    image.type() === templ.type() && (image.depth() === CV_8U || image.depth() === CV_32F),
    "Expected matching 8U or 32F inputs",
  )
  check(templ.rows <= image.rows && templ.cols <= image.cols, "Template must fit inside the image")
  integer(method, "matching method", 0, 5)
  const out = new Mat(image.rows - templ.rows + 1, image.cols - templ.cols + 1, CV_32F)
  const n = image.channels(),
    area = templ.total(),
    width = n * templ.cols
  const centered = method >= TM_CCOEFF,
    normalized = method % 2 === 1
  const means = new Float64Array(n),
    sums = new Float64Array(n)
  if (centered) {
    for (let i = 0; i < templ.data.length; i++) means[i % n] += templ.data[i]
    for (let c = 0; c < n; c++) means[c] /= area
  }
  const pattern = new Float64Array(templ.data.length)
  let energy = 0
  for (let i = 0; i < pattern.length; i++) {
    const t = templ.data[i] - means[i % n]
    energy += t * t
    pattern[i] = t
  }
  if (method === TM_CCOEFF_NORMED && energy < Number.EPSILON) return out.setTo(1)
  for (let y = 0; y < out.rows; y++)
    for (let x = 0; x < out.cols; x++) {
      let sum = 0,
        power = 0
      sums.fill(0)
      for (let j = 0; j < templ.rows; j++) {
        const start = ((y + j) * image.cols + x) * n
        for (let k = 0; k < width; k++) {
          const pixel = image.data[start + k],
            t = pattern[j * width + k]
          sum += method <= TM_SQDIFF_NORMED ? (pixel - t) ** 2 : pixel * t
          if (normalized) {
            power += pixel * pixel
            if (centered) sums[k % n] += pixel
          }
        }
      }
      if (normalized) {
        if (centered) for (const total of sums) power -= (total * total) / area
        const divisor = Math.sqrt(energy * Math.max(0, power))
        sum = divisor ? Math.min(1, Math.max(-1, sum / divisor)) : method === TM_SQDIFF_NORMED ? 1 : 0
      }
      out.data[y * out.cols + x] = sum
    }
  return out
}
