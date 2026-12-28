import { execFileSync } from "node:child_process"
import { existsSync } from "node:fs"
import { fileURLToPath } from "node:url"
import assert from "node:assert/strict"
import cv from "opencv-typescript"

const localPython = fileURLToPath(
  new URL(
    process.platform === "win32" ? "../.venv/Scripts/python.exe" : "../.venv/bin/python",
    import.meta.url,
  ),
)
const python = process.env.PYTHON || (existsSync(localPython) ? localPython : "python3")
const reference = JSON.parse(
  execFileSync(python, [fileURLToPath(new URL("fixtures.py", import.meta.url))], {
    maxBuffer: 64 * 1024 * 1024,
    encoding: "utf8",
  }),
)
let comparisons = 0,
  failures = 0
for (const { rows, cols, data, expected } of reference.samples) {
  const bgr = cv.matFromArray(rows, cols, cv.CV_8UC3, data)
  const src = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)
  const { threshold, dst: mask } = cv.threshold(src, 0, 255, cv.THRESH_OTSU)
  const cross = cv.getStructuringElement(cv.MORPH_CROSS, 3)
  const affine = cv.matFromArray(2, 3, cv.CV_64F, [1, 0, 2.5, 0, 1, -1.25])
  const shear = cv.matFromArray(2, 3, cv.CV_64F, [1.45, 0.35, -0.38, -0.4, 0.89, 2.675])
  const gray16 = src.convertTo(cv.CV_16U, 257)
  const proj = cv.matFromArray(3, 3, cv.CV_64F, [1, 0.2, 1, 0.3, 1, 2, 0.002, 0.01, 1])
  const target = new cv.Size(17, 13)
  const actual = {
    rotate: cv.rotate(bgr, cv.ROTATE_90_CLOCKWISE),
    resizeNearest: cv.resize(src, target, cv.INTER_NEAREST),
    resizeLinear: cv.resize(src, target, cv.INTER_LINEAR),
    resizeCubic: cv.resize(src, target, cv.INTER_CUBIC),
    areaColor: cv.resize(bgr, target, cv.INTER_AREA),
    area16: cv.resize(gray16, target, cv.INTER_AREA),
    warp: cv.warpAffine(src, affine, src.size()),
    warp16: cv.warpAffine(gray16, shear, src.size(), cv.INTER_LINEAR),
    warpCubic16: cv.warpAffine(gray16, shear, src.size(), cv.INTER_CUBIC, cv.BORDER_REFLECT_101),
    perspective: cv.warpPerspective(src, proj, src.size()),
    eigen: cv.cornerMinEigenVal(src, 3),
    harris: cv.cornerHarris(src, 3, 3, 0.04),
    labels4: cv.connectedComponents(mask, 4).labels,
    labels8: cv.connectedComponents(mask, 8).labels,
    match: cv.matchTemplate(
      bgr,
      bgr.roi({ x: 0, y: 0, width: Math.min(cols, 4), height: Math.min(rows, 5) }),
    ),
    gray: src,
    hsv: cv.cvtColor(bgr, cv.COLOR_BGR2HSV),
    equalize: cv.equalizeHist(src),
    blur: cv.blur(bgr, { width: 5, height: 3 }),
    gaussian: cv.GaussianBlur(src, 5),
    gaussianSigma: cv.GaussianBlur(src, { width: 7, height: 5 }, 1.23, 1.8),
    gaussian16: cv.GaussianBlur(gray16, 11, 2.3),
    median: cv.medianBlur(bgr, 5),
    sobel: cv.Sobel(src, cv.CV_16S, 1, 0, 5),
    scharr: cv.Scharr(src, cv.CV_32F, 0, 1),
    laplacian: cv.Laplacian(src, cv.CV_16S, 3),
    canny: cv.Canny(src, 80, 180),
    cannyColor: cv.Canny(bgr, 140, 300, 3, true),
    canny5: cv.Canny(src, 260, 750, 5),
    canny7: cv.Canny(src, 1300, 3100, 7),
    otsu: mask,
    cutoff: [threshold],
    adaptive: cv.adaptiveThreshold(src, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY, 5, 2),
    adaptiveGaussian: cv.adaptiveThreshold(
      src,
      255,
      cv.ADAPTIVE_THRESH_GAUSSIAN_C,
      cv.THRESH_BINARY_INV,
      7,
      3,
    ),
    open: cv.morphologyEx(mask, cv.MORPH_OPEN, cross),
    gradient: cv.morphologyEx(bgr, cv.MORPH_GRADIENT, cross, 2),
    integral: cv.integral(src),
    range: cv.inRange(bgr, [30, 25, 80], [180, 245, 200]),
    reflect: cv.copyMakeBorder(src, 3, 1, 4, 2, cv.BORDER_REFLECT_101),
  }
  assert.deepEqual(Object.keys(actual).sort(), Object.keys(expected).sort())
  for (const [name, result] of Object.entries(actual)) {
    const a = result instanceof cv.Mat ? result.data : result,
      b = expected[name]
    assert.equal(a.length, b.length, name)
    const tolerance = { resizeLinear: 1, resizeCubic: 1, eigen: 1e-6, harris: 1e-6, match: 5e-6 }[name] ?? 0
    const index = b.findIndex((v, i) => !(Math.abs(a[i] - v) <= tolerance))
    if (index >= 0) {
      const count = b.filter((v, i) => Math.abs(a[i] - v) > tolerance).length
      console.error({ name, rows, cols, index, actual: a[index], expected: b[index], count })
      failures++
    }
    comparisons++
  }
}
for (const { data, method, cases } of reference.contours) {
  const src = cv.matFromArray(13, 17, cv.CV_8U, data)
  for (const { mode, points, hierarchy } of cases) {
    const found = cv.findContours(src, mode, method)
    assert.deepEqual(
      found.contours.map((path) => path.map(({ x, y }) => [x, y])),
      points,
    )
    assert.deepEqual(found.hierarchy, hierarchy)
    comparisons++
  }
}
const geometry = reference.geometry
const grid = cv.matFromArray(geometry.rows, geometry.cols, cv.CV_8U, geometry.data)
for (const { width, height, expected } of geometry.areas) {
  const dst = cv.resize(grid, { width, height }, cv.INTER_AREA)
  assert.deepEqual([...dst.data], expected, `area resize to ${width} × ${height}`)
  comparisons++
}
for (const { matrix, method, expected } of geometry.warps) {
  const affine = cv.matFromArray(2, 3, cv.CV_64F, matrix)
  const dst = cv.warpAffine(grid, affine, grid.size(), method)
  assert.deepEqual([...dst.data], expected, `warpAffine method ${method}, matrix ${matrix}`)
  comparisons++
}
assert.equal(failures, 0)
console.log(comparisons + " comparisons passed against OpenCV " + reference.version)
