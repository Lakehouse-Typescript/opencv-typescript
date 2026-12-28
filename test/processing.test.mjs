import { test } from "node:test"
import assert from "node:assert/strict"
import cv from "opencv-typescript"

const mat = (h, w, values, type = cv.CV_8U) => cv.matFromArray(h, w, type, values)
const flat = (m) => [...m.data]
const row = mat(1, 3, [1, 2, 3])
test("all border policies extrapolate across multiple periods", () => {
  for (const [mode, expected] of [
    [cv.BORDER_REFLECT_101, [1, 2, 3, 2, 1, 2, 3, 2, 1, 2, 3]],
    [cv.BORDER_REFLECT, [3, 3, 2, 1, 1, 2, 3, 3, 2, 1, 1]],
    [cv.BORDER_WRAP, [3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1]],
    [cv.BORDER_CONSTANT, [99, 99, 99, 99, 1, 2, 3, 99, 99, 99, 99]],
    [cv.BORDER_REPLICATE, [1, 1, 1, 1, 1, 2, 3, 3, 3, 3, 3]],
  ])
    assert.deepEqual(flat(cv.copyMakeBorder(row, 0, 0, 4, 4, mode, 99)), expected)
  assert.deepEqual(flat(cv.copyMakeBorder(new cv.Mat(1, 1, 0, 5), 2, 1, 1, 3)), Array(20).fill(5))
})
test("correlation, separable filters and signed derivatives preserve precision", () => {
  const k = mat(1, 3, [-1, 0, 1], cv.CV_32F)
  assert.deepEqual(flat(cv.filter2D(row, cv.CV_16S, k, 1)), [1, 3, 1])
  assert.deepEqual(flat(cv.sepFilter2D(row, cv.CV_16S, k, cv.Mat.ones(1, 1))), [0, 2, 0])
  assert.deepEqual(flat(cv.Sobel(row, cv.CV_16S, 1, 0)), [0, 8, 0])
  assert.deepEqual(flat(cv.Scharr(row, cv.CV_16S, 1, 0)), [0, 32, 0])
  assert.deepEqual(flat(cv.Laplacian(row, cv.CV_16S)), [2, 0, -2])
  assert.deepEqual(flat(cv.integral(row)), [0, 0, 0, 0, 0, 1, 3, 6])
  assert.deepEqual(flat(cv.blur(row, 3)), [2, 2, 2])
  assert.deepEqual(flat(cv.getGaussianKernel(3, 0)), [0.25, 0.5, 0.25])
  assert.deepEqual(flat(cv.GaussianBlur(row, 3)), [2, 2, 3])
  assert.deepEqual(flat(cv.GaussianBlur(row, 0, 1)), flat(cv.GaussianBlur(row, 7, 1)))
})
test("sliding box sums agree with direct convolution for every border mode", () => {
  const data = Array.from({ length: 36 }, (_, i) => ((i * 43) % 257) - 80)
  for (const type of [cv.CV_8UC3, cv.CV_16SC3, cv.CV_32FC3]) {
    const src = mat(3, 4, data, type)
    for (const [width, height] of [
      [1, 1],
      [4, 2],
      [9, 7],
      [1, 6],
    ]) {
      const kernel = cv.Mat.ones(height, width, cv.CV_64F)
      for (let border = 0; border <= 4; border++) {
        const sum = cv.filter2D(src, cv.CV_64F, kernel, 0, border)
        const size = { width, height }
        assert.deepEqual(flat(cv.boxFilter(src, cv.CV_64F, size, false, border)), flat(sum))
        assert.deepEqual(flat(cv.blur(src, size, border)), flat(sum.convertTo(type, 1 / (width * height))))
      }
    }
  }
})
test("median filters reject isolated noise and use replicated borders", () => {
  const a = mat(3, 3, [4, 4, 4, 4, 255, 4, 4, 4, 4])
  for (const depth of [cv.CV_8U, cv.CV_32F])
    assert.deepEqual(flat(cv.medianBlur(a.convertTo(depth), 3)), Array(9).fill(4))
  assert.deepEqual(flat(cv.medianBlur(row, 5)), [1, 2, 3])
  assert.equal(a.at(1, 1), 255)
})
test("threshold boundaries, Otsu, histogram equalization and adaptive thresholds", () => {
  const modes = [
    [0, 0, 9],
    [9, 9, 0],
    [1, 2, 2],
    [0, 0, 3],
    [1, 2, 0],
  ]
  modes.forEach((values, type) => assert.deepEqual(flat(cv.threshold(row, 2.9, 9, type).dst), values))
  const a = mat(1, 4, [5, 5, 180, 180])
  const result = cv.threshold(a, 0, 255, cv.THRESH_OTSU | cv.THRESH_BINARY_INV)
  assert.equal(result.threshold, 5)
  assert.deepEqual(flat(result.dst), [255, 255, 0, 0])
  assert.equal(cv.threshold(a.convertTo(cv.CV_16U, 100), 0, 65535, cv.THRESH_OTSU).threshold, 500)
  assert.deepEqual(flat(cv.equalizeHist(a)), [0, 0, 255, 255])
  assert.deepEqual(flat(cv.equalizeHist(new cv.Mat(1, 1, 0, 3))), [3])
  for (const method of [cv.ADAPTIVE_THRESH_MEAN_C, cv.ADAPTIVE_THRESH_GAUSSIAN_C]) {
    const b = new cv.Mat(5, 5, 0, 55)
    assert.equal(cv.countNonZero(cv.adaptiveThreshold(b, 255, method, cv.THRESH_BINARY, 3, 1)), 25)
    assert.equal(cv.countNonZero(cv.adaptiveThreshold(b, 255, method, cv.THRESH_BINARY, 3, 0)), 0)
  }
})
test("morphology handles sparse kernels, neutral borders and repeated passes", () => {
  const impulse = new cv.Mat(7, 7).set(3, 3, 255)
  const cross = cv.getStructuringElement(cv.MORPH_CROSS, 3)
  assert.deepEqual(flat(cross), [0, 1, 0, 1, 1, 1, 0, 1, 0])
  assert.deepEqual(flat(cv.getStructuringElement(cv.MORPH_ELLIPSE, 3)), flat(cross))
  const square = cv.dilate(impulse)
  assert.equal(cv.countNonZero(cv.dilate(impulse, cross, 2)), 13)
  assert.deepEqual(flat(cv.erode(square)), flat(impulse))
  assert.equal(cv.countNonZero(cv.erode(cv.Mat.ones(5, 5))), 25)
  assert.equal(cv.countNonZero(cv.morphologyEx(impulse, cv.MORPH_OPEN)), 0)
  assert.equal(cv.countNonZero(cv.morphologyEx(impulse, cv.MORPH_TOPHAT)), 1)
  assert.equal(cv.countNonZero(cv.morphologyEx(square, cv.MORPH_GRADIENT)), 24)
  const hole = cv.bitwise_not(impulse)
  assert.equal(cv.countNonZero(cv.morphologyEx(hole, cv.MORPH_CLOSE)), 49)
  assert.equal(cv.countNonZero(cv.morphologyEx(hole, cv.MORPH_BLACKHAT)), 1)
})
test("rectangular morphology agrees with the same footprint in a sparse mask", () => {
  const pixels = Array.from({ length: 60 }, (_, i) => ((i * 47) % 113) - 34)
  for (const type of [cv.CV_8UC3, cv.CV_16SC3, cv.CV_64FC3]) {
    const src = mat(4, 5, pixels, type)
    if (type === cv.CV_64FC3) src.data.set([NaN, 0, -0, 1, -0, 0, Infinity, -Infinity])
    const original = flat(src)
    for (const [width, height] of [
      [1, 1],
      [1, 4],
      [2, 1],
      [3, 3],
      [4, 2],
      [9, 6],
    ]) {
      const rect = new cv.Mat(height, width, cv.CV_8U, 17)
      // A zero frame keeps the anchor and active pixels at the same offsets.
      const mask = cv.copyMakeBorder(rect, 1, 1, 1, 1, cv.BORDER_CONSTANT)
      for (const operation of [cv.dilate, cv.erode])
        for (const iterations of [0, 1, 3]) {
          const expected = flat(operation(src, mask, iterations))
          const result = operation(src, rect, iterations)
          assert.deepEqual(flat(result), expected)
          assert.notEqual(result.data, src.data)
          if (width === height) assert.deepEqual(flat(operation(src, width, iterations)), expected)
        }
    }
    assert.deepEqual(flat(src), original)
  }
})
test("Canny suppresses tied responses and orders the two thresholds", () => {
  const img = new cv.Mat(12, 9)
  cv.rectangle(img, { x: 4, y: 0 }, { x: 8, y: 11 }, 255, cv.FILLED)
  for (const l2 of [true, false]) {
    const edge = cv.Canny(img, 100, 20, 3, l2)
    assert.deepEqual(
      cv.findNonZero(edge),
      Array.from({ length: 12 }, (_, y) => ({ x: 3, y })),
    )
  }
  assert.equal(cv.countNonZero(cv.Canny(img, 1200, 1500)), 0)
})
test("invalid filter configurations produce actionable errors", () => {
  for (const fn of [
    () => cv.GaussianBlur(row, 2),
    () => cv.GaussianBlur(row, 0, 2 ** 32),
    () => cv.medianBlur(row, 0),
    () => cv.threshold(row, 0, 1, 6),
    () => cv.adaptiveThreshold(row, 255, 0, 0, 4, 0),
    () => cv.dilate(row, new cv.Mat(2, 2)),
    () => cv.Canny(row, 0, 255, 9),
    () => cv.Sobel(row, -1, 0, 0),
    () => cv.getGaussianKernel(0, 1),
  ]) {
    assert.throws(fn, RangeError)
  }
})

test("Canny keeps weak responses connected to strong edges and drops isolated ones", () => {
  const src = new cv.Mat(24, 28)
  cv.rectangle(src, { x: 5, y: 0 }, { x: 11, y: 23 }, 25, cv.FILLED)
  cv.rectangle(src, { x: 5, y: 0 }, { x: 11, y: 9 }, 210, cv.FILLED)
  cv.rectangle(src, { x: 20, y: 0 }, { x: 25, y: 23 }, 25, cv.FILLED)
  const edges = cv.Canny(src, 40, 200)
  assert.equal(edges.at(20, 4), 255)
  assert.equal(edges.at(20, 19), 0)
  assert.equal(cv.Canny(src, 40, 80).at(20, 19), 255)
  assert.throws(() => cv.borderInterpolate(2, 0, cv.BORDER_WRAP), RangeError)
})
