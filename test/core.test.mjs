import { test } from "node:test"
import assert from "node:assert/strict"
import cv, { cv as named, Mat } from "opencv-typescript"

const values = (m) => Array.from(m.data)
test("canvas transfers respect byte offsets and own the converted pixels", () => {
  const bytes = new Uint8ClampedArray([99, 7, 8, 9, 0, 4, 5, 6, 128, 88])
  const mat = cv.fromImageData({ width: 2, height: 1, data: bytes.subarray(1, 9) })
  bytes.fill(0)
  assert.deepEqual(values(mat), [9, 8, 7, 0, 6, 5, 4, 128])
  const copy = cv.toImageData(mat)
  mat.setTo(0)
  assert.deepEqual(copy.data, Uint8ClampedArray.of(7, 8, 9, 0, 4, 5, 6, 128))
  assert.throws(() => cv.fromImageData({ width: 2, height: 1, data: bytes }))
  assert.throws(() => cv.fromImageData({ width: 0, height: 0, data: bytes.subarray(0, 0) }))
})
test("exports, numeric types and contiguous per-pixel channel layout", () => {
  assert.equal(cv, named)
  assert.equal(cv.Mat, Mat)
  for (const [depth, ctor] of [
    Uint8Array,
    Int8Array,
    Uint16Array,
    Int16Array,
    Int32Array,
    Float32Array,
    Float64Array,
  ].entries()) {
    const image = new Mat(2, 3, cv.CV_MAKETYPE(depth, 3), [1, 2, 3])
    assert.ok(image.data instanceof ctor)
    assert.equal(image.depth(), depth)
    assert.equal(image.channels(), 3)
    assert.deepEqual(image.size(), { width: 3, height: 2 })
    assert.equal(image.total(), 6)
    assert.deepEqual(image.pixel(1, 2), [1, 2, 3])
    image.set(1, 2, [8, 9, 10])
    assert.equal(image.at(1, 2, 1), 9)
    assert.equal(image.data[17], 10)
  }
  assert.equal(new Mat().empty(), true)
  assert.deepEqual(values(Mat.eye(2, 3)), [1, 0, 0, 0, 1, 0])
})
test("matrix constructors, clones, channels and crops own their data", () => {
  const data = Uint8Array.from({ length: 18 }, (_, i) => i)
  const m = Mat.fromArray(2, 3, cv.CV_8UC3, data)
  const copy = m.clone(),
    crop = m.roi(new cv.Rect(1, 0, 2, 2)),
    planes = cv.split(m)
  m.setTo(0)
  assert.deepEqual(values(copy), [...data])
  assert.deepEqual(values(crop), [3, 4, 5, 6, 7, 8, 12, 13, 14, 15, 16, 17])
  assert.deepEqual(values(planes[1]), [1, 4, 7, 10, 13, 16])
  assert.deepEqual(values(cv.merge(planes)), [...data])
  data.fill(99)
  assert.equal(copy.at(0, 0), 0)
})
test("rounding, saturation and scaled arithmetic", () => {
  const m = cv.matFromArray(1, 6, cv.CV_64F, [-15, 0.5, 1.5, 2.5, 254.6, 256])
  assert.deepEqual(values(m.convertTo(cv.CV_8U)), [0, 0, 2, 2, 255, 255])
  assert.deepEqual(values(cv.convertScaleAbs(m)), [15, 0, 2, 2, 255, 255])
  const a = new Mat(1, 1, cv.CV_8UC3, [4, 10, 255]),
    b = new Mat(1, 1, cv.CV_8UC3, [10, 0, 5])
  assert.deepEqual(values(cv.add(a, b)), [14, 10, 255])
  assert.deepEqual(values(cv.subtract(a, b)), [0, 10, 250])
  assert.deepEqual(values(cv.absdiff(a, b)), [6, 10, 250])
  assert.deepEqual(values(cv.addWeighted(a, 0.5, b, 0.5, 1)), [8, 6, 131])
  assert.deepEqual(values(cv.multiply(a, b, 0.5)), [20, 0, 255])
  assert.deepEqual(values(cv.divide(a, b, 5)), [2, 0, 255])
  assert.deepEqual(values(cv.normalize(a, 5, 50, cv.NORM_MINMAX)), [5, 6, 50])
  assert.equal(cv.norm(a, b, cv.NORM_INF), 250)
  assert.equal(cv.norm(a, cv.NORM_L1), 269)
  assert.equal(cv.norm(a, cv.NORM_L2SQR), 65141)
})
test("masks, inclusive bounds, channel statistics and bitwise operations", () => {
  const m = Mat.fromArray(1, 3, cv.CV_8UC2, [1, 2, 4, 9, 5, 6])
  const mask = cv.inRange(m, [1, 2], [5, 6])
  assert.deepEqual(values(mask), [255, 0, 255])
  assert.deepEqual(cv.meanStdDev(m, mask), { mean: [3, 4], stddev: [2, 2] })
  assert.deepEqual(cv.mean(m, new Mat(1, 3)), [0, 0])
  assert.deepEqual(values(cv.bitwise_and(m, 3, mask)), [1, 2, 0, 0, 1, 2])
  assert.deepEqual(values(cv.bitwise_or(mask, 1)), [255, 1, 255])
  assert.deepEqual(values(cv.bitwise_not(mask)), [0, 255, 0])
  assert.deepEqual(values(cv.bitwise_xor(mask, mask)), [0, 0, 0])
  assert.deepEqual(values(m.clone().setTo(9, mask)), [9, 9, 4, 9, 9, 9])
  assert.deepEqual(cv.findNonZero(mask), [
    { x: 0, y: 0 },
    { x: 2, y: 0 },
  ])
  assert.equal(cv.countNonZero(mask), 2)
  assert.deepEqual([...cv.calcHist(m, 1, 3, [0, 9])], [1, 0, 1])
  assert.deepEqual(cv.minMaxLoc(mask), {
    minVal: 0,
    maxVal: 255,
    minLoc: { x: 1, y: 0 },
    maxLoc: { x: 0, y: 0 },
  })
  const empty = cv.minMaxLoc(mask, new Mat(1, 3))
  assert.deepEqual(empty.minLoc, { x: -1, y: -1 })
  assert.deepEqual(empty.maxLoc, { x: -1, y: -1 })
})
test("BGR, RGBA, gray and hue conversion", () => {
  const bgr = Mat.fromArray(1, 4, cv.CV_8UC3, [0, 0, 255, 0, 255, 0, 255, 0, 0, 80, 80, 80])
  assert.deepEqual(values(cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)), [76, 150, 29, 80])
  const hsv = cv.cvtColor(bgr, cv.COLOR_BGR2HSV)
  assert.deepEqual(values(hsv), [0, 255, 255, 60, 255, 255, 120, 255, 255, 0, 0, 80])
  assert.deepEqual(values(cv.cvtColor(hsv, cv.COLOR_HSV2BGR)), values(bgr))
  const rgba = { width: 1, height: 1, data: new Uint8ClampedArray([50, 70, 90, 11]) }
  const mat = cv.fromImageData(rgba)
  assert.deepEqual(values(mat), [90, 70, 50, 11])
  assert.deepEqual(cv.toImageData(mat), rgba)
  assert.deepEqual(values(cv.cvtColor(new Mat(1, 1, cv.CV_16U, 72), cv.COLOR_GRAY2BGRA)), [72, 72, 72, 65535])
})
test("invalid shapes, coordinates and mismatched operands fail early", () => {
  const a = new Mat(2, 2)
  for (const fn of [
    () => new Mat(0, 2),
    () => new Mat(2, -1),
    () => new Mat(3, 3, 7),
    () => new Mat(1e7, 1e7),
    () => a.at(-1, 0),
    () => a.at(1, 0, 1),
    () => a.set(1, 2, 22),
    () => a.roi({ x: 1, y: 1, width: 2, height: 1 }),
    () => cv.matFromArray(1, 2, 0, [1]),
    () => cv.add(a, new Mat(3, 2)),
    () => cv.add(a, new Mat(2, 2, cv.CV_16S)),
    () => a.setTo(1, new Mat(2, 2, cv.CV_8UC3)),
    () => cv.cvtColor(a, cv.COLOR_BGR2GRAY),
    () => cv.cvtColor(a, 999),
    () => cv.countNonZero(new Mat(2, 2, cv.CV_8UC3)),
    () => cv.merge([]),
    () => cv.calcHist(a, 1),
    () => cv.LUT(a, []),
  ])
    assert.throws(fn, RangeError)
})

test("single-column extrema and norm overloads", () => {
  const column = cv.matFromArray(2, 1, cv.CV_32F, [3, 4])
  const mask = new cv.Mat(2, 1)
  assert.deepEqual(cv.minMaxLoc(column, mask), {
    minVal: 0,
    maxVal: 0,
    minLoc: { x: -1, y: -1 },
    maxLoc: { x: -1, y: -1 },
  })
  assert.equal(cv.norm(column), 5)
  assert.equal(cv.norm(column, column.clone()), 0)
  assert.equal(cv.normalize(column, 10).at(1, 0), 8)
  assert.equal(cv.norm(cv.normalize(new cv.Mat(2, 2))), 0)
  assert.deepEqual(cv.minMaxLoc(column.setTo(Infinity)).minLoc, { x: 0, y: 0 })
})
