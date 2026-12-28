import { test } from "node:test"
import assert from "node:assert/strict"
import cv from "opencv-typescript"

const a = cv.matFromArray(2, 3, 0, [1, 2, 3, 4, 5, 6])
const flat = (m) => [...m.data]
test("flip, transpose and rotations preserve pixel order", () => {
  assert.deepEqual(flat(cv.flip(a, 1)), [3, 2, 1, 6, 5, 4])
  assert.deepEqual(flat(cv.flip(a, 0)), [4, 5, 6, 1, 2, 3])
  assert.deepEqual(flat(cv.transpose(a)), [1, 4, 2, 5, 3, 6])
  assert.deepEqual(flat(cv.rotate(a, cv.ROTATE_90_CLOCKWISE)), [4, 1, 5, 2, 6, 3])
  assert.deepEqual(flat(cv.rotate(a, cv.ROTATE_90_COUNTERCLOCKWISE)), [3, 6, 2, 5, 1, 4])
  assert.deepEqual(flat(cv.rotate(a, cv.ROTATE_180)), [6, 5, 4, 3, 2, 1])
})
test("resize uses pixel centers and fractional area overlap", () => {
  const row = cv.matFromArray(1, 2, 0, [0, 100])
  const size = new cv.Size(4, 1)
  assert.deepEqual(flat(cv.resize(row, size, cv.INTER_NEAREST)), [0, 0, 100, 100])
  assert.deepEqual(flat(cv.resize(row, size)), [0, 25, 75, 100])
  assert.deepEqual(flat(cv.resize(row, row.size(), cv.INTER_CUBIC)), [0, 100])
  const avg = cv.resize(a.convertTo(cv.CV_32F), { width: 2, height: 1 }, cv.INTER_AREA)
  assert.ok(Math.abs(avg.at(0, 0) - 17 / 6) < 1e-6)
  assert.ok(Math.abs(avg.at(0, 1) - 25 / 6) < 1e-6)
  assert.throws(() => cv.resize(row, new cv.Size()), RangeError)
})
test("area resize uses both axes when one grows and the other shrinks", () => {
  const src = cv.matFromArray(2, 3, cv.CV_8U, [0, 127, 255, 2, 128, 255])
  assert.deepEqual(flat(cv.resize(src, new cv.Size(1, 4), cv.INTER_AREA)), [85, 85, 86, 86])
  assert.deepEqual(flat(cv.resize(src, new cv.Size(2, 3), cv.INTER_AREA)), [42, 212, 43, 212, 44, 213])
  assert.deepEqual(flat(cv.resize(src, new cv.Size(5, 1), cv.INTER_AREA)), [1, 43, 128, 212, 255])
})
test("area reduction rounds integer half values in the 2 × 2 kernel", () => {
  const size = new cv.Size(1, 1)
  for (const depth of [cv.CV_8U, cv.CV_16U, cv.CV_16S, cv.CV_32F, cv.CV_64F]) {
    const image = cv.matFromArray(2, 2, depth, [0, 0, 2, 0])
    const result = cv.resize(image, size, cv.INTER_AREA)
    assert.equal(result.at(0, 0), depth < cv.CV_32F ? 1 : 0.5)
  }
  const pair = cv.matFromArray(2, 2, cv.CV_8UC2, [0, 0, 0, 0, 2, 6, 0, 0])
  assert.deepEqual(flat(cv.resize(pair, size, cv.INTER_AREA)), [0, 2])
})
test("cubic warps preserve constant colors at reflected edges", () => {
  const image = new cv.Mat(6, 8, cv.CV_8UC3, [45, 112, 245])
  const m = cv.getRotationMatrix2D({ x: 4, y: 3 }, 17, 1.25)
  const result = cv.warpAffine(image, m, image.size(), cv.INTER_CUBIC, cv.BORDER_REFLECT_101)
  assert.deepEqual(flat(result), flat(image))
})
test("half-pixel affine shifts preserve the nearest sample and border", () => {
  const row = cv.matFromArray(1, 3, cv.CV_8U, [3, 128, 255])
  const transform = cv.matFromArray(2, 3, cv.CV_64F, [1, 0, 0.5, 0, 1, 0])
  const size = new cv.Size(4, 1)
  assert.deepEqual(flat(cv.warpAffine(row, transform, size, cv.INTER_NEAREST)), [3, 128, 255, 0])
  assert.deepEqual(flat(cv.warpAffine(row, transform, size, cv.WARP_INVERSE_MAP)), [128, 255, 0, 0])
})
test("affine translation keeps its direction across pixel types", () => {
  const shift = cv.matFromArray(2, 3, cv.CV_64F, [1, 0, 1, 0, 1, 0])
  for (const type of [cv.CV_8U, cv.CV_64F, cv.CV_64FC3, cv.CV_16UC(4)]) {
    const row = new cv.Mat(1, 3, type)
    const n = row.channels()
    const values = Array.from({ length: 3 * n }, (_, i) => i + 1)
    row.data.set(values)
    const blank = Array(n).fill(0)
    const forward = cv.warpAffine(row, shift, row.size(), cv.INTER_NEAREST)
    const inverse = cv.warpAffine(row, shift, row.size(), cv.INTER_NEAREST | cv.WARP_INVERSE_MAP)
    assert.deepEqual(flat(forward), [...blank, ...values.slice(0, 2 * n)])
    assert.deepEqual(flat(inverse), [...values.slice(n), ...blank])
  }
})
test("affine mapping, inverse map, rotations and border fill", () => {
  const points = [
    { x: 0, y: 0 },
    { x: 1, y: 0 },
    { x: 0, y: 1 },
  ]
  const m = cv.getAffineTransform(
    points,
    points.map(({ x, y }) => ({ x: x + 1, y })),
  )
  const expected = [9, 1, 2, 9, 4, 5]
  assert.deepEqual(flat(cv.warpAffine(a, m, a.size(), cv.INTER_NEAREST, cv.BORDER_CONSTANT, 9)), expected)
  const inv = cv.invertAffineTransform(m)
  assert.deepEqual(flat(cv.warpAffine(a, inv, a.size(), cv.WARP_INVERSE_MAP, 0, 9)), expected)
  const rot = cv.getRotationMatrix2D({ x: 1, y: 0.5 }, 180)
  assert.deepEqual(flat(cv.warpAffine(a, rot, a.size())), [6, 5, 4, 3, 2, 1])
  assert.throws(() => cv.invertAffineTransform(new cv.Mat(2, 3)), /Singular/)
})
test("perspective transform fits four pairs and rejects collinear input", () => {
  const src = [
    { x: 0, y: 0 },
    { x: 5, y: 0 },
    { x: 5, y: 4 },
    { x: 0, y: 4 },
  ]
  const dst = [
    { x: 1, y: 0 },
    { x: 6, y: 1 },
    { x: 5, y: 3 },
    { x: 2, y: 4 },
  ]
  const m = cv.getPerspectiveTransform(src, dst)
  cv.perspectiveTransform(src, m).forEach(({ x, y }, i) => {
    assert.ok(Math.abs(x - dst[i].x) < 1e-9 && Math.abs(y - dst[i].y) < 1e-9)
  })
  assert.deepEqual(flat(cv.warpPerspective(a, cv.Mat.eye(3, 3), a.size())), flat(a))
  assert.throws(() => cv.getPerspectiveTransform(Array(4).fill(src[0]), dst), /Degenerate/)
})
