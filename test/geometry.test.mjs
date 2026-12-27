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
