import { test } from "node:test"
import assert from "node:assert/strict"
import cv, { extractChannel } from "opencv-typescript"

test("channel indices follow the original order of each packed RGBA view", () => {
  for (const Type of [Uint8Array, Uint8ClampedArray, Buffer]) {
    const bytes = Type.from([55, 10, 20, 30, 0, 70, 80, 90, 1, 11, 12, 13, 101, 5, 4, 3, 255, 88])
    const image = { width: 2, height: 2, data: bytes.subarray(1, -1) }
    const bgra = cv.fromImageData(image)
    const planes = cv.split(bgra)
    for (const [channel, converted] of [2, 1, 0, 3].entries()) {
      assert.deepEqual(extractChannel(image, channel), planes[converted])
      assert.deepEqual(extractChannel(bgra, channel), planes[channel])
    }
    const mask = extractChannel(image, 3)
    assert.equal(mask.type(), cv.CV_8UC1)
    assert.equal(cv.countNonZero(mask), 3)
    bytes.fill(0)
    assert.deepEqual(mask.data, Uint8Array.of(0, 1, 101, 255))
  }
})

test("matrix channels keep every depth, work beyond four planes and own their samples", () => {
  for (let depth = cv.CV_8U; depth <= cv.CV_64F; depth++) {
    const image = new cv.Mat(3, 4, cv.CV_MAKETYPE(depth, 6))
    for (let i = 0; i < image.data.length; i++) image.data[i] = i * 257.5 - 701.25
    for (const [channel, plane] of cv.split(image).entries()) {
      const actual = extractChannel(image, channel)
      assert.deepEqual(actual, plane)
      const copy = extractChannel(actual, 0)
      actual.setTo(0)
      assert.deepEqual(copy, plane)
    }
  }
})

test("channel extraction checks dimensions, sample type and channel bounds", () => {
  const image = { width: 1, height: 2, data: new Uint8Array(8) }
  for (const channel of [-1, 0.5, NaN, 4]) assert.throws(() => extractChannel(image, channel), /channel/)
  assert.throws(() => extractChannel(cv.fromImageData(image), 4), /channel/)
  assert.throws(() => extractChannel(new cv.Mat(), 0), /nonempty/)
  assert.throws(() => extractChannel({ ...image, height: 3 }, 0), /four RGBA/)
  assert.throws(() => extractChannel({ ...image, width: 0.5, height: 4 }, 0), /integer/)
  assert.throws(() => extractChannel({ ...image, data: new Uint16Array(8) }, 3), /unsigned RGBA/)
  assert.throws(() => extractChannel({ ...image, data: new Int8Array(8) }, 3), /unsigned RGBA/)
})

test("alpha silhouettes preserve holes, exterior gaps and disconnected edge regions", () => {
  const rows = ["1111101", "1000101", "1010101", "1000101", "1111101"]
  const data = Uint8ClampedArray.from(
    [...rows.join("")].flatMap((x, i) => [255, 0, 0, x === "1" ? i + 1 : 0]),
  )
  const mask = extractChannel({ width: 7, height: 5, data }, 3)
  assert.equal(cv.countNonZero(mask), 22)
  const { stats, centroids } = cv.connectedComponentsWithStats(mask)
  assert.deepEqual([...stats.data], [1, 0, 5, 5, 13, 0, 0, 5, 5, 16, 6, 0, 1, 5, 5, 2, 2, 1, 1, 1])
  assert.deepEqual([...centroids.data].slice(2), [2, 2, 6, 2, 2, 2])
  assert.deepEqual(cv.findContours(mask).hierarchy, [
    [1, -1, -1, -1],
    [-1, 0, 2, -1],
    [-1, -1, 3, 1],
    [-1, -1, -1, 2],
  ])
  assert.equal(cv.findContours(mask, cv.RETR_EXTERNAL).contours.length, 2)
})
