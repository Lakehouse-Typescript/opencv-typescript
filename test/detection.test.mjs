import { test } from "node:test"
import assert from "node:assert/strict"
import cv from "opencv-typescript"

function nested() {
  const img = new cv.Mat(15, 15)
  for (const [lo, hi, color] of [
    [1, 13, 255],
    [3, 11, 0],
    [6, 8, 255],
  ]) {
    cv.rectangle(img, { x: lo, y: lo }, { x: hi, y: hi }, color, cv.FILLED)
  }
  return img
}

test("nested contour hierarchy, chain compression, order and filling", () => {
  const img = nested()
  const { contours, hierarchy } = cv.findContours(img)
  assert.deepEqual(hierarchy, [
    [-1, -1, 1, -1],
    [-1, -1, 2, 0],
    [-1, -1, -1, 1],
  ])
  assert.deepEqual(contours[0], [
    { x: 1, y: 1 },
    { x: 1, y: 13 },
    { x: 13, y: 13 },
    { x: 13, y: 1 },
  ])
  assert.deepEqual(
    contours.map((c) => cv.contourArea(c, true)),
    [-144, 98, -4],
  )
  assert.deepEqual(cv.findContours(img, cv.RETR_LIST).hierarchy, [
    [1, -1, -1, -1],
    [2, 0, -1, -1],
    [-1, 1, -1, -1],
  ])
  assert.deepEqual(cv.findContours(img, cv.RETR_CCOMP).hierarchy, [
    [1, -1, -1, -1],
    [-1, 0, 2, -1],
    [-1, -1, -1, 1],
  ])
  const all = cv.findContours(img, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE, { x: 8, y: 10 })
  assert.equal(all.contours.length, 1)
  assert.equal(all.contours[0].length, 48)
  assert.deepEqual(all.contours[0][0], { x: 9, y: 11 })
  const redrawn = cv.drawContours(new cv.Mat(15, 15), contours, -1, 255, cv.FILLED)
  assert.deepEqual(redrawn.data, img.data)
  assert.deepEqual(img.data, nested().data)
})
test("isolated pixels, frame edges and degenerate paths", () => {
  const img = new cv.Mat(1, 7).set(0, 0, 255).set(0, 5, 255).set(0, 6, 255)
  assert.deepEqual(cv.findContours(img).contours, [
    [
      { x: 5, y: 0 },
      { x: 6, y: 0 },
    ],
    [{ x: 0, y: 0 }],
  ])
  assert.deepEqual(cv.findContours(new cv.Mat(2, 2)), { contours: [], hierarchy: [] })
  assert.equal(cv.contourArea([]), 0)
  assert.equal(cv.arcLength([{ x: 3, y: 7 }], true), 0)
  assert.deepEqual(cv.boundingRect([]), { x: 0, y: 0, width: 0, height: 0 })
  assert.equal(cv.countNonZero(cv.line(new cv.Mat(3, 8), { x: -1e6, y: 1 }, { x: 1e6, y: 1 }, 255)), 8)
})
test("component stats include background, areas and centroids", () => {
  const img = cv.matFromArray(3, 3, 0, [255, 0, 0, 0, 255, 0, 0, 0, 255])
  assert.equal(cv.connectedComponents(img, 4).count, 4)
  const { count, labels, stats, centroids } = cv.connectedComponentsWithStats(img, 8)
  assert.equal(count, 2)
  assert.deepEqual([...labels.data], [1, 0, 0, 0, 1, 0, 0, 0, 1])
  assert.equal(stats.at(1, cv.CC_STAT_AREA), 3)
  assert.equal(stats.at(0, cv.CC_STAT_AREA), 6)
  assert.equal(centroids.at(1, 0), 1)
  assert.equal(centroids.at(1, 1), 1)
  assert.ok(Number.isNaN(cv.connectedComponentsWithStats(cv.Mat.ones(1, 3)).centroids.at(0, 0)))
})
test("hulls, point tests, simplification and image versus polygon moments", () => {
  const img = new cv.Mat(8, 10)
  const box = [
    { x: 2, y: 2 },
    { x: 7, y: 2 },
    { x: 7, y: 5 },
    { x: 2, y: 5 },
  ]
  const middle = { x: 4, y: 3 }
  cv.fillPoly(img, [box], 3)
  assert.deepEqual(cv.boundingRect(img), { x: 2, y: 2, width: 6, height: 4 })
  assert.deepEqual(cv.convexHull([...box, middle, box[1]]), box)
  assert.equal(cv.pointPolygonTest(box, middle, true), 1)
  assert.equal(cv.pointPolygonTest(box, box[2]), 0)
  assert.equal(cv.pointPolygonTest(box, { x: 10, y: 9 }, true), -5)
  assert.equal(cv.arcLength(box, true), 16)
  const m = cv.moments(box)
  assert.equal(m.m00, 15)
  assert.equal(m.m10 / m.m00, 4.5)
  assert.equal(m.m01 / m.m00, 3.5)
  assert.equal(cv.moments(img, true).m00, 24)
  assert.equal(cv.moments(img).m00, 72)
  const detailed = cv.findContours(img, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE).contours[0]
  assert.equal(cv.approxPolyDP(detailed, 0.1, true).length, 4)
  assert.deepEqual(cv.approxPolyDP([box[0], { x: 5, y: 2 }, box[1]], 0, false), box.slice(0, 2))
})
test("all six template scores find a nonconstant color patch", () => {
  const img = new cv.Mat(12, 15, cv.CV_8UC3)
  cv.rectangle(img, { x: 6, y: 4 }, { x: 8, y: 7 }, [20, 60, 115], cv.FILLED)
  img.set(6, 7, [120, 40, 11])
  const tpl = img.roi({ x: 5, y: 3, width: 5, height: 6 })
  for (let method = 0; method < 6; method++) {
    const scores = cv.matchTemplate(img, tpl, method)
    assert.deepEqual(scores.size(), { width: 11, height: 7 })
    const { minLoc, maxLoc } = cv.minMaxLoc(scores)
    assert.deepEqual(method < 2 ? minLoc : maxLoc, { x: 5, y: 3 })
  }
  assert.equal(cv.matchTemplate(img, new cv.Mat(2, 2, cv.CV_8UC3)).at(0, 0), 1)
  assert.throws(() => cv.matchTemplate(tpl, img), RangeError)
})
test("Shi–Tomasi, Harris and Hough identify rectangular edges", () => {
  const img = new cv.Mat(48, 60)
  cv.rectangle(img, { x: 13, y: 11 }, { x: 43, y: 35 }, 255)
  const pts = cv.goodFeaturesToTrack(img, 4, 0.01, 5)
  assert.deepEqual(pts, [
    { x: 41, y: 33 },
    { x: 15, y: 33 },
    { x: 41, y: 13 },
    { x: 15, y: 13 },
  ])
  assert.ok(cv.minMaxLoc(cv.cornerMinEigenVal(img, 3)).maxVal > 0)
  assert.ok(cv.minMaxLoc(cv.cornerHarris(img, 3, 3, 0.04)).maxVal > 0)
  assert.equal(cv.goodFeaturesToTrack(img, 0, 0.01, 5, new cv.Mat(48, 60)).length, 0)
  const lines = cv.HoughLines(img, 1, Math.PI / 180, 21)
  assert.deepEqual(lines[0], { rho: 11, theta: Math.PI / 2, votes: 31 })
  assert.ok(lines.some((l) => l.rho === 13 && l.theta === 0))
  assert.throws(() => cv.HoughLines(img, 1, 0, 10), RangeError)
})

test("drawing clips circles and preserves a binary boundary when filled", () => {
  const disk = new cv.Mat(17, 17)
  const center = new cv.Point(8, 8)
  assert.equal(cv.circle(disk, center, 8, 255, cv.FILLED), disk)
  assert.equal(cv.countNonZero(disk), 197)
  const { contours } = cv.findContours(disk)
  const outline = cv.circle(new cv.Mat(17, 17), center, 8, 255)
  assert.deepEqual(cv.drawContours(new cv.Mat(17, 17), contours, 0, 255).data, outline.data)
  assert.deepEqual(cv.drawContours(new cv.Mat(17, 17), contours, 0, 255, cv.FILLED).data, disk.data)
  assert.deepEqual(cv.boundingRect(new cv.Mat(12, 8)), { x: 0, y: 0, width: 0, height: 0 })
  assert.deepEqual(cv.boundingRect(cv.Mat.ones(12, 8)), { x: 0, y: 0, width: 8, height: 12 })
  const clipped = cv.circle(new cv.Mat(9, 9), { x: 0, y: 0 }, 5, 200, 2)
  assert.equal(clipped.at(5, 0), 200)
  assert.equal(clipped.at(0, 0), 0)
})
