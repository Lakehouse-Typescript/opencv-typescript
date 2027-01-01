// Run `npm run demo` from the repository root.

import cv from "opencv-typescript"
import { imwrite } from "opencv-typescript/node"

// A repeatable inspection fixture. One of the six blanks missed the drill.
const background = [39, 29, 20]
const parts = new cv.Mat(272, 408, cv.CV_8UC3, background)
for (let i = 0; i < 6; i++) {
  const p = { x: 68 + 136 * (i % 3), y: 68 + 136 * Math.floor(i / 3) }
  cv.circle(parts, p, 44, [155, 166, 174], cv.FILLED)
  cv.circle(parts, p, 42, [193, 208, 222], cv.FILLED)
  cv.circle(parts, p, 38, [180, 195, 207], cv.FILLED)
  if (i !== 4) {
    cv.circle(parts, p, 19, [133, 142, 150], cv.FILLED)
    cv.circle(parts, p, 16, background, cv.FILLED)
  }
}

const gray = cv.cvtColor(parts, cv.COLOR_BGR2GRAY)
const { dst: mask } = cv.threshold(cv.GaussianBlur(gray, 5), 0, 255, cv.THRESH_OTSU)
const { contours, hierarchy } = cv.findContours(mask, cv.RETR_CCOMP)
const result = parts.clone()
const report = []
for (const [i, contour] of contours.entries()) {
  const [, , child, parent] = hierarchy[i]
  if (parent >= 0) continue
  const box = cv.boundingRect(contour)
  const { x, y, width, height } = box
  const drilled = child >= 0
  const color = drilled ? [162, 220, 64] : [100, 95, 255]
  cv.rectangle(result, { x: x - 8, y: y - 8 }, { x: x + width + 7, y: y + height + 7 }, color, 2)
  if (drilled) cv.drawContours(result, contours, child, color, 2)
  report.push({ box, drilled })
}
const output = process.argv[2] ?? "detections.png"
await imwrite(output, result)
console.log(
  JSON.stringify({
    output,
    inspected: report.length,
    missingHoles: report.filter((p) => !p.drilled).map((p) => p.box),
  }),
)
