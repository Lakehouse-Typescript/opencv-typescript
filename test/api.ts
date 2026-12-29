import cv, { Mat, Point, type Rect, type MatData, type Contour } from "opencv-typescript"
import { imread, imwrite } from "opencv-typescript/node"

export async function detect(input: string, output: string): Promise<Rect[]> {
  const original: Mat = await imread(input)
  const filtered = cv.GaussianBlur(cv.cvtColor(original, cv.COLOR_BGR2GRAY), new cv.Size(3, 3), 0)
  const { dst } = cv.threshold(filtered, 0, 255, cv.THRESH_OTSU)
  const contours: Contour[] = cv.findContours(dst, cv.RETR_EXTERNAL).contours
  const boxes = contours.map(cv.boundingRect)
  for (const { x, y, width, height } of boxes) {
    cv.rectangle(original, new Point(x, y), { x: x + width - 1, y: y + height - 1 }, [0, 255, 0])
  }
  await imwrite(output, original)
  return boxes
}
const image = new Mat(1, 1, cv.CV_8UC3, [14, 22, 44])
export const data: MatData = image.data
export const blue: Mat = cv.extractChannel(image, 0)
export const alpha: Mat = cv.extractChannel(cv.toImageData(image), 3)
export const png: Uint8Array = cv.imencode(".png", image)
// @ts-expect-error Both dimensions are required.
cv.resize(image, { width: 3 })
// @ts-expect-error Connectivity must be 4 or 8.
cv.connectedComponents(image, 6)
