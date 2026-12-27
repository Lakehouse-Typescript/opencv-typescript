import { Mat, cast, check, components, integer, requireImage, type Scalar, type Size } from "./mat.js"

export const BORDER_CONSTANT = 0,
  BORDER_REPLICATE = 1,
  BORDER_REFLECT = 2,
  BORDER_WRAP = 3,
  BORDER_REFLECT_101 = 4,
  BORDER_REFLECT101 = 4,
  BORDER_DEFAULT = 4

export function borderInterpolate(p: number, len: number, borderType: number) {
  if (
    len < 1 ||
    !Number.isInteger(len) ||
    !Number.isInteger(p) ||
    !Number.isInteger(borderType) ||
    borderType < 0 ||
    borderType > 4
  ) {
    throw new RangeError("Expected an integer border position, positive length and valid border type")
  }
  if (p >= 0 && p < len) return p
  if (borderType === BORDER_CONSTANT) return -1
  if (borderType === BORDER_REPLICATE || len === 1) return p < 0 ? 0 : len - 1
  if (borderType === BORDER_WRAP) return ((p % len) + len) % len
  const trim = borderType === BORDER_REFLECT_101 ? 1 : 0
  const period = 2 * (len - trim),
    offset = ((p % period) + period) % period
  return offset < len ? offset : period - offset - 1 + trim
}

export function copyMakeBorder(
  src: Mat,
  top: number,
  bottom: number,
  left: number,
  right: number,
  borderType = BORDER_DEFAULT,
  value: Scalar = 0,
) {
  requireImage(src)
  integer(borderType, "borderType", 0, 4)
  for (const n of [top, bottom, left, right]) integer(n, "padding")
  const dst = new Mat(src.rows + top + bottom, src.cols + left + right, src.type())
  const channels = src.channels(),
    fill = components(value, channels).map((v) => cast(v, src.depth()))
  for (let y = 0; y < dst.rows; y++)
    for (let x = 0; x < dst.cols; x++) {
      const sy = borderInterpolate(y - top, src.rows, borderType),
        sx = borderInterpolate(x - left, src.cols, borderType)
      for (let c = 0; c < channels; c++)
        dst.data[(y * dst.cols + x) * channels + c] =
          sy < 0 || sx < 0 ? fill[c] : src.data[(sy * src.cols + sx) * channels + c]
    }
  return dst
}

export function kernelSize(size: Size | number, odd = false) {
  const { width, height } = typeof size === "number" ? { width: size, height: size } : size
  integer(width, "kernel width", 1, 32767)
  integer(height, "kernel height", 1, 32767)
  if (odd) check(width % 2 === 1 && height % 2 === 1, "Expected odd kernel dimensions")
  return { width, height }
}
