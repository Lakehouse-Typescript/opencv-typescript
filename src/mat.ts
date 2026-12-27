export const CV_8U = 0,
  CV_8S = 1,
  CV_16U = 2,
  CV_16S = 3,
  CV_32S = 4,
  CV_32F = 5,
  CV_64F = 6
const arrays = [
  Uint8Array,
  Int8Array,
  Uint16Array,
  Int16Array,
  Int32Array,
  Float32Array,
  Float64Array,
] as const
export type MatData = InstanceType<(typeof arrays)[number]>
export type Scalar = number | readonly number[]
export class Point {
  constructor(
    public x = 0,
    public y = 0,
  ) {}
}
export class Size {
  constructor(
    public width = 0,
    public height = 0,
  ) {}
}
export class Rect {
  constructor(
    public x = 0,
    public y = 0,
    public width = 0,
    public height = 0,
  ) {}
}

export function check(condition: unknown, message: string): asserts condition {
  if (!condition) throw new RangeError(message)
}
export function integer(n: number, name: string, min = 0, max = 0x7fffffff) {
  check(
    Number.isSafeInteger(n) && n >= min && n <= max,
    name + " must be an integer in [" + min + ", " + max + "]",
  )
  return n
}
export function CV_MAKETYPE(depth: number, channels: number) {
  return integer(depth, "depth", 0, 6) + (integer(channels, "channels", 1, 512) - 1) * 8
}
export const CV_8UC = (n: number) => CV_MAKETYPE(CV_8U, n)
export const CV_8UC1 = CV_8UC(1),
  CV_8UC2 = CV_8UC(2),
  CV_8UC3 = CV_8UC(3),
  CV_8UC4 = CV_8UC(4)
export const CV_8SC = (n: number) => CV_MAKETYPE(CV_8S, n)
export const CV_8SC1 = CV_8SC(1),
  CV_8SC2 = CV_8SC(2),
  CV_8SC3 = CV_8SC(3),
  CV_8SC4 = CV_8SC(4)
export const CV_16UC = (n: number) => CV_MAKETYPE(CV_16U, n)
export const CV_16UC1 = CV_16UC(1),
  CV_16UC2 = CV_16UC(2),
  CV_16UC3 = CV_16UC(3),
  CV_16UC4 = CV_16UC(4)
export const CV_16SC = (n: number) => CV_MAKETYPE(CV_16S, n)
export const CV_16SC1 = CV_16SC(1),
  CV_16SC2 = CV_16SC(2),
  CV_16SC3 = CV_16SC(3),
  CV_16SC4 = CV_16SC(4)
export const CV_32SC = (n: number) => CV_MAKETYPE(CV_32S, n)
export const CV_32SC1 = CV_32SC(1),
  CV_32SC2 = CV_32SC(2),
  CV_32SC3 = CV_32SC(3),
  CV_32SC4 = CV_32SC(4)
export const CV_32FC = (n: number) => CV_MAKETYPE(CV_32F, n)
export const CV_32FC1 = CV_32FC(1),
  CV_32FC2 = CV_32FC(2),
  CV_32FC3 = CV_32FC(3),
  CV_32FC4 = CV_32FC(4)
export const CV_64FC = (n: number) => CV_MAKETYPE(CV_64F, n)
export const CV_64FC1 = CV_64FC(1),
  CV_64FC2 = CV_64FC(2),
  CV_64FC3 = CV_64FC(3),
  CV_64FC4 = CV_64FC(4)

// Integer conversions use round-to-nearest with ties to even.
export function round(value: number) {
  const lower = Math.floor(value)
  if (value - lower === 0.5) return lower + (lower & 1)
  return Math.round(value)
}
const lower = [0, -128, 0, -32768, -2147483648],
  upper = [255, 127, 65535, 32767, 2147483647]
export function cast(value: number, depth: number) {
  return depth >= CV_32F ? value : Math.min(upper[depth], Math.max(lower[depth], round(value)))
}
export function components(value: Scalar, channels: number) {
  if (typeof value === "number") return Array<number>(channels).fill(value)
  check(value.length >= channels, "Expected a value for each channel")
  return value.slice(0, channels)
}

/** Contiguous interleaved pixels. Positions use row, column, then channel. */
export class Mat {
  readonly data: MatData
  private readonly format: number
  constructor(
    readonly rows = 0,
    readonly cols = 0,
    type = CV_8UC1,
    fill: Scalar = 0,
  ) {
    integer(rows, "rows")
    integer(cols, "cols")
    integer(type, "type", 0, 4094)
    const depth = type & 7,
      channels = (type >> 3) + 1
    check(depth < arrays.length, "Unsupported matrix depth")
    check((rows === 0) === (cols === 0), "An empty matrix must have zero rows and columns")
    this.format = type
    const size = rows * cols * channels
    check(size * arrays[depth].BYTES_PER_ELEMENT <= 0x7fffffff, "Matrix exceeds 2 GiB")
    this.data = new arrays[depth](size)
    if (fill !== 0) this.setTo(fill)
  }
  static zeros(rows: number, cols: number, type = CV_8UC1) {
    return new Mat(rows, cols, type)
  }
  static ones(rows: number, cols: number, type = CV_8UC1) {
    return new Mat(rows, cols, type, 1)
  }
  static eye(rows: number, cols: number, type = CV_64FC1) {
    const out = new Mat(rows, cols, type)
    for (let i = 0; i < Math.min(rows, cols); i++) out.data[i * (cols + 1) * out.channels()] = 1
    return out
  }
  static fromArray(rows: number, cols: number, type: number, data: ArrayLike<number>) {
    check(
      data.length === rows * cols * ((type >> 3) + 1),
      "Array length must match rows × columns × channels",
    )
    const out = new Mat(rows, cols, type)
    const depth = out.depth()
    if (data instanceof arrays[depth]) out.data.set(data)
    else for (let i = 0; i < data.length; i++) out.data[i] = cast(data[i], depth)
    return out
  }
  channels() {
    return (this.format >> 3) + 1
  }
  depth() {
    return this.format & 7
  }
  type() {
    return this.format
  }
  size(): Size {
    return { width: this.cols, height: this.rows }
  }
  total() {
    return this.rows * this.cols
  }
  empty() {
    return !this.data.length
  }
  clone() {
    return Mat.fromArray(this.rows, this.cols, this.format, this.data)
  }
  private index(row: number, col: number, channel = 0) {
    integer(row, "row", 0, this.rows - 1)
    integer(col, "column", 0, this.cols - 1)
    integer(channel, "channel", 0, this.channels() - 1)
    return (row * this.cols + col) * this.channels() + channel
  }
  at(row: number, col: number, channel = 0) {
    return this.data[this.index(row, col, channel)]
  }
  pixel(row: number, col: number): number[] {
    const i = this.index(row, col)
    return Array.from(this.data.subarray(i, i + this.channels()))
  }
  set(row: number, col: number, value: Scalar) {
    const i = this.index(row, col)
    const values = components(value, this.channels())
    for (let c = 0; c < values.length; c++) this.data[i + c] = cast(values[c], this.depth())
    return this
  }
  setTo(value: Scalar, mask?: Mat) {
    if (mask) validateMask(this, mask)
    const n = this.channels(),
      values = components(value, n).map((v) => cast(v, this.depth()))
    if (!mask && typeof value === "number") this.data.fill(values[0])
    else
      for (let i = 0; i < this.data.length; i += n) {
        if (!mask || mask.data[i / n]) for (let c = 0; c < n; c++) this.data[i + c] = values[c]
      }
    return this
  }
  /** A packed, independent copy of the selected pixels. */
  roi({ x, y, width, height }: Rect) {
    integer(x, "x")
    integer(y, "y")
    integer(width, "width", 1, this.cols - x)
    integer(height, "height", 1, this.rows - y)
    const n = this.channels(),
      out = new Mat(height, width, this.format)
    for (let r = 0; r < height; r++) {
      const i = ((y + r) * this.cols + x) * n
      out.data.set(this.data.subarray(i, i + width * n), r * width * n)
    }
    return out
  }
  convertTo(type: number, alpha = 1, beta = 0) {
    integer(type, "type", -1, 4094)
    const depth = type === -1 ? this.depth() : type & 7
    const out = new Mat(this.rows, this.cols, CV_MAKETYPE(depth, this.channels()))
    for (let i = 0; i < this.data.length; i++) out.data[i] = cast(this.data[i] * alpha + beta, depth)
    return out
  }
}

export const matFromArray = Mat.fromArray
export function requireImage(src: Mat, channels?: number, depth?: number) {
  check(!src.empty(), "Expected a nonempty matrix")
  if (channels !== undefined) check(src.channels() === channels, "Expected " + channels + " channel(s)")
  if (depth !== undefined) check(src.depth() === depth, "Expected matrix depth " + depth)
}
export function validateMask(src: Mat, mask: Mat) {
  check(
    mask.type() === CV_8UC1 && src.rows === mask.rows && src.cols === mask.cols,
    "Mask must be CV_8UC1 with matching dimensions",
  )
}
export function sameSize(a: Mat, b: Mat) {
  check(
    a.cols === b.cols && a.rows === b.rows && a.type() === b.type(),
    "Matrix dimensions and types must match",
  )
}
