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

// Integer conversions use round-to-nearest with ties to even.
export function round(value: number) {
  const lower = Math.floor(value)
  if (value - lower === 0.5) return lower + (lower & 1)
  return Math.round(value)
}

export function components(value: Scalar, channels: number) {
  if (typeof value === "number") return Array<number>(channels).fill(value)
  check(value.length >= channels, "Expected a value for each channel")
  return value.slice(0, channels)
}
