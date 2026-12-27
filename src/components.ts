import { Mat, CV_8U, CV_32S, CV_64F, check, requireImage, type Point, type Rect } from "./mat.js"

export const CC_STAT_LEFT = 0,
  CC_STAT_TOP = 1,
  CC_STAT_WIDTH = 2,
  CC_STAT_HEIGHT = 3,
  CC_STAT_AREA = 4
export const RETR_EXTERNAL = 0,
  RETR_LIST = 1,
  RETR_CCOMP = 2,
  RETR_TREE = 3
export const CHAIN_APPROX_NONE = 1,
  CHAIN_APPROX_SIMPLE = 2
export type Contour = Point[]
export type HierarchyEntry = [next: number, previous: number, firstChild: number, parent: number]

interface Region extends Rect {
  area: number
  xsum: number
  ysum: number
}

function flood(
  src: Mat,
  labels: Int32Array,
  queue: Int32Array,
  start: number,
  label: number,
  connectivity: number,
): Region {
  const fg = !!src.data[start],
    w = src.cols,
    h = src.rows
  let head = 0,
    tail = 1,
    left = w,
    top = h,
    right = -1,
    bottom = -1,
    xsum = 0,
    ysum = 0
  labels[start] = label
  queue[0] = start
  while (head < tail) {
    const i = queue[head++],
      x = i % w,
      y = Math.floor(i / w)
    left = Math.min(left, x)
    top = Math.min(top, y)
    right = Math.max(right, x)
    bottom = Math.max(bottom, y)
    xsum += x
    ysum += y
    for (let yy = Math.max(0, y - 1); yy <= Math.min(h - 1, y + 1); yy++)
      for (let xx = Math.max(0, x - 1); xx <= Math.min(w - 1, x + 1); xx++) {
        if (connectivity === 4 && xx !== x && yy !== y) continue
        const j = yy * w + xx
        if (!labels[j] && !!src.data[j] === fg) {
          labels[j] = label
          queue[tail++] = j
        }
      }
  }
  return { x: left, y: top, width: right - left + 1, height: bottom - top + 1, area: tail, xsum, ysum }
}

function labelComponents(src: Mat, connectivity: 4 | 8, regions?: Region[]) {
  requireImage(src, 1, CV_8U)
  check(connectivity === 4 || connectivity === 8, "Expected connectivity 4 or 8")
  const labels = new Mat(src.rows, src.cols, CV_32S),
    queue = new Int32Array(src.total())
  const bg: Region = { x: src.cols, y: src.rows, width: 0, height: 0, area: 0, xsum: 0, ysum: 0 }
  regions?.push(bg)
  let count = 1
  let right = -1,
    bottom = -1
  for (let i = 0; i < src.total(); i++) {
    if (src.data[i]) {
      if (!labels.data[i]) {
        const region = flood(src, labels.data as Int32Array, queue, i, count++, connectivity)
        regions?.push(region)
      }
    } else if (regions) {
      const x = i % src.cols,
        y = Math.floor(i / src.cols)
      bg.x = Math.min(bg.x, x)
      bg.y = Math.min(bg.y, y)
      right = Math.max(right, x)
      bottom = Math.max(bottom, y)
      bg.area++
      bg.xsum += x
      bg.ysum += y
    }
  }
  if (bg.area) {
    bg.width = right - bg.x + 1
    bg.height = bottom - bg.y + 1
  } else {
    bg.x = -1
    bg.y = 2147483647
  }
  return { count, labels }
}

export function connectedComponentsWithStats(src: Mat, connectivity: 4 | 8 = 8) {
  const regions: Region[] = []
  const { count, labels } = labelComponents(src, connectivity, regions)
  const stats = new Mat(count, 5, CV_32S),
    centroids = new Mat(count, 2, CV_64F)
  regions.forEach(({ x, y, width, height, area, xsum, ysum }, i) => {
    stats.data.set([x, y, width, height, area], 5 * i)
    centroids.data.set([xsum / area, ysum / area], 2 * i)
  })
  return { count, labels, stats, centroids }
}
export function connectedComponents(src: Mat, connectivity: 4 | 8 = 8) {
  return labelComponents(src, connectivity)
}

const dx = [1, 1, 0, -1, -1, -1, 0, 1],
  dy = [0, -1, -1, -1, 0, 1, 1, 1]
// Follow foreground pixel centers. A repeated vertex can belong to several
// boundary edges, so termination requires a repeated directed edge.
function trace(src: Mat, x0: number, y0: number, hole: boolean, simple: boolean, offset: Point) {
  const points: Point[] = []
  let x = x0,
    y = y0,
    back = hole ? 0 : 4,
    first = -1,
    previous = -1
  for (;;) {
    let dir = -1
    for (let k = 1; k <= 8; k++) {
      const d = (back + k) & 7,
        xx = x + dx[d],
        yy = y + dy[d]
      if (xx >= 0 && xx < src.cols && yy >= 0 && yy < src.rows && src.data[yy * src.cols + xx]) {
        dir = d
        break
      }
    }
    if (dir < 0) {
      points.push({ x: x + offset.x, y: y + offset.y })
      break
    }
    if (x === x0 && y === y0 && dir === first) break
    if (first === -1) first = dir
    if (!simple || dir !== previous) points.push({ x: x + offset.x, y: y + offset.y })
    x += dx[dir]
    y += dy[dir]
    previous = dir
    back = (dir + 4) & 7
  }
  if (simple && previous === first && points.length > 1) points.shift()
  return points
}

interface Boundary {
  points: Contour
  children: number[]
}
export function findContours(
  src: Mat,
  mode = RETR_TREE,
  method = CHAIN_APPROX_SIMPLE,
  offset: Point = { x: 0, y: 0 },
) {
  requireImage(src, 1, CV_8U)
  check(
    [RETR_EXTERNAL, RETR_LIST, RETR_CCOMP, RETR_TREE].includes(mode),
    "Unsupported contour retrieval mode",
  )
  check(method === CHAIN_APPROX_SIMPLE || method === CHAIN_APPROX_NONE, "Unsupported chain approximation")
  const labels = new Int32Array(src.total()),
    queue = new Int32Array(src.total())
  const roots: number[] = [],
    boundaries: Boundary[] = []
  for (let i = 0; i < src.total(); i++) {
    if (labels[i]) continue
    const hole = !src.data[i],
      x = i % src.cols,
      y = Math.floor(i / src.cols),
      id = boundaries.length
    // Complementary connectivity keeps diagonally touching foreground pixels
    // together while preserving a hole between them.
    const r = flood(src, labels, queue, i, id + 1, hole ? 4 : 8)
    if (hole && (r.x === 0 || r.y === 0 || r.x + r.width === src.cols || r.y + r.height === src.rows)) {
      for (let j = 0; j < r.area; j++) labels[queue[j]] = -1
      continue
    }
    let parent = x ? labels[i - 1] - 1 : -1
    if (mode === RETR_LIST || (mode === RETR_CCOMP && !hole)) parent = -1
    const visible = mode !== RETR_EXTERNAL || parent < 0
    const points = visible
      ? trace(src, x - Number(hole), y, hole, method === CHAIN_APPROX_SIMPLE, offset)
      : []
    boundaries.push({ points, children: [] })
    if (visible) (parent < 0 ? roots : boundaries[parent].children).push(id)
  }
  const contours: Contour[] = [],
    hierarchy: HierarchyEntry[] = []
  // Siblings appear in reverse scan order, parents before their children.
  const stack = roots.map((id) => ({ id, parent: -1 })),
    last = new Map<number, number>()
  while (stack.length) {
    const { id, parent } = stack.pop()!,
      node = boundaries[id],
      index = contours.length,
      prev = last.get(parent) ?? -1
    contours.push(node.points)
    if (prev !== -1) hierarchy[prev][0] = index
    else if (parent !== -1) hierarchy[parent][2] = index
    hierarchy.push([-1, prev, -1, parent])
    last.set(parent, index)
    for (const child of node.children) stack.push({ id: child, parent: index })
  }
  return { contours, hierarchy }
}
