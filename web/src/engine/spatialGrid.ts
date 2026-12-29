/**
 * Zero-allocation-friendly 2D uniform spatial hash grid for O(N) neighbor queries.
 * Uses packed integer cell keys to avoid per-frame string allocations.
 */
export class SpatialHashGrid<T> {
  private invCellSize: number;
  private buckets = new Map<number, T[]>();
  private pool: T[][] = [];

  constructor(cellSize: number) {
    this.invCellSize = 1 / Math.max(0.25, cellSize);
  }

  public setCellSize(cellSize: number): void {
    this.invCellSize = 1 / Math.max(0.25, cellSize);
  }

  public clear(): void {
    for (const arr of this.buckets.values()) {
      arr.length = 0;
      this.pool.push(arr);
    }
    this.buckets.clear();
  }

  private static hashCell(cx: number, cy: number): number {
    // Pack signed 16-bit cell coords (offset by 32768) into a safe 32-bit integer key
    return ((cx + 32768) << 16) | ((cy + 32768) & 0xffff);
  }

  public insert(x: number, y: number, item: T): void {
    const cx = Math.floor(x * this.invCellSize);
    const cy = Math.floor(y * this.invCellSize);
    const key = SpatialHashGrid.hashCell(cx, cy);
    let bucket = this.buckets.get(key);
    if (!bucket) {
      bucket = this.pool.pop() ?? [];
      this.buckets.set(key, bucket);
    }
    bucket.push(item);
  }

  /**
   * Visits all items in the 3x3 cell neighborhood around (x, y).
   */
  public queryNeighborhood(x: number, y: number, visitor: (item: T) => void): void {
    const cx = Math.floor(x * this.invCellSize);
    const cy = Math.floor(y * this.invCellSize);
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const bucket = this.buckets.get(SpatialHashGrid.hashCell(cx + dx, cy + dy));
        if (!bucket) continue;
        for (let i = 0; i < bucket.length; i++) {
          visitor(bucket[i]);
        }
      }
    }
  }
}
