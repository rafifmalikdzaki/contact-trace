import type { HomographyCalibration, HomographyMatrix, Point2D } from './types';

/**
 * Solves an 8x8 linear system A * x = b using Gaussian elimination with partial pivoting.
 */
function solveLinear8(A: number[][], b: number[]): number[] {
  const n = 8;
  const M = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxAbs = Math.abs(M[col][col]);
    for (let row = col + 1; row < n; row++) {
      const v = Math.abs(M[row][col]);
      if (v > maxAbs) {
        maxAbs = v;
        pivotRow = row;
      }
    }

    if (maxAbs < 1e-12) {
      throw new Error('Degenerate homography correspondence points (collinear or coincident).');
    }

    if (pivotRow !== col) {
      const tmp = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmp;
    }

    const pivot = M[col][col];
    for (let j = col; j <= n; j++) {
      M[col][j] /= pivot;
    }

    for (let row = 0; row < n; row++) {
      if (row === col) continue;
      const factor = M[row][col];
      if (factor === 0) continue;
      for (let j = col; j <= n; j++) {
        M[row][j] -= factor * M[col][j];
      }
    }
  }

  return M.map((row) => row[n]);
}

/**
 * Inverts a row-major 3x3 matrix.
 */
export function invert3x3(m: number[]): number[] {
  const [a, b, c, d, e, f, g, h, i] = m;
  const c00 = e * i - f * h;
  const c01 = -(d * i - f * g);
  const c02 = d * h - e * g;
  const c10 = -(b * i - c * h);
  const c11 = a * i - c * g;
  const c12 = -(a * h - b * g);
  const c20 = b * f - c * e;
  const c21 = -(a * f - c * d);
  const c22 = a * e - b * d;

  const det = a * c00 + b * c01 + c * c02;
  if (Math.abs(det) < 1e-12) {
    throw new Error('Singular 3x3 homography matrix cannot be inverted.');
  }

  const invDet = 1 / det;
  return [
    c00 * invDet,
    c10 * invDet,
    c20 * invDet,
    c01 * invDet,
    c11 * invDet,
    c21 * invDet,
    c02 * invDet,
    c12 * invDet,
    c22 * invDet,
  ];
}

/**
 * Computes a 3x3 planar homography mapping 4 source points to 4 destination points
 * via the 8-DOF Direct Linear Transform (with h33 = 1).
 */
export function solveHomographyFrom4Points(
  src: [Point2D, Point2D, Point2D, Point2D],
  dst: [Point2D, Point2D, Point2D, Point2D]
): number[] {
  const A: number[][] = [];
  const b: number[] = [];

  for (let k = 0; k < 4; k++) {
    const { x: u, y: v } = src[k];
    const { x: X, y: Y } = dst[k];
    A.push([u, v, 1, 0, 0, 0, -u * X, -v * X]);
    b.push(X);
    A.push([0, 0, 0, u, v, 1, -u * Y, -v * Y]);
    b.push(Y);
  }

  const h = solveLinear8(A, b);
  return [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1];
}

/**
 * Builds forward (normalized image -> metric world meters) and inverse
 * (metric world meters -> normalized image) homography matrices.
 */
export function buildHomography(calibration: HomographyCalibration): HomographyMatrix {
  const { imagePoints, widthMeters, heightMeters } = calibration;
  const worldQuad: [Point2D, Point2D, Point2D, Point2D] = [
    { x: 0, y: 0 },
    { x: widthMeters, y: 0 },
    { x: widthMeters, y: heightMeters },
    { x: 0, y: heightMeters },
  ];

  const forward = solveHomographyFrom4Points(imagePoints, worldQuad);
  const inverse = invert3x3(forward);
  return { forward, inverse };
}

/**
 * Applies a row-major 3x3 projective matrix to a 2D point.
 */
export function applyHomography(H: number[], p: Point2D): Point2D {
  const w = H[6] * p.x + H[7] * p.y + H[8];
  const safeW = Math.abs(w) < 1e-9 ? 1e-9 : w;
  return {
    x: (H[0] * p.x + H[1] * p.y + H[2]) / safeW,
    y: (H[3] * p.x + H[4] * p.y + H[5]) / safeW,
  };
}

export function imageToWorld(H: HomographyMatrix, p: Point2D): Point2D {
  return applyHomography(H.forward, p);
}

export function worldToImage(H: HomographyMatrix, p: Point2D): Point2D {
  return applyHomography(H.inverse, p);
}

/**
 * Default elevated-camera calibration for an overhead urban crossing (~18m x 14m).
 */
export function createDefaultCalibration(): HomographyCalibration {
  return {
    imagePoints: [
      { x: 0.22, y: 0.14 }, // Top-left far corner
      { x: 0.78, y: 0.14 }, // Top-right far corner
      { x: 0.96, y: 0.92 }, // Bottom-right near corner
      { x: 0.04, y: 0.92 }, // Bottom-left near corner
    ],
    widthMeters: 18,
    heightMeters: 14,
  };
}

/**
 * Ground-plane calibration preset for the bundled PETS 2009 campus plaza CCTV clip.
 */
export function createPets2009Calibration(): HomographyCalibration {
  return {
    imagePoints: [
      { x: 0.04, y: 0.31 },
      { x: 0.92, y: 0.24 },
      { x: 0.98, y: 0.84 },
      { x: 0.02, y: 0.45 },
    ],
    widthMeters: 22,
    heightMeters: 12,
  };
}
