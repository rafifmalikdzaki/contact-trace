export interface Point2D {
  x: number;
  y: number;
}

export interface BBox {
  /** Normalized [0..1] image coordinates */
  xmin: number;
  ymin: number;
  xmax: number;
  ymax: number;
}

export interface Detection {
  bbox: BBox;
  score: number;
  label: string;
}

export type ProxemicZone = 'INTIMATE' | 'PERSONAL' | 'SOCIAL' | 'PUBLIC';

export interface TrackedPerson {
  id: number;
  /** Formatted zero-padded track label, e.g. "#0143" */
  tag: string;
  bbox: BBox;
  /** Foot-point in normalized image space [0..1] */
  footImage: Point2D;
  /** Foot-point in real-world metric ground plane (meters) */
  worldPos: Point2D;
  /** Estimated velocity on ground plane (m/s) */
  worldVel: Point2D;
  score: number;
  ageFrames: number;
  missedFrames: number;
}

export interface HomographyCalibration {
  /** 4 ground-plane quad corners in normalized image space [0..1] (TL, TR, BR, BL) */
  imagePoints: [Point2D, Point2D, Point2D, Point2D];
  /** Physical width of the calibrated ground quad in meters */
  widthMeters: number;
  /** Physical height (depth) of the calibrated ground quad in meters */
  heightMeters: number;
}

export interface HomographyMatrix {
  /** Row-major 3x3 matrix mapping normalized image -> world meters */
  forward: number[];
  /** Row-major 3x3 matrix mapping world meters -> normalized image */
  inverse: number[];
}

export interface VoronoiCellData {
  trackId: number;
  tag: string;
  /** Clipped polygon vertices in metric world coordinates (meters) */
  worldPolygon: Point2D[];
  /** Clipped polygon vertices projected back to normalized image space [0..1] */
  imagePolygon: Point2D[];
  /** Polygon centroid in normalized image space [0..1] */
  labelImagePos: Point2D;
  /** Exact metric personal-space area in m² */
  areaSqM: number;
  /** Effective personal radius sqrt(area / pi) in meters */
  effectiveRadiusM: number;
  /** Distance to nearest pedestrian in meters */
  nearestDistM: number;
  /** Hall's Proxemics classification */
  zone: ProxemicZone;
  /** IDs of Delaunay/Voronoi neighbors */
  neighborIds: number[];
}

export interface ContactEdge {
  aId: number;
  bId: number;
  aTag: string;
  bTag: string;
  /** Whether the pair is currently within distance threshold */
  active: boolean;
  /** Current metric distance (m) */
  currentDistM: number;
  /** Minimum recorded distance during contact (m) */
  minDistM: number;
  /** Cumulative contact duration in seconds */
  durationSec: number;
  /** Exponential-decay epidemiological exposure score */
  exposureScore: number;
  /** Timestamp (sim/video seconds) of first contact */
  firstContactSec: number;
  /** Timestamp (sim/video seconds) of most recent contact */
  lastContactSec: number;
}

export interface ContactTraceConfig {
  /** Close-contact distance threshold in meters (WHO/CDC default: 2.0m) */
  distanceThresholdM: number;
  /** Minimum sustained contact duration (s) to classify as confirmed exposure */
  minDurationSec: number;
  /** Grace window (s) before closing an episode during brief occlusion */
  occlusionGraceSec: number;
  /** Maximum Voronoi personal-space clip radius in meters (Hall Public: 3.6m) */
  maxVoronoiRadiusM: number;
}

export interface CrowdTelemetry {
  population: number;
  avgAreaSqM: number;
  medianRadiusM: number;
  dominantZone: ProxemicZone;
  /** Composite exposure/density bar index (0.0 - 10.0) */
  barIndex: number;
  activeContacts: number;
  confirmedExposures: number;
  fps: number;
}

export interface IndexTraceResult {
  indexId: number;
  firstDegreeIds: Set<number>;
  secondDegreeIds: Set<number>;
  edges: ContactEdge[];
}
