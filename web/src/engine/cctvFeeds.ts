import type { HomographyCalibration } from './types';
import type { SpaceModelKey } from '../vision/models';

export type CctvFeedId = 'shibuya' | 'oxford' | 'zurich' | 'pets2009';

export interface CctvFeedSpec {
  id: CctvFeedId;
  camCode: string;
  name: string;
  location: string;
  durationLabel: string;
  description: string;
  license: string;
  videoUrl: string;
  precomputedJsonUrl: string;
  defaultModelKey: SpaceModelKey;
  defaultTiled: boolean;
  defaultConfidence: number;
  defaultMaxVoronoiRadiusM: number;
  calibration: HomographyCalibration;
}

export const CCTV_FEEDS: CctvFeedSpec[] = [
  {
    id: 'shibuya',
    camCode: 'CAM-01',
    name: 'Shibuya Scramble',
    location: 'Tokyo, JP',
    durationLabel: '24s',
    description: 'High-density urban pedestrian scramble crossing outside Tsutaya.',
    license: 'CC BY-SA 4.0 (Wikimedia Commons)',
    videoUrl: './samples/shibuya-crossing.mp4',
    precomputedJsonUrl: './samples/shibuya-crossing-dfine.json',
    defaultModelKey: 'dfine-small',
    defaultTiled: true,
    defaultConfidence: 0.24,
    defaultMaxVoronoiRadiusM: 3.2,
    calibration: {
      imagePoints: [
        { x: 0.06, y: 0.30 },
        { x: 0.94, y: 0.32 },
        { x: 0.98, y: 0.86 },
        { x: 0.02, y: 0.84 },
      ],
      widthMeters: 28,
      heightMeters: 20,
    },
  },
  {
    id: 'oxford',
    camCode: 'CAM-02',
    name: 'Oxford Town Centre',
    location: 'Oxford, UK',
    durationLabel: '30s',
    description: 'Elevated high-street boulevard with steady pedestrian flow and benches.',
    license: 'Academic Benchmark (Oxford Town Centre)',
    videoUrl: './samples/oxford-town.mp4',
    precomputedJsonUrl: './samples/oxford-town-dfine.json',
    defaultModelKey: 'dfine-small',
    defaultTiled: false,
    defaultConfidence: 0.28,
    defaultMaxVoronoiRadiusM: 3.4,
    calibration: {
      imagePoints: [
        { x: 0.36, y: 0.04 },
        { x: 0.96, y: 0.08 },
        { x: 0.86, y: 0.96 },
        { x: 0.02, y: 0.88 },
      ],
      widthMeters: 14,
      heightMeters: 22,
    },
  },
  {
    id: 'zurich',
    camCode: 'CAM-03',
    name: 'Zurich Tram Stop',
    location: 'Zurich, CH',
    durationLabel: '32s',
    description: 'Overhead tram platform with small natural crowds and occasional boarding.',
    license: 'Academic Benchmark (ETH BIWI Hotel)',
    videoUrl: './samples/zurich-tram.mp4',
    precomputedJsonUrl: './samples/zurich-tram-dfine.json',
    defaultModelKey: 'dfine-small',
    defaultTiled: false,
    defaultConfidence: 0.24,
    defaultMaxVoronoiRadiusM: 3.2,
    calibration: {
      imagePoints: [
        { x: 0.03, y: 0.20 },
        { x: 0.97, y: 0.20 },
        { x: 0.97, y: 0.86 },
        { x: 0.03, y: 0.86 },
      ],
      widthMeters: 14,
      heightMeters: 9,
    },
  },
  {
    id: 'pets2009',
    camCode: 'CAM-04',
    name: 'PETS 2009 Campus',
    location: 'Reading, UK',
    durationLabel: '35s',
    description: 'Outdoor campus walkway with converging and dispersing small pedestrian groups.',
    license: 'Apache 2.0 (OpenCV / PETS 2009)',
    videoUrl: './samples/cctv-plaza.mp4',
    precomputedJsonUrl: './samples/cctv-plaza-dfine.json',
    defaultModelKey: 'dfine-small',
    defaultTiled: false,
    defaultConfidence: 0.30,
    defaultMaxVoronoiRadiusM: 3.6,
    calibration: {
      imagePoints: [
        { x: 0.04, y: 0.31 },
        { x: 0.92, y: 0.24 },
        { x: 0.98, y: 0.84 },
        { x: 0.02, y: 0.45 },
      ],
      widthMeters: 22,
      heightMeters: 12,
    },
  },
];
