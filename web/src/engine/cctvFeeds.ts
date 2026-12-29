import type { HomographyCalibration } from './types';

export type CctvFeedId = 'shibuya' | 'pets2009' | 'corridor' | 'aisle';

export interface CctvFeedSpec {
  id: CctvFeedId;
  camCode: string;
  name: string;
  location: string;
  description: string;
  license: string;
  videoUrl: string;
  precomputedJsonUrl: string;
  defaultConfidence: number;
  defaultMaxVoronoiRadiusM: number;
  calibration: HomographyCalibration;
}

export const CCTV_FEEDS: CctvFeedSpec[] = [
  {
    id: 'shibuya',
    camCode: 'CAM-01',
    name: 'Shibuya Scramble',
    location: 'Tokyo, Japan',
    description: 'High-density urban pedestrian scramble crossing outside Tsutaya.',
    license: 'CC BY-SA 4.0 (Wikimedia Commons)',
    videoUrl: './samples/shibuya-crossing.mp4',
    precomputedJsonUrl: './samples/shibuya-crossing-dfine.json',
    defaultConfidence: 0.25,
    defaultMaxVoronoiRadiusM: 3.2,
    calibration: {
      imagePoints: [
        { x: 0.06, y: 0.26 },
        { x: 0.94, y: 0.28 },
        { x: 0.98, y: 0.84 },
        { x: 0.02, y: 0.82 },
      ],
      widthMeters: 28,
      heightMeters: 20,
    },
  },
  {
    id: 'pets2009',
    camCode: 'CAM-02',
    name: 'PETS 2009 Plaza',
    location: 'Reading, UK',
    description: 'Classic multi-pedestrian campus walkway benchmark sequence.',
    license: 'Apache 2.0 (OpenCV / PETS 2009)',
    videoUrl: './samples/cctv-plaza.mp4',
    precomputedJsonUrl: './samples/cctv-plaza-dfine.json',
    defaultConfidence: 0.35,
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
  {
    id: 'corridor',
    camCode: 'CAM-03',
    name: 'Indoor Corridor',
    location: 'Hallway CCTV',
    description: 'Elevated indoor wooden-floor corridor for close-range aerosol tracing.',
    license: 'Open Source (Intel IoT DevKit)',
    videoUrl: './samples/cctv-corridor.mp4',
    precomputedJsonUrl: './samples/cctv-corridor-dfine.json',
    defaultConfidence: 0.35,
    defaultMaxVoronoiRadiusM: 3.0,
    calibration: {
      imagePoints: [
        { x: 0.03, y: 0.49 },
        { x: 0.96, y: 0.49 },
        { x: 0.86, y: 0.98 },
        { x: 0.11, y: 0.98 },
      ],
      widthMeters: 9,
      heightMeters: 6,
    },
  },
  {
    id: 'aisle',
    camCode: 'CAM-04',
    name: 'Retail Store Aisle',
    location: 'Indoor Retail',
    description: 'Overhead narrow retail aisle for sustained shopper proximity monitoring.',
    license: 'Open Source (Intel IoT DevKit)',
    videoUrl: './samples/cctv-aisle.mp4',
    precomputedJsonUrl: './samples/cctv-aisle-dfine.json',
    defaultConfidence: 0.3,
    defaultMaxVoronoiRadiusM: 2.8,
    calibration: {
      imagePoints: [
        { x: 0.32, y: 0.22 },
        { x: 0.62, y: 0.22 },
        { x: 0.82, y: 0.96 },
        { x: 0.16, y: 0.96 },
      ],
      widthMeters: 4.5,
      heightMeters: 10,
    },
  },
];
