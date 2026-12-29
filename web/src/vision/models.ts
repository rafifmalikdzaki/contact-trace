export type BrowserModelId =
  | 'onnx-community/dfine_n_coco-ONNX'
  | 'onnx-community/rfdetr_medium-ONNX'
  | 'onnx-community/rtdetr_r18vd_coco_o365';

export type SpaceModelKey =
  | 'dfine-nano'
  | 'dfine-small'
  | 'rtdetr-v2-r18'
  | 'rfdetr-base';

export interface ModelSpec {
  id: BrowserModelId;
  name: string;
  paper: string;
  params: string;
  cocoAp: string;
  description: string;
  dtype: 'fp32' | 'fp16' | 'q8';
}

export interface SpaceModelMeta {
  key: SpaceModelKey;
  name: string;
  hf_id: string;
  paper: string;
  params: string;
  coco_ap: string;
  description: string;
  loaded?: boolean;
}

export const BROWSER_MODELS: ModelSpec[] = [
  {
    id: 'onnx-community/dfine_n_coco-ONNX',
    name: 'D-FINE Nano',
    paper: 'ICLR 2025',
    params: '3.8M',
    cocoAp: '42.8 AP',
    description:
      'Ultra-fast NMS-free Fine-Grained Distribution Refinement transformer for real-time WebGPU/WASM.',
    dtype: 'fp32',
  },
  {
    id: 'onnx-community/rfdetr_medium-ONNX',
    name: 'RF-DETR Medium',
    paper: 'ICLR 2026',
    params: '33.7M',
    cocoAp: '54.7 AP',
    description:
      'DINOv2-backed NAS Detection Transformer (Roboflow/CMU). Highest accuracy browser-native SOTA.',
    dtype: 'q8',
  },
  {
    id: 'onnx-community/rtdetr_r18vd_coco_o365',
    name: 'RT-DETR R18 O365',
    paper: 'Objects365 + COCO',
    params: '20M',
    cocoAp: '49.2 AP',
    description:
      'Objects365-pretrained real-time DETR with strong crowded-pedestrian generalization.',
    dtype: 'q8',
  },
];

export const DEFAULT_SPACE_MODELS: SpaceModelMeta[] = [
  {
    key: 'dfine-nano',
    name: 'D-FINE Nano',
    hf_id: 'ustc-community/dfine-nano-coco',
    paper: 'ICLR 2025 Spotlight',
    params: '3.8M',
    coco_ap: '42.8 AP',
    description: 'Fastest NMS-free transformer on CPU/GPU.',
  },
  {
    key: 'dfine-small',
    name: 'D-FINE Small O365',
    hf_id: 'ustc-community/dfine-small-obj2coco',
    paper: 'ICLR 2025 + O365',
    params: '10.2M',
    coco_ap: '48.5 AP',
    description: 'Higher recall in dense overhead crowds.',
  },
  {
    key: 'rtdetr-v2-r18',
    name: 'RT-DETRv2 R18',
    hf_id: 'PekingU/rtdetr_v2_r18vd',
    paper: 'RT-DETRv2',
    params: '20.0M',
    coco_ap: '47.9 AP',
    description: 'Multi-scale deformable attention DETR.',
  },
  {
    key: 'rfdetr-base',
    name: 'RF-DETR Base',
    hf_id: 'roboflow/rf-detr-base',
    paper: 'ICLR 2026 (DINOv2)',
    params: '29.0M',
    coco_ap: '53.3 AP',
    description: 'DINOv2-backed NAS transformer.',
  },
];

export const IS_NATIVE_HF_SPACE =
  typeof window !== 'undefined' &&
  window.location.hostname.endsWith('.hf.space');

export const DEFAULT_HF_SPACE_URL = IS_NATIVE_HF_SPACE
  ? window.location.origin
  : 'https://pytholove-contact-trace-api.hf.space';
