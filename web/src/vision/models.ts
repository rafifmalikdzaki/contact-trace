export type BrowserModelId =
  | 'onnx-community/dfine_n_coco-ONNX'
  | 'onnx-community/rfdetr_medium-ONNX'
  | 'onnx-community/rtdetr_r18vd_coco_o365';

export interface ModelSpec {
  id: BrowserModelId;
  name: string;
  paper: string;
  params: string;
  cocoAp: string;
  description: string;
  dtype: 'fp32' | 'fp16' | 'q8';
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

export const DEFAULT_HF_SPACE_URL =
  typeof window !== 'undefined' && window.location.hostname.endsWith('.hf.space')
    ? window.location.origin
    : 'https://pytholove-contact-trace-api.hf.space';
