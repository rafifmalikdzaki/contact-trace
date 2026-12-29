export type BrowserModelId =
  | 'onnx-community/dfine_n_coco-ONNX'
  | 'onnx-community/rtdetr_r18vd';

export interface ModelSpec {
  id: BrowserModelId;
  name: string;
  paper: string;
  params: string;
  description: string;
  dtype: 'fp32' | 'fp16' | 'q8';
}

export const BROWSER_MODELS: ModelSpec[] = [
  {
    id: 'onnx-community/dfine_n_coco-ONNX',
    name: 'D-FINE Nano',
    paper: 'ICLR 2025 Spotlight',
    params: '3.8M',
    description: 'NMS-free Fine-Grained Distribution Refinement transformer. Fastest SOTA browser detector.',
    dtype: 'fp32',
  },
  {
    id: 'onnx-community/rtdetr_r18vd',
    name: 'RT-DETR R18',
    paper: 'CVPR 2024',
    params: '20M',
    description: 'Real-Time Detection Transformer with ResNet-18vd backbone. Strong crowded-scene recall.',
    dtype: 'q8',
  },
];

export const DEFAULT_HF_SPACE_URL = 'https://pytholove-contact-trace-api.hf.space';
