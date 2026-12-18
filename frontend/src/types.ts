export type SideStats = {
  rows_total: number;
  rows_invalid: number;
  rows_filtered: number;
  rows_off_screen: number;
  boxes_used: number;
  annotated_frames: number;
  source_name: string;
};

export type Metadata = {
  session_id: string;
  video: string;
  fps: number;
  duration_seconds: number;
  video_width: number;
  video_height: number;
  sample_interval_seconds: number;
  total_sampled_frames: number;
  comparison_frames: number[];
  audited: SideStats;
  unaudited: SideStats;
  annotations_ready: boolean;
};

export type FrameSide = {
  image: string;
  box_count: number;
  labels: string[];
};

export type Comparison = {
  sample_number: number;
  timestamp_seconds: number;
  source_frame_index: number;
  audited: FrameSide;
  unaudited: FrameSide;
};

export type AIFrame = {
  sample_number: number;
  timestamp_seconds: number;
  source_frame_index: number;
  image: string;
  width: number;
  height: number;
};

export type ReviewFrame = AIFrame & {
  audited: FrameSide;
  unaudited: FrameSide;
};

export type AIDetection = {
  brand: string | null;
  location_category: string | null;
  location_sub_category: string | null;
  bbox_1000: number[];
};

export type AIHoleNumber = {
  hole_number: number;
  bbox_1000: number[];
};

export type OpenAIVisionModel =
  | "gpt-6.2-sol"
  | "gpt-6.1-terra"
  | "gpt-6-luna";

export type AIResult = {
  sample_number: number;
  analysis_version: 1 | 2;
  timestamp_seconds: number;
  source_frame_index: number;
  brand_list: AIDetection[];
  hole_number_list: AIHoleNumber[];
  model: string;
  annotated_image?: string;
  cached_image_only?: boolean;
};
