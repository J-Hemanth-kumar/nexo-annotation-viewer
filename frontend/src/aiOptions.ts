import type { OpenAIReasoningEffort, OpenAIVisionModel } from "./types";

/** Choices shared by the single-frame AI panel and the bulk analysis panel. */
export const VERSION_OPTIONS: { value: 1 | 2 | 3; label: string }[] = [
  { value: 1, label: "Version 1" },
  { value: 2, label: "Version 2" },
  { value: 3, label: "Version 3" },
];

export const MODEL_OPTIONS: { value: OpenAIVisionModel; label: string }[] = [
  { value: "gpt-6.2-sol", label: "6.2 sol" },
  { value: "gpt-6.1-terra", label: "6.1 terra" },
  { value: "gpt-6-luna", label: "6 luna" },
];

export const REASONING_EFFORT_OPTIONS: {
  value: OpenAIReasoningEffort;
  label: string;
}[] = [
  { value: "low", label: "Low" },
  { value: "medium", label: "Medium" },
  { value: "high", label: "High" },
  { value: "xhigh", label: "Xhigh" },
  { value: "max", label: "Max" },
];

export function parseVersion(value: string): 1 | 2 | 3 {
  return value === "3" ? 3 : value === "2" ? 2 : 1;
}

export function isVisionModel(value: string): value is OpenAIVisionModel {
  return MODEL_OPTIONS.some((option) => option.value === value);
}

export function isReasoningEffort(
  value: string,
): value is OpenAIReasoningEffort {
  return REASONING_EFFORT_OPTIONS.some((option) => option.value === value);
}

/** The three settings that identify one saved AI analysis. */
export type AnalysisSettings = {
  version: 1 | 2 | 3;
  model: OpenAIVisionModel;
  reasoningEffort: OpenAIReasoningEffort;
};
