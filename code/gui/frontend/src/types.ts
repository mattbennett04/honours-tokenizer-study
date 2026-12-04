export type DomainType = 'nl' | 'code' | 'mixed';
export type TokenizerType = 'bpe' | 'byte_level_bpe' | 'wordpiece' | 'unigram' | 'word_level';
export type NoiseLevel = 'clean' | 'low' | 'medium' | 'high';
export type TrainingStatus = 'idle' | 'running' | 'done' | 'error';

export interface DataNodeData extends Record<string, unknown> {
  label: string;
  domain: DomainType;
  noisy: boolean;
  noiseLevel: NoiseLevel;
  split: 'train' | 'val' | 'test';
  dataAmount: number;       // numeric value
  dataUnit: 'chars' | 'MB'; // unit toggle
}

export interface UploadedFileMeta {
  name: string;
  rawBytes: number;
  accepted: boolean;
  reason: string;
}

export interface UploadedDataNodeData extends Record<string, unknown> {
  label: string;
  domain: DomainType;
  files: UploadedFileMeta[];
  corpusBytes: number;
  status: 'idle' | 'uploading' | 'done' | 'error';
  error?: string;
}

export interface TokenizerNodeData extends Record<string, unknown> {
  label: string;
  tokenizerType: TokenizerType;
  vocabSize: number;
  status: TrainingStatus;
  trainedDomain?: string;
  /* "true for the report's tokenizers dragged from the palette - read-only, already trained" */
  pretrained?: boolean;
  intrinsic?: Record<string, number | null>;
}

/* test-set results from language_model/results.json (evaluate_lm.py), only for the report's models */
export interface TestResults {
  bits_per_char: number;
  bits_per_char_excl_unk?: number;
  bits_per_byte?: number;
  perplexity: number;
  top1_accuracy?: number;
  top5_accuracy?: number;
  tokens_per_char?: number;
  unk_token_rate?: number;
  unk_char_rate?: number;
  n_params?: number;
}

export interface ModelNodeData extends Record<string, unknown> {
  label: string;
  modelType: 'gpt' | 'classifier';
  status: TrainingStatus;
  epochs: number;
  batchSize: number;
  contextLen: number;
  nLayer: number;
  nHead: number;
  nEmbd: number;
  lr: number;
  maxDocs?: number;
  /* "true for the report's models dragged from the palette - read-only, already trained" */
  pretrained?: boolean;
  domain?: string;
  tokenizer?: string;
  nParams?: number;
  results?: {
    bestValLoss: number;
    perplexity: number;
    history: Array<{ epoch: number; train_loss: number; val_loss: number }>;
    test?: TestResults;
  };
}

export interface TrainedTokenizerNodeData extends Record<string, unknown> {
  label: string;
  domain: string;
  tokenizerType: TokenizerType;
  vocabSize: number;
  trainingTime?: number;
}

export interface TrainedModelNodeData extends Record<string, unknown> {
  label: string;
  domain: string;
  tokenizer: string;
  bestValLoss: number;
  perplexity: number;
  history: Array<{ epoch: number; train_loss: number; val_loss: number }>;
}

export interface Job {
  id: string;
  status: TrainingStatus;
  logs: string[];
  nodeId: string;
  action: string;
}
