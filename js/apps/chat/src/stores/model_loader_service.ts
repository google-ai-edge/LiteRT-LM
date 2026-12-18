/**
 * Copyright 2026 The ODML Authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import {ActivationDataType, Backend, type CachedModelInfo, Engine, type EngineConfig, getOrLoadGlobalLiteRtLm, GpuArtisanConfig, KvCacheType, type ModelCache, type ModelInput, type ModelLoadProgress, type ModelSource, parseHuggingFaceUri, resolveModel, SpeculativeDecodingMode} from '@litert-lm/core';
import {getCacheKey, getDefaultModelCache, importModel} from '@litert-lm/core/model-cache';

import {LocalDirectoryService} from './local_directory_service.js';
import {parseModelReference} from './model_reference.js';
import {CPU_TEXT_WASM_WARNING_LABEL, CustomModel, DEFAULT_EXPERIMENTAL_CONFIG, DEFAULT_MODEL_CONFIG, EXPERIMENTAL_SETTING_KEYS, formatCachedBytes, getModalityConfigs, getModelKey, LEGACY_MODEL_PATHS, MODALITIES, ModalityConfig, type ModelLists, MODELS, ModelSettings} from './settings_store.js';

export {getModelKey};

/** Converts a modality's backend setting into `@litert-lm/core`'s `Backend`. */
export function toOptionalBackend({backend}: ModalityConfig): Backend|undefined {
  if (backend === 'off') return undefined;
  return backend === 'cpu' ? Backend.CPU : Backend.GPU;
}

/** Returns the activation precision override, which only applies on GPU. */
export function toActivationDataType({backend, precision}: ModalityConfig):
    ActivationDataType|undefined {
  if (backend !== 'gpu' || precision === 'default') return undefined;
  return precision === 'fp32' ? ActivationDataType.FLOAT32 :
                                ActivationDataType.FLOAT16;
}

const SUPPRESSED_WARNING_PATTERNS = [
  /mel_filterbank\.cc:.*Missing \d+ bands\s+starting at \d+ in mel-frequency design\./,
  /tasks\.cc:.*Failed to get (?:prefill|decode) profile summary: UNIMPLEMENTED: GetProfileSummary not implemented for backend: GpuArtisan/,
];

const WASM_OOM_ERROR_PATTERN =
    /out of memory|\boom\b|cannot enlarge memory|cannot allocate|allocation failed|bad_alloc|array buffer allocation|invalid (?:typed )?array (?:buffer )?length|resource_exhausted|failed to (?:allocate|reserve) memory/i;

const WASM_ABORT_TRAP_PATTERN =
    /\b(?:RuntimeError:\s*)?(?:Aborted\([^)]*\)|(?:unreachable|memory access out of bounds)\b)/i;

const CORE_FETCH_ERROR_PATTERN =
    /^Failed to fetch model file from (.+):\s+(\d{3})(?:\s+(.*))?$/;

const CORE_HF_ACCESS_ERROR_PATTERN =
    /^Couldn't access (hf:\/\/.+?):\s+(?:(401|403)(?:\s+([^.]*))?|.+?)\.\s+The repo may not exist/;

const CORE_HF_RESOLVE_ERROR_PATTERN =
    /^Couldn't resolve (hf:\/\/.+?):\s+(\d{3})(?:\s+(.*))?$/;

function formatHuggingFaceAccessDenied(status?: number): string {
  const prefix =
      status !== undefined ? `Access denied (HTTP ${status})` : 'Access denied';
  return `${prefix}: this Hugging Face model may be gated or private and requires authentication or access approval. Sign in on Hugging Face to download the .litertlm file and load it via Upload or Local Folder.`;
}

function formatCoreHttpError(firstLine: string): string|undefined {
  const fetchMatch = CORE_FETCH_ERROR_PATTERN.exec(firstLine);
  if (fetchMatch) {
    const modelUrl = fetchMatch[1] ?? '';
    const status = Number(fetchMatch[2]);
    const statusText = fetchMatch[3] ?? '';
    if (status >= 200 && status < 300) {
      return 'Model response body is empty.';
    }
    return formatFetchModelError(status, statusText, modelUrl);
  }
  const hfAccessMatch = CORE_HF_ACCESS_ERROR_PATTERN.exec(firstLine);
  if (hfAccessMatch) {
    const status = hfAccessMatch[2] ? Number(hfAccessMatch[2]) : undefined;
    return formatHuggingFaceAccessDenied(status);
  }
  const hfResolveMatch = CORE_HF_RESOLVE_ERROR_PATTERN.exec(firstLine);
  if (hfResolveMatch) {
    const modelUrl = hfResolveMatch[1] ?? '';
    const status = Number(hfResolveMatch[2]);
    const statusText = hfResolveMatch[3] ?? '';
    return formatFetchModelError(status, statusText, modelUrl);
  }
  return undefined;
}

/**
 * Formats an error thrown while loading or compiling a model into an actionable
 * status message without dumping raw multi-line WASM stack traces.
 */
export function formatModelLoadError(
    err: unknown, settings: ModelSettings&ModelLists): string {
  const error = err as {name?: string; message?: string} | null | undefined;
  if (error?.name === 'AbortError') {
    return 'Model download cancelled by user.';
  }
  const rawMessage = (typeof error?.message === 'string' && error.message) ?
      error.message :
      String(err);
  const firstLine = rawMessage.split('\n')[0]!.trim();
  const modalities = getModalityConfigs(settings);
  const usesCpu = MODALITIES.some(m => modalities[m].backend === 'cpu');

  if (WASM_OOM_ERROR_PATTERN.test(rawMessage)) {
    if (usesCpu) {
      return `Failed to load model: out of WASM memory on CPU. Switch backend to GPU in Experimental settings or try a smaller model (${
          CPU_TEXT_WASM_WARNING_LABEL} or less).`;
    }
    return 'Failed to load model: out of memory. Close other tabs or try a smaller model.';
  }
  if (usesCpu &&
      (error?.name === 'RuntimeError' ||
       WASM_ABORT_TRAP_PATTERN.test(rawMessage))) {
    return `Failed to load model: WASM aborted while loading on CPU (likely out of WASM memory). Switch backend to GPU in Experimental settings or try a smaller model (${
        CPU_TEXT_WASM_WARNING_LABEL} or less).`;
  }
  const httpError = formatCoreHttpError(firstLine);
  if (httpError) {
    return `Failed to load model: ${httpError}`;
  }
  return `Failed to load model: ${firstLine || rawMessage}`;
}

function isHuggingFaceUrl(modelUrl: string): boolean {
  if (modelUrl.startsWith('hf://')) return true;
  try {
    const hostname = new URL(modelUrl).hostname.toLowerCase();
    return hostname === 'huggingface.co' ||
        hostname.endsWith('.huggingface.co') || hostname === 'hf.co' ||
        hostname.endsWith('.hf.co');
  } catch {
    return false;
  }
}

/**
 * Formats a non-OK HTTP model download response into a concise, actionable
 * error message, handling empty HTTP/2 `statusText` and 401/403 gated or
 * private model access errors.
 */
export function formatFetchModelError(
    status: number, statusText: string, modelUrl: string): string {
  const trimmedStatusText = statusText.trim();

  if (status === 401 || status === 403) {
    if (isHuggingFaceUrl(modelUrl)) {
      return formatHuggingFaceAccessDenied(status);
    }
    return `Access denied (HTTP ${
        status}): authentication or permission is required to download this model. Download the .litertlm file and load it locally via Upload or Local Folder.`;
  }

  if (status === 404) {
    return 'Model file not found (HTTP 404). Check that the URL or repository path is valid.';
  }

  return trimmedStatusText ? `HTTP ${status} ${trimmedStatusText}` :
                             `HTTP ${status}`;
}

/**
 * Maximum number of images in a conversation. Artisan models reserve GPU memory
 * for this many images' embeddings when the model is loaded.
 */
export const MAX_NUM_IMAGES = 8;

/**
 * `@litert-lm/core`'s effective defaults for `GpuArtisanConfig` (from C++
 * `litert::lm::GpuArtisanConfig` in `llm_executor_settings.h`).
 */
export const CORE_GPU_ARTISAN_DEFAULTS: Readonly<GpuArtisanConfig> = {
  num_output_candidates: 1,
  wait_for_weight_uploads: false,
  num_decode_steps_per_sync: 1,
  sequence_batch_size: 0,
  supported_lora_ranks: [],
  max_top_k: 64,
  enable_decode_logits: false,
  enable_external_embeddings: false,
  use_submodel: false,
  use_autosized_ringbuffers: false,
  head_chunked_attention_mib: 0,
  kv_cache_type: KvCacheType.DEFAULT,
  num_draft_tokens: 0,
};

type EngineOptionsInput = ModelSettings&ModelLists;

/**
 * Builds the `GpuArtisanConfig` used by the app on GPU text, starting from
 * `CORE_GPU_ARTISAN_DEFAULTS`. Shared with `buildModelCodeSnippet` so the app
 * and generated snippet cannot drift. Returns `undefined` when text runs on
 * CPU.
 */
export function buildGpuBackendConfig(settings: EngineOptionsInput):
    GpuArtisanConfig|undefined {
  const modalities = getModalityConfigs(settings);
  if (modalities.text.backend === 'cpu') {
    return undefined;
  }
  const samplerType = settings.samplerType ?? DEFAULT_MODEL_CONFIG.samplerType;
  const topK = settings.topK ?? DEFAULT_MODEL_CONFIG.topK;
  // Greedy sampling uses k=1 and skips the reload that changes max_top_k
  // (see `ModelLoaderService.needsModelReload`).
  const maxTopK =
      samplerType === 'greedy' ? DEFAULT_MODEL_CONFIG.topK : Math.max(1, topK);
  return {
    ...CORE_GPU_ARTISAN_DEFAULTS,
    supported_lora_ranks: [...CORE_GPU_ARTISAN_DEFAULTS.supported_lora_ranks],
    num_decode_steps_per_sync: 3,
    max_top_k: maxTopK,
    use_autosized_ringbuffers: settings.useAutosizedRingbuffers ??
        DEFAULT_EXPERIMENTAL_CONFIG.useAutosizedRingbuffers,
  };
}

/** Engine options derived from `ModelSettings` for `Engine.create()`. */
export interface UserEngineOptions {
  backend?: Backend;
  activationDataType?: ActivationDataType;
  maxNumTokens: number;
  maxNumImages?: number;
  backendConfig?: GpuArtisanConfig;
  visionBackend?: Backend;
  visionActivationDataType?: ActivationDataType;
  audioBackend?: Backend;
  audioActivationDataType?: ActivationDataType;
  speculativeDecodingConfig?: {mode: SpeculativeDecodingMode};
}

/**
 * Derives `@litert-lm/core` `Engine.create()` options from the user's current
 * settings. Shared with the code snippet generator so the two cannot drift.
 */
export function getUserEngineOptions(
    settings: EngineOptionsInput): UserEngineOptions {
  const modalities = getModalityConfigs(settings);
  const useCpuText = modalities.text.backend === 'cpu';
  const visionEnabled = modalities.vision.backend !== 'off';
  const contextLength =
      settings.contextLength ?? DEFAULT_MODEL_CONFIG.contextLength;
  return {
    backend: useCpuText ? Backend.CPU : undefined,
    activationDataType: toActivationDataType(modalities.text),
    maxNumTokens: contextLength,
    maxNumImages: !useCpuText ? (visionEnabled ? MAX_NUM_IMAGES : 0) :
                                undefined,
    backendConfig: buildGpuBackendConfig(settings),
    visionBackend: toOptionalBackend(modalities.vision),
    visionActivationDataType: toActivationDataType(modalities.vision),
    audioBackend: toOptionalBackend(modalities.audio),
    audioActivationDataType: toActivationDataType(modalities.audio),
    speculativeDecodingConfig: settings.enableSpeculativeDecoding ?
        {mode: SpeculativeDecodingMode.ADAPTIVE} :
        undefined,
  };
}

/**
 * Builds the `EngineConfig` passed to `Engine.create()` for `settings`
 * (excluding the UI-only `benchmarkEnabled` telemetry flag).
 */
export function buildUserEngineConfig(
    model: ModelInput, settings: EngineOptionsInput): EngineConfig {
  const engineOpts = getUserEngineOptions(settings);
  return {
    model,
    // Without a backend, Engine.create() picks GPU or GPU_ARTISAN.
    ...(engineOpts.backend !== undefined ? {backend: engineOpts.backend} : {}),
    ...(engineOpts.activationDataType !== undefined ?
            {activationDataType: engineOpts.activationDataType} :
            {}),
    maxNumTokens: engineOpts.maxNumTokens,
    // Artisan (GPU_ARTISAN) models reserve GPU memory up front for this many
    // images' embeddings per conversation (C++ defaults max_num_images to 4
    // even when visionBackend is unset). Pass 0 when Vision is off on GPU
    // text to skip that allocation, and omit when text runs on CPU.
    ...(engineOpts.maxNumImages !== undefined ?
            {maxNumImages: engineOpts.maxNumImages} :
            {}),
    ...(engineOpts.backendConfig !== undefined ?
            {backendConfig: engineOpts.backendConfig} :
            {}),
    ...(engineOpts.visionBackend !== undefined ?
            {visionBackend: engineOpts.visionBackend} :
            {}),
    ...(engineOpts.visionActivationDataType !== undefined ? {
      visionActivationDataType: engineOpts.visionActivationDataType,
    } :
                                                            {}),
    ...(engineOpts.audioBackend !== undefined ?
            {audioBackend: engineOpts.audioBackend} :
            {}),
    ...(engineOpts.audioActivationDataType !== undefined ? {
      audioActivationDataType: engineOpts.audioActivationDataType,
    } :
                                                           {}),
    // The drafter can only be loaded when the engine is created, so this can't
    // be changed per session. ADAPTIVE only speculates while it's faster than
    // decoding normally. Models without a drafter can't use speculative
    // decoding.
    ...(engineOpts.speculativeDecodingConfig ? {
      speculativeDecodingConfig: engineOpts.speculativeDecodingConfig,
    } :
                                               {}),
  };
}

/** Legacy localStorage key removed after migrating to the SDK's `ModelCache`. */
const LEGACY_HF_MODEL_URLS_KEY = 'litertlm-hf-model-urls';
/** Legacy Cache API cache name used before migrating to the SDK's `ModelCache`. */
const LEGACY_CACHE_NAME = 'litertlm-models';
/** Entry URL prefix used by `@litert-lm/core/model-cache` manifests/sections. */
const MODEL_CACHE_ENTRY_URL_PREFIX = 'https://litertlm-model-cache.invalid/';

const BUILT_IN_HF_MODELS = new Map(MODELS.map(m => [m.path, m]));
const HF_RESOLVE_URL_PATTERN =
    /^https:\/\/huggingface\.co\/([^/]+\/[^/]+)\/resolve\/([^/]+)\/([^?#]+)$/;

function parseHfResolveUrl(
    url: string): {repo: string; revision: string; path: string}|undefined {
  const match = HF_RESOLVE_URL_PATTERN.exec(url);
  if (!match) return undefined;
  return {
    repo: match[1]!,
    revision: safeDecodeUriComponent(match[2]!),
    path: safeDecodeUriComponent(match[3]!),
  };
}

function safeDecodeUriComponent(raw: string): string {
  try {
    return decodeURIComponent(raw);
  } catch {
    return raw;
  }
}

/**
 * Synthesizes a displayable `CustomModel` entry for a cached key in
 * `ModelLoaderService.cachedModels` when its settings entry is missing.
 */
export function inferCustomModelFromCacheKey(
    cacheKey: string, sizeBytes: number): CustomModel {
  const size = formatCachedBytes(sizeBytes);
  if (cacheKey.startsWith('https://local-model/')) {
    const rawName = cacheKey.slice('https://local-model/'.length);
    const filename = safeDecodeUriComponent(rawName) || 'model.litertlm';
    return {
      name: filename.replace(/\.litertlm$/i, '') || filename,
      filename,
      path: cacheKey,
      size,
    };
  }
  const hfMatch = HF_RESOLVE_URL_PATTERN.exec(cacheKey);
  if (hfMatch) {
    const repo = hfMatch[1] ?? '';
    const filename = safeDecodeUriComponent(hfMatch[3] ?? 'model.litertlm');
    const repoName = repo.split('/').pop() || repo;
    const stem = filename.replace(/\.litertlm$/i, '');
    return {
      name: (stem === repoName || stem === 'model') ? repoName :
                                                      `${repoName} (${stem})`,
      filename,
      path: cacheKey,
      size,
    };
  }
  if (cacheKey.startsWith('hf://')) {
    const withoutScheme = cacheKey.slice('hf://'.length);
    const repoPart = withoutScheme.split(/[?#@]/)[0] ?? withoutScheme;
    const repoName = repoPart.split('/').pop() || repoPart;
    return {
      name: repoName,
      filename: `${repoName}.litertlm`,
      path: cacheKey,
      size,
    };
  }
  try {
    const parsed = new URL(cacheKey);
    const rawBasename = parsed.pathname.split('/').pop() || cacheKey;
    const filename = safeDecodeUriComponent(rawBasename);
    return {
      name: filename.replace(/\.litertlm$/i, '') || filename,
      filename,
      path: cacheKey,
      size,
    };
  } catch {
    const filename = safeDecodeUriComponent(cacheKey.split('/').pop() || cacheKey);
    return {
      name: filename.replace(/\.litertlm$/i, '') || filename,
      filename,
      path: cacheKey,
      size,
    };
  }
}

/**
 * Wraps `console.warn` to suppress known noisy WASM runtime warnings in the
 * chat app.
 */
export function suppressKnownWasmWarnings(
    consoleObj: Pick<Console, 'warn'> = console) {
  const flaggedWarn = consoleObj.warn as unknown as {
    __litertLmWarningsSuppressed?: boolean;
  };
  if (flaggedWarn.__litertLmWarningsSuppressed) {
    return;
  }
  const originalWarn = consoleObj.warn;
  const wrappedWarn = function(this: unknown, ...args: unknown[]) {
    if (args.length > 0 && typeof args[0] === 'string') {
      const msg = args[0];
      if (SUPPRESSED_WARNING_PATTERNS.some(pattern => pattern.test(msg))) {
        return;
      }
    }
    return originalWarn.apply(this, args);
  };
  (wrappedWarn as unknown as {__litertLmWarningsSuppressed?: boolean})
      .__litertLmWarningsSuppressed = true;
  consoleObj.warn = wrappedWarn;
}

/** Options describing a non-blocking confirmation dialog request. */
export interface ConfirmDialogOptions {
  title: string;
  message: string;
  confirmLabel?: string;
  danger?: boolean;
}

/**
 * Service responsible for downloading, caching, and building the GPU WASM
 * engine.
 */
export class ModelLoaderService {
  isWasmLoaded = false;
  isModelLoading = false;
  metricLoadTime = '-';

  cachedModels = new Map<string, number>();
  downloadProgresses = new Map<string, number>();
  downloadSpeeds = new Map<string, string>();

  engine: Engine|null = null;
  downloadAbortController: AbortController|null = null;
  isDownloadAborted = false;
  private loadGeneration = 0;

  loadedSettings: ModelSettings|null = null;
  /** Asks the user to confirm a destructive action. */
  confirmAction = (options: ConfirmDialogOptions) =>
      Promise.resolve(confirm(options.message));
  /** Returns true when `url` is explicitly pinned in `customModels`. */
  isPinnedCustomUrl: ((url: string) => boolean)|null = null;
  /** Invoked whenever `cachedModels` is refreshed by `updateCacheSize()`. */
  onCacheUpdated: (() => void)|null = null;
  private readonly inMemoryModels = new Map<string, File>();
  private legacyCacheCleaned = false;

  constructor(
      private readonly updateCallback: () => void,
      private readonly updateStatus: (msg: string) => void,
      private readonly localDirService?: LocalDirectoryService,
      private readonly createEngine: typeof Engine.create = Engine.create,
      private readonly loadWasm:
          typeof getOrLoadGlobalLiteRtLm = getOrLoadGlobalLiteRtLm,
      private readonly resolve: typeof resolveModel = resolveModel,
      private readonly getModelCache:
          () => ModelCache|undefined = getDefaultModelCache) {}

  /**
   * Deletes the legacy whole-file `'litertlm-models'` cache in the default
   * Cache Storage and the legacy `localStorage` URL map left over from before
   * migrating to `@litert-lm/core`'s `ModelCache`.
   *
   * Safe even if `CacheApiModelCache` fell back to the default Cache Storage:
   * managed entries (under `MODEL_CACHE_ENTRY_URL_PREFIX`) are never deleted.
   */
  private async cleanupLegacyCache(): Promise<void> {
    if (this.legacyCacheCleaned) return;
    this.legacyCacheCleaned = true;
    try {
      window.localStorage.removeItem(LEGACY_HF_MODEL_URLS_KEY);
    } catch {
      // Ignore storage access errors.
    }
    if (!window.caches || typeof window.caches.has !== 'function') return;
    try {
      if (!(await window.caches.has(LEGACY_CACHE_NAME))) return;
      const legacyCache = await window.caches.open(LEGACY_CACHE_NAME);
      const keys = await legacyCache.keys();
      const legacyKeys = keys.filter(
          req => !req.url.startsWith(MODEL_CACHE_ENTRY_URL_PREFIX));
      if (legacyKeys.length === 0) return;
      // Delete only individual legacy entries rather than deleting the cache
      // itself, which could invalidate an open CacheApiModelCache handle if it
      // fell back to the default Cache Storage bucket.
      for (const req of legacyKeys) {
        await legacyCache.delete(req);
      }
    } catch (e) {
      console.warn('[LiteRT-LM] Failed to clean up legacy model cache:', e);
    }
  }

  /**
   * Returns the built-in `hf://` URI that `entry` corresponds to, or
   * `undefined` if it is a pinned custom model or not a built-in repo.
   */
  private getBuiltInHfUri(entry: CachedModelInfo): string|undefined {
    if (entry.url && this.isPinnedCustomUrl?.(entry.url)) {
      return undefined;
    }
    const parsedUrl = entry.url ? parseHfResolveUrl(entry.url) : undefined;
    const hfRepo = entry.hfRepo ?? parsedUrl?.repo;
    const hfPath = entry.hfPath ?? parsedUrl?.path;
    if (!hfRepo || !hfPath || !/\.litertlm$/i.test(hfPath)) {
      return undefined;
    }
    const candidateUri = `hf://${hfRepo}`;
    return BUILT_IN_HF_MODELS.has(candidateUri) ? candidateUri : undefined;
  }

  /** Returns the `cachedModels` UI key for a `CachedModelInfo` entry. */
  private getUiModelKey(entry: CachedModelInfo): string {
    const builtInUri = this.getBuiltInHfUri(entry);
    if (builtInUri) return builtInUri;
    return entry.url ? getModelKey(entry.url) : entry.key;
  }

  async updateCacheSize() {
    await this.cleanupLegacyCache();
    const cache = this.getModelCache();
    if (!cache?.list) {
      this.cachedModels = new Map(Array.from(
          this.inMemoryModels, ([path, file]) => [getModelKey(path), file.size]));
      this.onCacheUpdated?.();
      this.updateCallback();
      return;
    }
    try {
      const entries = await cache.list();
      const newCachedModels = new Map<string, number>();
      for (const entry of entries) {
        if (entry.url && LEGACY_MODEL_PATHS.has(entry.url)) {
          // A default model's old file, which was replaced by its hf:// URI.
          await cache.delete?.(entry.key);
          continue;
        }
        const key = this.getUiModelKey(entry);
        newCachedModels.set(key, (newCachedModels.get(key) ?? 0) + entry.size);
      }

      this.cachedModels = newCachedModels;
      this.onCacheUpdated?.();
      this.updateCallback();
    } catch (e) {
      console.error('[LiteRT-LM] Failed to calculate model cache size:', e);
    }
  }

  needsModelReload(settings: ModelSettings): boolean {
    if (!this.engine || !this.loadedSettings) return true;
    const loadedMaxTopK = buildGpuBackendConfig(this.loadedSettings)?.max_top_k;
    const nextMaxTopK = buildGpuBackendConfig(settings)?.max_top_k;
    const topKChanged =
        settings.samplerType !== 'greedy' && loadedMaxTopK !== nextMaxTopK;
    return this.loadedSettings.selectedModelPath !==
        settings.selectedModelPath ||
        this.loadedSettings.contextLength !== settings.contextLength ||
        topKChanged ||
        this.loadedSettings.enableSpeculativeDecoding !==
            settings.enableSpeculativeDecoding ||
        EXPERIMENTAL_SETTING_KEYS.some(
            key => this.loadedSettings![key] !== settings[key]);
  }

  async deleteModelFromCache(modelPath: string): Promise<boolean> {
    const confirmDelete = await this.confirmAction({
      title: 'Remove cached weights?',
      message:
          'Remove this model\'s downloaded weights from your browser cache? You can re-download them anytime.',
      confirmLabel: 'Remove Weights',
      danger: true,
    });
    if (!confirmDelete) return false;

    const cache = this.getModelCache();
    if (!cache) {
      const removed = this.inMemoryModels.delete(modelPath) ||
          this.inMemoryModels.delete(getModelKey(modelPath));
      if (removed) {
        this.updateStatus('Model cache removed successfully.');
        await this.updateCacheSize();
      }
      return removed;
    }

    try {
      const targetKey = getModelKey(modelPath);
      let deleted = false;
      if (cache.list && cache.delete) {
        const entries = await cache.list();
        const matching = entries.filter(
            entry => this.getUiModelKey(entry) === targetKey ||
                entry.key === modelPath || entry.key === targetKey ||
                (entry.url !== undefined &&
                 getModelKey(entry.url) === targetKey));
        for (const entry of matching) {
          if (await cache.delete(entry.key)) {
            deleted = true;
          }
        }
      }
      if (!deleted && cache.delete) {
        deleted = await cache.delete(targetKey);
        if (!deleted && targetKey !== modelPath) {
          deleted = await cache.delete(modelPath);
        }
      }
      if (deleted) {
        this.updateStatus('Model cache removed successfully.');
        await this.updateCacheSize();
      }
      return deleted;
    } catch (e) {
      console.error('[LiteRT-LM] Failed to delete model from Cache:', e);
      return false;
    }
  }

  async clearAllCache(onDeleted?: () => void) {
    const confirmClear = await this.confirmAction({
      title: 'Clear all cached models?',
      message:
          'Delete all cached model weights stored in this browser? This will free up disk space.',
      confirmLabel: 'Clear All',
      danger: true,
    });
    if (!confirmClear) return;

    const cache = this.getModelCache();
    if (!cache) {
      this.inMemoryModels.clear();
      this.legacyCacheCleaned = false;
      await this.cleanupLegacyCache();
      this.updateStatus('Model cache cleared successfully.');
      if (onDeleted) onDeleted();
      await this.updateCacheSize();
      return;
    }

    try {
      this.updateStatus('Clearing all cache...');
      if (cache.clear) {
        await cache.clear();
      } else {
        const entries = (await cache.list?.()) ?? [];
        for (const entry of entries) {
          await cache.delete?.(entry.key);
        }
      }
      this.legacyCacheCleaned = false;
      await this.cleanupLegacyCache();
      this.updateStatus('Model cache cleared successfully.');
      if (onDeleted) onDeleted();
      await this.updateCacheSize();
    } catch (e) {
      console.error('[LiteRT-LM] Failed to clear cache:', e);
    }
  }

  async loadModelWeights(
      settings: ModelSettings, onModelLoaded: () => Promise<void>) {
    if (this.isModelLoading) return;

    const generation = ++this.loadGeneration;
    const modelPath = settings.selectedModelPath;
    const modelFilename = modelPath.split('/').pop() || modelPath;
    const modelKey = getModelKey(modelPath);

    this.isModelLoading = true;
    this.isDownloadAborted = false;
    this.updateStatus('Preparing runtime & model...');

    const startTime = performance.now();
    const abortController = new AbortController();
    this.downloadAbortController = abortController;

    try {
      let localDirFile: File|undefined;
      if (modelPath.startsWith('local-dir://')) {
        if (!this.localDirService) {
          throw new Error('Local directory service not available.');
        }
        // Resolve before awaiting Wasm load or engine close so
        // requestPermission() runs within the caller's user activation and a
        // denied prompt does not tear down the active engine.
        this.updateStatus(`Loading local directory model ${modelFilename}...`);
        localDirFile = await this.localDirService.getFile(modelPath);
      }

      if (!this.isWasmLoaded) {
        this.updateStatus('Loading LiteRT WASM runtime...');
        suppressKnownWasmWarnings();
        const wasmPath = (import.meta.env.DEV || import.meta.env.MODE === 'selfcontained') ? './wasm' : undefined;
        await this.loadWasm(wasmPath);
        this.isWasmLoaded = true;
      }

      if (this.engine) {
        try {
          await this.engine.close();
        } catch (e) {
        }
        this.engine = null;
      }

      const cache = this.getModelCache();
      let modelInput: ModelInput;
      let loadedCacheKey: string|undefined;

      if (localDirFile) {
        this.updateStatus(`Loading local directory model ${modelFilename}...`);
        modelInput = localDirFile;
      } else if (modelPath.startsWith('https://local-model/')) {
        if (!cache) {
          const memFile = this.inMemoryModels.get(modelPath) ??
              this.inMemoryModels.get(modelKey);
          if (!memFile) {
            throw new Error(
                'Local model file not found in cache. Please re-upload the file.');
          }
          this.updateStatus(`Loading imported model (${modelFilename})...`);
          modelInput = memFile;
        } else {
          const cached = await cache.get({url: modelPath});
          if (!cached) {
            throw new Error(
                'Local model file not found in cache. Please re-upload the file.');
          }
          this.updateStatus(`Loading cached weights (${modelFilename})...`);
          modelInput = modelPath;
        }
      } else if (modelPath.startsWith('hf://')) {
        const resolved = await this.resolveHfModelForLoad(
            modelPath, cache, abortController.signal);
        modelInput = resolved;
        loadedCacheKey = getCacheKey(resolved);
      } else {
        modelInput = modelPath;
      }

      if (!(modelInput instanceof Blob)) {
        this.downloadProgresses.set(modelKey, 0);
        this.downloadSpeeds.set(modelKey, '0 MB / 0 MB');
        this.updateCallback();
      }

      let progressPhase: 'none'|'cache'|'network'|'compiling' = 'none';
      const onModelLoadProgress = (progress: ModelLoadProgress) => {
        if (generation !== this.loadGeneration || !this.isModelLoading) {
          return;
        }
        const totalBytes = progress.totalBytes ?? 0;
        const percent = totalBytes > 0 ?
            Math.min(
                100, Math.round((progress.loadedBytes / totalBytes) * 100)) :
            0;
        this.downloadProgresses.set(modelKey, percent);
        const loadedMb = (progress.loadedBytes / 1e6).toFixed(1);
        this.downloadSpeeds.set(
            modelKey,
            totalBytes > 0 ?
                `${loadedMb} MB / ${(totalBytes / 1e6).toFixed(1)} MB` :
                `${loadedMb} MB`);
        if (totalBytes > 0 && progress.loadedBytes >= totalBytes) {
          if (progressPhase !== 'compiling') {
            progressPhase = 'compiling';
            this.updateStatus(`Compiling Model (${modelFilename})...`);
          }
        } else if (progress.source === 'cache' && progressPhase !== 'cache') {
          progressPhase = 'cache';
          this.updateStatus(`Loading cached weights (${modelFilename})...`);
        } else if (
            progress.source === 'network' && progressPhase !== 'network') {
          progressPhase = 'network';
          this.updateStatus(`Downloading weights (${modelFilename})...`);
        }
        this.updateCallback();
      };

      if (!modelPath.startsWith('local-dir://') &&
          !modelPath.startsWith('https://local-model/')) {
        this.updateStatus(`Loading model (${modelFilename})...`);
      }

      this.engine = await this.createEngine({
        ...buildUserEngineConfig(modelInput, settings),
        modelCache: cache ?? false,
        onModelLoadProgress,
        signal: abortController.signal,
        benchmarkEnabled: true,
      });

      this.loadedSettings = structuredClone(settings);

      const loadTimeSec = (performance.now() - startTime) / 1000;
      this.metricLoadTime = `${loadTimeSec.toFixed(2)}s`;

      if (cache) {
        if (modelPath.startsWith('hf://') && loadedCacheKey) {
          await this.pruneSupersededHfRevisions(
              cache, modelPath, loadedCacheKey);
        }
        await this.updateCacheSize();
      }

      await onModelLoaded();

      this.isModelLoading = false;
      this.downloadProgresses.delete(modelKey);
      this.downloadSpeeds.delete(modelKey);
      this.updateCallback();

    } catch (err: unknown) {
      console.error(err);
      if (!abortController.signal.aborted) {
        abortController.abort();
      }
      this.isModelLoading = false;
      this.downloadProgresses.delete(modelKey);
      this.downloadSpeeds.delete(modelKey);

      this.updateStatus(formatModelLoadError(err, settings));
      this.updateCallback();
    } finally {
      if (this.downloadAbortController === abortController) {
        this.downloadAbortController = null;
      }
    }
  }

  async importCustomModel(file: File): Promise<CustomModel> {
    const path = `https://local-model/${encodeURIComponent(file.name)}`;
    const customModel: CustomModel = {
      name: file.name.replace(/\.litertlm$/i, ''),
      filename: file.name,
      path,
      size: formatCachedBytes(file.size)
    };

    const cache = this.getModelCache();
    if (!cache) {
      this.inMemoryModels.set(path, file);
      this.cachedModels.set(getModelKey(path), file.size);
      this.updateStatus(`Local model ${file.name} imported.`);
      this.updateCallback();
      return customModel;
    }

    this.updateStatus(`Importing local model ${file.name}...`);
    this.isModelLoading = true;
    this.updateCallback();

    try {
      await importModel(path, file, {cache});

      await this.updateCacheSize();
      this.updateStatus(`Local model ${file.name} imported.`);
      return customModel;
    } catch (e) {
      console.error('[LiteRT-LM] Failed to import custom model:', e);
      this.updateStatus(`Failed to import model: ${(e as Error).message}`);
      throw e;
    } finally {
      this.isModelLoading = false;
      this.updateCallback();
    }
  }

  /**
   * Looks up a model that the user entered as a URL, `hf://` URI or Hugging
   * Face repo (`<org>/<repo>`), and returns it as a custom model. Nothing is
   * downloaded until the model is loaded.
   *
   * A Hugging Face model is pinned to the file and commit that it resolves to
   * now, so it keeps loading the same file (from the cache, once downloaded)
   * until it's added again.
   */
  async addRemoteModel(text: string): Promise<CustomModel> {
    try {
      const reference = parseModelReference(text);
      if (!reference) {
        throw new Error(
            `"${text.trim()}" isn't a URL or a Hugging Face repo (org/repo)`);
      }
      this.updateStatus(`Looking up ${reference}...`);
      const {huggingFace} = await this.resolve(reference);
      let model: CustomModel;
      if (huggingFace) {
        const {repo, path, source} = huggingFace;
        const filename = path.split('/').pop() || path;
        const repoName = repo.split('/').pop() || repo;
        const stem = filename.replace(/\.litertlm$/, '');
        model = {
          name: stem === repoName || stem === 'model' ? repoName :
                                                        `${repoName} (${stem})`,
          filename,
          path: source.url,
          size: source.size === undefined ? '' : formatCachedBytes(source.size),
        };
      } else {
        const filename =
            new URL(reference).pathname.split('/').pop() || reference;
        model = {
          name: filename.replace(/\.litertlm$/, ''),
          filename,
          path: reference,
          size: '',
        };
      }
      this.updateStatus(`Added ${model.name}.`);
      return model;
    } catch (e) {
      console.error('[LiteRT-LM] Failed to add model:', e);
      const rawReason = e instanceof Error && e.message ? e.message : String(e);
      const [firstLine = ''] = rawReason.split('\n');
      const trimmed = firstLine.trim();
      const reason = formatCoreHttpError(trimmed) ?? (trimmed || rawReason);
      this.updateStatus(`Failed to add model: ${reason}`);
      throw e;
    }
  }

  /**
   * Resolves a `hf://` URI to the `ModelSource` to load, falling back to the
   * most recently cached revision of that repo if the lookup fails (e.g.
   * offline).
   */
  private async resolveHfModelForLoad(
      modelPath: string, cache: ModelCache|undefined,
      signal: AbortSignal): Promise<ModelSource> {
    this.updateStatus(`Looking up ${modelPath}...`);
    try {
      const {huggingFace} = await this.resolve(modelPath, {signal});
      if (huggingFace) return huggingFace.source;
    } catch (e) {
      if (signal.aborted) throw e;
      const cached = cache ?
          await this.findCachedModelForHfUri(cache, modelPath) :
          undefined;
      if (!cached) throw e;
      console.warn(
          `[LiteRT-LM] Failed to look up ${modelPath}, loading cached ` +
              `${cached.url}:`,
          e);
      return cached;
    }
    throw new Error(`${modelPath} isn't a Hugging Face model`);
  }

  /**
   * Finds the most recently stored cached model matching `hfUri`, for offline
   * fallback when Hugging Face cannot be reached.
   */
  private async findCachedModelForHfUri(
      cache: ModelCache, hfUri: string): Promise<ModelSource|undefined> {
    if (!cache.list) return undefined;
    const parsed = parseHuggingFaceUri(hfUri);
    if (!parsed) return undefined;
    const entries = await cache.list();
    let best: CachedModelInfo|undefined;
    for (const entry of entries) {
      if (!entry.url) continue;
      const parsedUrl = parseHfResolveUrl(entry.url);
      const repo = entry.hfRepo ?? parsedUrl?.repo;
      const path = entry.hfPath ?? parsedUrl?.path;
      const revision = entry.hfRevision ?? parsedUrl?.revision;
      if (repo !== parsed.repo) continue;
      if (parsed.path !== undefined && path !== parsed.path) continue;
      if (parsed.revision !== undefined && revision !== parsed.revision) {
        continue;
      }
      if (parsed.path === undefined && (!path || !/\.litertlm$/i.test(path))) {
        continue;
      }
      const entryTime = entry.storedAt?.getTime() ?? 0;
      const bestTime = best?.storedAt?.getTime() ?? -1;
      if (!best || entryTime >= bestTime) {
        best = entry;
      }
    }
    if (!best?.url) return undefined;
    return {
      url: best.url,
      ...(best.sha256 ? {sha256: best.sha256} : {}),
      size: best.size,
      cacheKey: best.key,
    };
  }

  /**
   * Deletes older cached revisions of a built-in `hf://` model once
   * `activeKey` is present in the cache. Explicitly pinned custom model URLs
   * are preserved.
   */
  private async pruneSupersededHfRevisions(
      cache: ModelCache, hfUri: string, activeKey: string): Promise<void> {
    if (!BUILT_IN_HF_MODELS.has(hfUri) || !cache.list || !cache.delete) return;
    try {
      const entries = await cache.list();
      if (!entries.some(entry => entry.key === activeKey)) return;
      for (const entry of entries) {
        if (entry.key === activeKey) continue;
        if (this.getBuiltInHfUri(entry) === hfUri) {
          await cache.delete(entry.key);
        }
      }
    } catch (err) {
      console.warn(
          'Failed to prune superseded Hugging Face model revisions:', err);
    }
  }

  cancelDownload() {
    if (this.downloadAbortController) {
      this.isDownloadAborted = true;
      console.log('[LiteRT-LM] Aborting active network model download...');
      this.downloadAbortController.abort();
    }
  }
}
