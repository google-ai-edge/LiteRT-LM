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

import {ActivationDataType, Backend, Engine, type EngineSettings, getOrLoadGlobalLiteRtLm, GpuArtisanConfig, KvCacheType, type ModelInput, resolveModel, SpeculativeDecodingMode} from '@litert-lm/core';

import {teeStream} from '../tee_stream.js';

import {LocalDirectoryService} from './local_directory_service.js';
import {parseModelReference} from './model_reference.js';
import {CPU_TEXT_WASM_WARNING_LABEL, CustomModel, DEFAULT_EXPERIMENTAL_CONFIG, DEFAULT_MODEL_CONFIG, EXPERIMENTAL_SETTING_KEYS, formatCachedBytes, getModalityConfigs, getModelKey, LEGACY_MODEL_PATHS, MODALITIES, ModalityBackend, ModalityConfig, type ModelLists, MODELS, ModelSettings} from './settings_store.js';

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
  return `Failed to load model: ${firstLine || rawMessage}`;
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
  head_chunked_attention_mib: -1,
  kv_cache_type: KvCacheType.DEFAULT,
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
 * Builds the `EngineSettings` passed to `Engine.create()` for `settings`
 * (excluding the UI-only `benchmarkEnabled` telemetry flag).
 */
export function buildUserEngineSettings(
    model: ModelInput, settings: EngineOptionsInput): EngineSettings {
  const engineOpts = getUserEngineOptions(settings);
  return {
    model,
    // Without a backend, Engine.create() picks GPU or GPU_ARTISAN.
    ...(engineOpts.backend !== undefined ? {backend: engineOpts.backend} : {}),
    ...(engineOpts.activationDataType !== undefined ?
            {activationDataType: engineOpts.activationDataType} :
            {}),
    mainExecutorSettings: {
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
    },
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

/**
 * Local storage key for the URLs that `hf://` models (keyed by `getModelKey()`)
 * were last loaded from, which are also their keys in the cache.
 */
const HF_MODEL_URLS_KEY = 'litertlm-hf-model-urls';

const BUILT_IN_HF_MODELS = new Map(MODELS.map(m => [m.path, m]));
const HF_RESOLVE_URL_PATTERN =
    /^https:\/\/huggingface\.co\/([^/]+\/[^/]+)\/resolve\/[^/]+\/([^/?#]+)$/;

/**
 * Infers which `hf://` backend slot (`'gpu'` or `'cpu'`) a cached Hugging Face
 * file belongs to for a built-in model.
 *
 * Built-in repos whose default filename ends in `-gpu.litertlm` map
 * `-gpu.litertlm` to `'gpu'` and plain `.litertlm` to `'cpu'`. Built-in repos
 * whose default file is a plain `.litertlm` map plain `.litertlm` to `'gpu'` so
 * offline `getCacheUrl(path, 'gpu')` / `resolveModelUrl` finds it.
 */
export function inferBuiltInHfBackendSlot(
    builtInFilename: string, cachedFilename: string): ModalityBackend {
  if (/-gpu\.litertlm$/i.test(builtInFilename)) {
    return /-gpu\.litertlm$/i.test(cachedFilename) ? 'gpu' : 'cpu';
  }
  return 'gpu';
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
    const filename = safeDecodeUriComponent(hfMatch[2] ?? 'model.litertlm');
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

  loadedSettings: ModelSettings|null = null;
  /** Asks the user to confirm a destructive action. */
  confirmAction = (options: ConfirmDialogOptions) =>
      Promise.resolve(confirm(options.message));
  /** Returns true when `url` is explicitly pinned in `customModels`. */
  isPinnedCustomUrl: ((url: string) => boolean)|null = null;
  /** Invoked whenever `cachedModels` is refreshed by `updateCacheSize()`. */
  onCacheUpdated: (() => void)|null = null;
  private readonly inMemoryModels = new Map<string, File>();

  constructor(
      private readonly updateCallback: () => void,
      private readonly updateStatus: (msg: string) => void,
      private readonly localDirService?: LocalDirectoryService,
      private readonly createEngine: typeof Engine.create = Engine.create,
      private readonly loadWasm:
          typeof getOrLoadGlobalLiteRtLm = getOrLoadGlobalLiteRtLm,
      private readonly resolve: typeof resolveModel = resolveModel) {}

  async updateCacheSize() {
    if (!window.caches) {
      this.cachedModels = new Map(Array.from(
          this.inMemoryModels, ([path, file]) => [getModelKey(path), file.size]));
      this.onCacheUpdated?.();
      this.updateCallback();
      return;
    }
    try {
      const cache = await window.caches.open('litertlm-models');
      const keys = await cache.keys();
      const cachedUrlSet = new Set(keys.map(req => req.url));
      const newCachedModels = new Map<string, number>();
      // Snapshot the persisted URL map before scanning so lost-map recovery
      // never prunes newer revisions against a URL recorded earlier in this
      // same loop.
      const initialStoredHfUrls = {...this.getHfModelUrls()};
      // hf:// models are cached under the URL they were loaded from.
      const hfModels = new Map(
          Object.entries(initialStoredHfUrls)
              .map(([uri, url]) => [url, uri.replace(/#backend=cpu$/, '')]));

      for (const request of keys) {
        if (LEGACY_MODEL_PATHS.has(request.url)) {
          // A default model's old file, which was replaced by its hf:// URI.
          await cache.delete(request);
          continue;
        }
        let mappedHfUri = hfModels.get(request.url);
        if (mappedHfUri === undefined &&
            !this.isPinnedCustomUrl?.(request.url)) {
          const hfMatch = HF_RESOLVE_URL_PATTERN.exec(request.url);
          const candidateUri = hfMatch ? `hf://${hfMatch[1]}` : undefined;
          const filePart = hfMatch?.[2] ?? '';
          const builtInModel =
              candidateUri ? BUILT_IN_HF_MODELS.get(candidateUri) : undefined;
          if (candidateUri && builtInModel && /\.litertlm$/i.test(filePart)) {
            const slot =
                inferBuiltInHfBackendSlot(builtInModel.filename, filePart);
            const slotKey = this.getHfStorageKey(candidateUri, slot);
            const initialCurrentUrl = initialStoredHfUrls[slotKey];
            if (initialCurrentUrl && initialCurrentUrl !== request.url &&
                cachedUrlSet.has(initialCurrentUrl)) {
              // Superseded revision of a built-in hf:// model whose current
              // revision is already cached.
              await cache.delete(request);
              continue;
            }
            this.setHfModelUrl(candidateUri, request.url, slot);
            mappedHfUri = candidateUri;
          }
        }
        const response = await cache.match(request);
        if (response) {
          const key = mappedHfUri ?? request.url;
          const contentLength = response.headers.get('content-length');
          const size = contentLength ? Number(contentLength) :
                                       (await response.blob()).size;
          // A model's GPU and CPU variants share a key, so add up their sizes.
          newCachedModels.set(key, (newCachedModels.get(key) ?? 0) + size);
        }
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

    if (!window.caches) {
      const removed = this.inMemoryModels.delete(modelPath) ||
          this.inMemoryModels.delete(getModelKey(modelPath));
      if (removed) {
        this.updateStatus('Model cache removed successfully.');
        await this.updateCacheSize();
      }
      return removed;
    }

    try {
      const cache = await window.caches.open('litertlm-models');
      const gpuUrl = this.getCacheUrl(modelPath, 'gpu');
      const cpuHfUrl = modelPath.startsWith('hf://') ?
          this.getHfModelUrls()[this.getHfStorageKey(modelPath, 'cpu')] :
          undefined;
      let deletedGpu = await cache.delete(gpuUrl);
      const normalizedKey = getModelKey(modelPath);
      if (!deletedGpu && !modelPath.startsWith('hf://') &&
          normalizedKey !== gpuUrl) {
        deletedGpu = await cache.delete(normalizedKey);
      }
      const deletedCpu =
          cpuHfUrl && cpuHfUrl !== gpuUrl ? await cache.delete(cpuHfUrl) : false;
      const deleted = deletedGpu || deletedCpu;
      if (deleted) {
        if (modelPath.startsWith('hf://')) {
          this.deleteHfModelUrls(modelPath);
        }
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

    if (!window.caches) {
      this.inMemoryModels.clear();
      window.localStorage.removeItem(HF_MODEL_URLS_KEY);
      this.updateStatus('Model cache cleared successfully.');
      if (onDeleted) onDeleted();
      await this.updateCacheSize();
      return;
    }

    try {
      this.updateStatus('Clearing all cache...');

      const deleted = await window.caches.delete('litertlm-models');
      if (deleted) {
        window.localStorage.removeItem(HF_MODEL_URLS_KEY);
        this.updateStatus('Model cache cleared successfully.');
        if (onDeleted) onDeleted();
        await this.updateCacheSize();
      }
    } catch (e) {
      console.error('[LiteRT-LM] Failed to clear cache:', e);
    }
  }

  private makeProgressStream(
      source: ReadableStream<Uint8Array>, onProgress: (bytes: number) => void) {
    const reader = source.getReader();
    return new ReadableStream<Uint8Array>({
      async pull(controller) {
        try {
          const {done, value} = await reader.read();
          if (done) {
            controller.close();
            return;
          }
          onProgress(value.length);
          controller.enqueue(value);
        } catch (e) {
          controller.error(e);
        }
      },
      cancel(reason) {
        reader.cancel(reason);
      }
    });
  }

  async loadModelWeights(
      settings: ModelSettings, onModelLoaded: () => Promise<void>) {
    if (this.isModelLoading) return;

    const modelPath = settings.selectedModelPath;
    const modelFilename = modelPath.split('/').pop() || modelPath;
    const modelKey = getModelKey(modelPath);
    const modalities = getModalityConfigs(settings);
    const textBackend = modalities.text.backend;

    this.isModelLoading = true;
    this.isDownloadAborted = false;
    this.updateStatus('Preparing runtime & model...');

    const startTime = performance.now();

    try {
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

      let modelInput: ReadableStream<Uint8Array>;

      if (modelPath.startsWith('local-dir://')) {
        if (!this.localDirService) {
          throw new Error('Local directory service not available.');
        }
        this.updateStatus(`Loading local directory model ${modelFilename}...`);
        const file = await this.localDirService.getFile(modelPath);
        modelInput = file.stream();
      } else if (!window.caches) {
        const memFile = this.inMemoryModels.get(modelPath) ??
            this.inMemoryModels.get(modelKey);
        if (memFile) {
          this.updateStatus(`Loading imported model (${modelFilename})...`);
          modelInput = memFile.stream();
        } else if (modelPath.startsWith('https://local-model/')) {
          throw new Error(
              'Local model file not found in cache. Please re-upload the file.');
        } else {
          const modelUrl = await this.resolveModelUrl(modelPath, textBackend);
          this.downloadProgresses.set(modelKey, 0);
          this.downloadSpeeds.set(modelKey, '0 MB / 0 MB');
          this.updateCallback();
          this.updateStatus(`Downloading weights (${modelFilename})...`);

          this.downloadAbortController = new AbortController();
          const response = await fetch(modelUrl, {
            signal: this.downloadAbortController.signal,
          });
          if (!response.ok) {
            throw new Error(`Failed to fetch model: ${response.statusText}`);
          }
          if (!response.body) {
            throw new Error('Model response body is empty.');
          }

          const totalBytes =
              Number(response.headers.get('content-length') || '0');
          let bytesRead = 0;
          modelInput =
              this.makeProgressStream(response.body, (chunkLength) => {
                bytesRead += chunkLength;
                const percent =
                    totalBytes > 0 ? (bytesRead / totalBytes) * 100 : 0;
                this.downloadProgresses.set(modelKey, Math.round(percent));
                this.downloadSpeeds.set(
                    modelKey,
                    `${(bytesRead / 1e6).toFixed(1)} MB / ${
                        (totalBytes / 1e6).toFixed(1)} MB`);
                this.updateCallback();
              });
        }
      } else {
        const cache = await window.caches.open('litertlm-models');
        const hfStorageKey = this.getHfStorageKey(modelPath, textBackend);
        const previousUrl = this.getHfModelUrls()[hfStorageKey];
        const modelUrl = await this.resolveModelUrl(modelPath, textBackend);
        const cachedResponse = await cache.match(modelUrl);
        if (cachedResponse) {
          this.setHfModelUrl(modelPath, modelUrl, textBackend);
        }

        this.downloadProgresses.set(modelKey, 0);
        this.downloadSpeeds.set(modelKey, '0 MB / 0 MB');
        this.updateCallback();

        if (cachedResponse) {
          if (!cachedResponse.body) {
            throw new Error('Cached model response body is null.');
          }
          this.updateStatus(`Loading cached weights (${modelFilename})...`);

          const totalBytes =
              Number(cachedResponse.headers.get('content-length') || '0');
          let bytesRead = 0;

          const progressStream =
              this.makeProgressStream(cachedResponse.body, (chunkLength) => {
                bytesRead += chunkLength;
                const percent =
                    totalBytes > 0 ? (bytesRead / totalBytes) * 100 : 0;
                this.downloadProgresses.set(modelKey, Math.round(percent));
                this.downloadSpeeds.set(
                    modelKey,
                    `${(bytesRead / 1e6).toFixed(1)} MB / ${
                        (totalBytes / 1e6).toFixed(1)} MB`);
                this.updateCallback();
              });

          modelInput = progressStream;
        } else if (modelPath.startsWith('https://local-model/')) {
          throw new Error('Local model file not found in cache. Please re-upload the file.');
        } else {
          this.updateStatus(`Downloading weights (${modelFilename})...`);

          this.downloadAbortController = new AbortController();

          const response = await fetch(modelUrl, {
            signal: this.downloadAbortController.signal,
          });
          if (!response.ok) {
            throw new Error(`Failed to fetch model: ${response.statusText}`);
          }
          if (!response.body) {
            throw new Error('Model response body is empty.');
          }

          const totalBytes =
              Number(response.headers.get('content-length') || '0');
          let bytesRead = 0;

          const progressStream =
              this.makeProgressStream(response.body, (chunkLength) => {
                bytesRead += chunkLength;
                const percent =
                    totalBytes > 0 ? (bytesRead / totalBytes) * 100 : 0;
                this.downloadProgresses.set(modelKey, Math.round(percent));
                this.downloadSpeeds.set(
                    modelKey,
                    `${(bytesRead / 1e6).toFixed(1)} MB / ${
                        (totalBytes / 1e6).toFixed(1)} MB`);
                this.updateCallback();
              });

          const [loaderStream, cacheStream] = teeStream(progressStream);

          const cacheResponse = new Response(cacheStream, {
            headers: {
              'Content-Type': 'application/octet-stream',
              'Content-Length': totalBytes.toString(),
            }
          });

          void cache.put(modelUrl, cacheResponse)
              .then(async () => {
                this.setHfModelUrl(modelPath, modelUrl, textBackend);
                if (previousUrl && previousUrl !== modelUrl) {
                  // The hf:// model's previous file, which it was updated from.
                  await cache.delete(previousUrl);
                }
                await this.updateCacheSize();
              })
              .catch(err => {
                if (this.isDownloadAborted) {
                  console.log('[LiteRT-LM] Cache write aborted.');
                  return;
                }
                console.error('[LiteRT-LM] Cache write failed:', err);
                this.updateStatus(
                    '⚠ Cache Failed: Disk quota exceeded. (Running from memory)');
              });

          modelInput = loaderStream;
        }
      }

      this.updateStatus(`Compiling Model (${modelFilename})...`);

      this.engine = await this.createEngine({
        ...buildUserEngineSettings(modelInput, settings),
        benchmarkEnabled: true,
      });

      this.loadedSettings = structuredClone(settings);

      const loadTimeSec = (performance.now() - startTime) / 1000;
      this.metricLoadTime = `${loadTimeSec.toFixed(2)}s`;

      await onModelLoaded();

      this.isModelLoading = false;
      this.downloadProgresses.delete(modelKey);
      this.downloadSpeeds.delete(modelKey);
      this.updateCallback();

    } catch (err: unknown) {
      console.error(err);
      this.isModelLoading = false;
      this.downloadProgresses.delete(modelKey);
      this.downloadSpeeds.delete(modelKey);

      this.updateStatus(formatModelLoadError(err, settings));
      this.updateCallback();
    } finally {
      this.downloadAbortController = null;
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

    if (!window.caches) {
      this.inMemoryModels.set(path, file);
      this.cachedModels.set(getModelKey(path), file.size);
      this.updateStatus(`Local model ${file.name} imported.`);
      this.updateCallback();
      return customModel;
    }

    const cache = await window.caches.open('litertlm-models');

    this.updateStatus(`Importing local model ${file.name}...`);
    this.isModelLoading = true;
    this.updateCallback();

    try {
      const response = new Response(file, {
        headers: {
          'Content-Type': 'application/octet-stream',
          'Content-Length': file.size.toString(),
        }
      });
      await cache.put(path, response);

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
  async addRemoteModel(
      text: string,
      textBackend: ModalityBackend = 'gpu'): Promise<CustomModel> {
    try {
      const reference = parseModelReference(text);
      if (!reference) {
        throw new Error(
            `"${text.trim()}" isn't a URL or a Hugging Face repo (org/repo)`);
      }
      this.updateStatus(`Looking up ${reference}...`);
      const {huggingFace} = await this.resolveFor(reference, textBackend);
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
      this.updateStatus(`Failed to add model: ${(e as Error).message}`);
      throw e;
    }
  }

  /**
   * Returns the URL to download and cache a model from. A `hf://` model is
   * resolved to the file it points to now, e.g. on its repo's `web` branch, so
   * a new version is downloaded when the repo is updated. If that fails, e.g.
   * offline, the URL it was last loaded from is used, so that it still loads
   * from the cache.
   */
  private async resolveModelUrl(
      modelPath: string, textBackend: ModalityBackend = 'gpu'): Promise<string> {
    if (!modelPath.startsWith('hf://')) return modelPath;
    this.updateStatus(`Looking up ${modelPath}...`);
    const storageKey = this.getHfStorageKey(modelPath, textBackend);
    try {
      const {huggingFace} = await this.resolveFor(modelPath, textBackend);
      if (huggingFace) return huggingFace.source.url;
    } catch (e) {
      const lastUrl = this.getHfModelUrls()[storageKey];
      if (!lastUrl) throw e;
      console.warn(
          `[LiteRT-LM] Failed to look up ${modelPath}, loading ${lastUrl}:`, e);
      return lastUrl;
    }
    throw new Error(`${modelPath} isn't a Hugging Face model`);
  }

  /** Resolves a model to the file that `textBackend` can run. */
  private resolveFor(reference: string, textBackend: ModalityBackend) {
    // Without a backend, resolveModel prefers -gpu.litertlm and falls back to
    // .litertlm, which Engine.create() also does.
    return textBackend === 'cpu' ?
        this.resolve(reference, {backend: Backend.CPU}) :
        this.resolve(reference);
  }

  private getHfStorageKey(
      modelPath: string, textBackend: ModalityBackend = 'gpu'): string {
    const base = getModelKey(modelPath);
    return textBackend === 'cpu' ? `${base}#backend=cpu` : base;
  }

  /** Returns the URL a model is cached under. */
  private getCacheUrl(
      modelPath: string, textBackend: ModalityBackend = 'gpu'): string {
    return this.getHfModelUrls()[this.getHfStorageKey(modelPath, textBackend)] ??
        modelPath;
  }

  /** Returns the URLs that `hf://` models were last loaded from. */
  private getHfModelUrls(): Record<string, string> {
    try {
      const urls: unknown =
          JSON.parse(window.localStorage.getItem(HF_MODEL_URLS_KEY) ?? '{}');
      return typeof urls === 'object' && urls !== null ?
          urls as Record<string, string> :
          {};
    } catch {
      return {};
    }
  }

  private setHfModelUrl(
      modelPath: string, url: string, textBackend: ModalityBackend = 'gpu') {
    if (!modelPath.startsWith('hf://')) return;
    const urls = this.getHfModelUrls();
    urls[this.getHfStorageKey(modelPath, textBackend)] = url;
    window.localStorage.setItem(HF_MODEL_URLS_KEY, JSON.stringify(urls));
  }

  private deleteHfModelUrls(modelPath: string) {
    if (!modelPath.startsWith('hf://')) return;
    const urls = this.getHfModelUrls();
    delete urls[this.getHfStorageKey(modelPath, 'gpu')];
    delete urls[this.getHfStorageKey(modelPath, 'cpu')];
    window.localStorage.setItem(HF_MODEL_URLS_KEY, JSON.stringify(urls));
  }

  cancelDownload() {
    if (this.downloadAbortController) {
      this.isDownloadAborted = true;
      console.log('[LiteRT-LM] Aborting active network model download...');
      this.downloadAbortController.abort();
    }
  }
}
