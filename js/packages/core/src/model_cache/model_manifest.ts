/**
 * @license
 * Copyright 2026 Google LLC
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

// The format of the model cache's Cache API entries. A model is stored as:
//
// - One section entry per `.litertlm` section, holding the section's bytes.
//   Sections are shared between models. A section whose header gives its
//   SHA-256 is stored at `section/<sha256>`. Other sections (every model
//   published so far) are hashed while they're stored, but the Cache API
//   fixes an entry's URL before its body is read, so they're stored at
//   `section/u/<random id>`.
// - A manifest entry at `model/k:<cache key>`, holding the model's metadata,
//   its bytes before the first section (the header), and its sections'
//   offsets, SHA-256s, and entry URLs. The bytes between sections and after
//   the last one are zeros. The manifest is written last, so a model is
//   either complete or not visible.

import {type CachedModelInfo} from './model_cache.js';

/**
 * Prefix of the URLs of the cache's entries. The Cache API only accepts
 * http(s) URLs, and the `.invalid` top-level domain is reserved, so these
 * never collide with real URLs.
 */
const ENTRY_URL_PREFIX = 'https://litertlm-model-cache.invalid/';
const MANIFEST_URL_PREFIX = `${ENTRY_URL_PREFIX}model/k:`;
const SECTION_URL_PREFIX = `${ENTRY_URL_PREFIX}section/`;
const UNKEYED_SECTION_URL_PREFIX = `${SECTION_URL_PREFIX}u/`;

const SHA256_PATTERN = /^[0-9a-f]{64}$/;
const ZERO_PADDING_CHUNK = new Uint8Array(64 * 1024);

/** Value of `ModelManifest.format`. */
export const MANIFEST_FORMAT = 'litertlm-model-manifest';
/** Version of the manifest format that this code writes and reads. */
export const MANIFEST_VERSION = 1;

/** Returns the URL of the manifest entry of the model with `key`. */
export function getManifestUrl(key: string): string {
  return MANIFEST_URL_PREFIX + encodeURIComponent(key);
}

/**
 * Returns the cache key of the model whose manifest is at `url`, or undefined
 * if `url` isn't a manifest URL.
 */
export function getKeyFromManifestUrl(url: string): string | undefined {
  if (!url.startsWith(MANIFEST_URL_PREFIX)) return undefined;
  try {
    return decodeURIComponent(url.slice(MANIFEST_URL_PREFIX.length));
  } catch {
    return undefined;
  }
}

/** Returns the URL of the entry for a section with a known SHA-256. */
export function getSectionUrl(sha256: string): string {
  return SECTION_URL_PREFIX + sha256;
}

/**
 * Returns a new URL for a section entry whose SHA-256 isn't known until it
 * has been written.
 */
export function createUnkeyedSectionUrl(): string {
  return UNKEYED_SECTION_URL_PREFIX + crypto.randomUUID();
}

/** Returns whether `url` is the URL of a section entry. */
export function isSectionUrl(url: string): boolean {
  return url.startsWith(SECTION_URL_PREFIX);
}

/**
 * Returns whether `url` is the URL of an unkeyed section entry
 * (`section/u/<id>`), which can only be found through a model manifest.
 */
export function isUnkeyedSectionUrl(url: string): boolean {
  return url.startsWith(UNKEYED_SECTION_URL_PREFIX);
}

/**
 * Returns the SHA-256 that a section entry's URL is keyed by, or undefined if
 * it isn't keyed by one.
 */
export function getSha256FromSectionUrl(url: string): string | undefined {
  if (!url.startsWith(SECTION_URL_PREFIX)) return undefined;
  const sha256 = url.slice(SECTION_URL_PREFIX.length);
  return SHA256_PATTERN.test(sha256) ? sha256 : undefined;
}

/** A section of a model, as stored in its manifest. */
export declare interface ManifestSection {
  /** Index of the section in the model's header. */
  index: number;
  /** Offset of the section's first byte in the model. */
  begin: number;
  /** Offset one past the section's last byte in the model. */
  end: number;
  /** Lowercase hex SHA-256 of the section's bytes. */
  sha256: string;
  /**
   * Whether the model's header gives `sha256`. Otherwise, it was computed
   * when the section was stored.
   */
  embeddedSha256: boolean;
  /** URL of the section's entry. */
  url: string;
}

/** The body of a model's manifest entry, as JSON. */
export declare interface ModelManifest {
  format: typeof MANIFEST_FORMAT;
  version: typeof MANIFEST_VERSION;
  /** The model's cache key. */
  key: string;
  /** The URL the model was downloaded from, if known. */
  url?: string;
  /** SHA-256 of the whole model file, if known, e.g. from Hugging Face. */
  sha256?: string;
  /** Size of the model file in bytes. */
  size: number;
  /** When the model was stored, as an ISO 8601 string. */
  storedAt: string;
  hfRepo?: string;
  hfPath?: string;
  hfRevision?: string;
  /** The model's bytes before its first section, as base64. */
  header: string;
  /**
   * The model's sections, sorted by offset. The bytes between them and after
   * the last one are zeros.
   */
  sections: ManifestSection[];
}

/**
 * Validates a parsed manifest. Returns undefined if it isn't a manifest in a
 * format this code understands, e.g. one written by a newer version.
 */
export function parseManifest(json: unknown): ModelManifest | undefined {
  if (typeof json !== 'object' || json === null) return undefined;
  const manifest = json as Partial<ModelManifest>;
  if (
    manifest.format !== MANIFEST_FORMAT ||
    manifest.version !== MANIFEST_VERSION ||
    typeof manifest.key !== 'string' ||
    !isOffset(manifest.size) ||
    typeof manifest.storedAt !== 'string' ||
    typeof manifest.header !== 'string' ||
    !Array.isArray(manifest.sections) ||
    !isOptionalString(manifest.url) ||
    !isOptionalString(manifest.sha256) ||
    !isOptionalString(manifest.hfRepo) ||
    !isOptionalString(manifest.hfPath) ||
    !isOptionalString(manifest.hfRevision)
  ) {
    return undefined;
  }
  let headerSize: number;
  try {
    headerSize = decodeBase64(manifest.header).length;
  } catch {
    return undefined;
  }
  let position = headerSize;
  for (const section of manifest.sections as unknown[]) {
    if (!isManifestSection(section) || section.begin < position) {
      return undefined;
    }
    position = section.end;
  }
  if (position > manifest.size) return undefined;
  return manifest as ModelManifest;
}

function isManifestSection(value: unknown): value is ManifestSection {
  if (typeof value !== 'object' || value === null) return false;
  const section = value as Partial<ManifestSection>;
  return (
    isOffset(section.index) &&
    isOffset(section.begin) &&
    isOffset(section.end) &&
    section.end >= section.begin &&
    typeof section.sha256 === 'string' &&
    SHA256_PATTERN.test(section.sha256) &&
    typeof section.embeddedSha256 === 'boolean' &&
    typeof section.url === 'string' &&
    isSectionUrl(section.url)
  );
}

function isOffset(value: unknown): value is number {
  return Number.isSafeInteger(value) && (value as number) >= 0;
}

function isOptionalString(value: unknown): boolean {
  return value === undefined || typeof value === 'string';
}

/** Returns what `ModelCache.list()` reports about a model. */
export function getCachedModelInfo(manifest: ModelManifest): CachedModelInfo {
  const info: CachedModelInfo = {key: manifest.key, size: manifest.size};
  if (manifest.url !== undefined) info.url = manifest.url;
  if (manifest.sha256 !== undefined) info.sha256 = manifest.sha256;
  const storedAt = new Date(manifest.storedAt);
  if (!Number.isNaN(storedAt.getTime())) info.storedAt = storedAt;
  if (manifest.hfRepo !== undefined) info.hfRepo = manifest.hfRepo;
  if (manifest.hfPath !== undefined) info.hfPath = manifest.hfPath;
  if (manifest.hfRevision !== undefined) info.hfRevision = manifest.hfRevision;
  return info;
}

/**
 * Returns the model described by `manifest`, given the `Blob`s of its
 * sections in the same order. Chrome builds the result without copying the
 * sections, which stay on disk.
 */
export function composeModelBlob(
  manifest: ModelManifest,
  sections: readonly Blob[],
): Blob {
  const parts: BlobPart[] = [decodeBase64(manifest.header)];
  let position = parts[0] instanceof Uint8Array ? parts[0].length : 0;
  manifest.sections.forEach((section, i) => {
    if (section.begin > position) {
      pushZeros(parts, section.begin - position);
    }
    parts.push(sections[i]);
    position = section.end;
  });
  if (manifest.size > position) {
    pushZeros(parts, manifest.size - position);
  }
  return new Blob(parts, {type: 'application/octet-stream'});
}

function pushZeros(parts: BlobPart[], length: number): void {
  while (length >= ZERO_PADDING_CHUNK.length) {
    parts.push(ZERO_PADDING_CHUNK);
    length -= ZERO_PADDING_CHUNK.length;
  }
  if (length > 0) {
    parts.push(ZERO_PADDING_CHUNK.subarray(0, length));
  }
}

/** Encodes bytes as base64. */
export function encodeBase64(bytes: Uint8Array): string {
  let binary = '';
  // String.fromCharCode() takes the bytes as arguments, so convert them in
  // pieces to stay under the engine's argument limit.
  for (let i = 0; i < bytes.length; i += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  }
  return btoa(binary);
}

/** Decodes base64. Throws if `base64` isn't valid. */
export function decodeBase64(base64: string): Uint8Array<ArrayBuffer> {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes;
}
