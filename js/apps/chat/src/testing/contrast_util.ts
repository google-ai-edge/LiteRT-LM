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

/** Converts an 8-bit sRGB channel (0–255) to linear light intensity. */
export function srgbChannelToLinear(channel: number): number {
  const normalized = channel / 255;
  return normalized <= 0.04045 ? normalized / 12.92 :
                                 Math.pow((normalized + 0.055) / 1.055, 2.4);
}

/** Computes WCAG 2.1 relative luminance for a CSS `rgb()`/`rgba()` string. */
export function relativeLuminance(cssRgb: string): number {
  const match = cssRgb.match(/rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)/);
  if (!match) {
    throw new Error(`Unexpected CSS color: ${cssRgb}`);
  }
  const r = Number(match[1]);
  const g = Number(match[2]);
  const b = Number(match[3]);
  return 0.2126 * srgbChannelToLinear(r) + 0.7152 * srgbChannelToLinear(g) +
      0.0722 * srgbChannelToLinear(b);
}

/** Computes the WCAG 2.1 contrast ratio between two CSS `rgb()`/`rgba()` colors. */
export function wcagContrastRatio(fgRgb: string, bgRgb: string): number {
  const l1 = relativeLuminance(fgRgb);
  const l2 = relativeLuminance(bgRgb);
  return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
}
