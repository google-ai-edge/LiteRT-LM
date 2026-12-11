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

import {ContentPart, ConversationTool, FunctionDeclaration, FunctionTool, ToolCall, ToolExecute, ToolWithImplementation} from './conversation_config.js';
import {LiteRtLmError, StatusCode} from './errors.js';
import {isWebMcpTool, toTool} from './orchestration/webmcp_tool.js';
import {JsonValue} from './types.js';

/**
 * Event detail representing the execution progress of a single tool.
 */
export interface ToolProgressEvent {
  id: number;
  name: string;
  arguments: Record<string, JsonValue>;
  status: 'started'|'completed'|'error';
  result?: unknown;
  error?: string;
}

/**
 * Default maximum number of model rounds per turn when automatic tool calling
 * is enabled, matching the Kotlin, Python, and Swift bindings.
 */
export const DEFAULT_RECURRING_TOOL_CALL_LIMIT = 25;

/**
 * Error message used when automatic tool calling exceeds the recurring round
 * limit.
 */
export const RECURRING_TOOL_CALL_LIMIT_EXCEEDED_MESSAGE =
    'Tool calling exceeded the recurring limit';

/**
 * Creates a typed `LiteRtLmError` for exceeding the recurring tool call limit.
 */
export function createRecurringToolCallLimitError(): LiteRtLmError {
  return new LiteRtLmError(
      RECURRING_TOOL_CALL_LIMIT_EXCEEDED_MESSAGE,
      StatusCode.RESOURCE_EXHAUSTED);
}

/**
 * Result of normalizing a list of user-supplied tools into C++ preface
 * declarations and a lookup map of executable implementations.
 */
export interface NormalizedTools {
  declarations: FunctionTool[];
  executableTools: Map<string, ToolWithImplementation>;
}

/**
 * Normalizes `ConversationTool` entries (wrapped `FunctionTool`, flat
 * `FunctionDeclaration`, or `WebMcpTool`, with or without `execute`) into
 * declaration-only `FunctionTool` objects for the C++ preface and a map of
 * executable tools keyed by name.
 */
export function normalizeTools(
    tools: readonly ConversationTool[],
    requireExecute: boolean): NormalizedTools {
  const declarations: FunctionTool[] = [];
  const executableTools = new Map<string, ToolWithImplementation>();
  const seenNames = new Set<string>();

  for (const t of tools) {
    let declaration: FunctionTool;
    let execute: ToolExecute|undefined;

    if (isWebMcpTool(t)) {
      declaration = toTool(t);
      execute = t.execute;
    } else if (!('function' in t)) {
      const {execute: fn, ...decl} = t as FunctionDeclaration & {
        execute?: ToolExecute;
      };
      declaration = {type: 'function', function: decl};
      execute = fn;
    } else {
      const {execute: fn, ...rest} = t as FunctionTool & {
        execute?: ToolExecute;
      };
      declaration = rest;
      execute = fn;
    }

    const name = declaration.function.name;
    if (!name) {
      throw new Error('Tool must have a name.');
    }
    if (requireExecute && typeof execute !== 'function') {
      throw new Error(`Tool ${name} must have an execute function.`);
    }
    if (seenNames.has(name)) {
      throw new Error(`Duplicate tool name ${name} provided.`);
    }
    seenNames.add(name);
    declarations.push(declaration);
    if (typeof execute === 'function') {
      executableTools.set(name, {...declaration, execute});
    }
  }

  return {declarations, executableTools};
}

/**
 * Executes a batch of model tool calls in parallel, emitting optional progress
 * events and suppressing late progress updates after cancellation.
 */
export class ToolCallBatch {
  private isCancelled = false;

  constructor(
      private readonly tools: ReadonlyMap<string, ToolWithImplementation>,
      private readonly onToolProgress?: (event: ToolProgressEvent) => void,
      private readonly getNextId: () => number = () => 0) {}

  cancel() {
    this.isCancelled = true;
  }

  async executeAll(toolCalls: ToolCall[]): Promise<ContentPart[]> {
    return Promise.all(toolCalls.map(async (tc) => {
      const tool = this.tools.get(tc.function.name);
      const callId = this.getNextId();
      let result: ReturnType<ToolExecute>;

      if (this.onToolProgress) {
        this.onToolProgress({
          id: callId,
          name: tc.function.name,
          arguments: tc.function.arguments,
          status: 'started',
        });
      }

      if (!tool) {
        const errorMsg = `Tool ${tc.function.name} not found.`;
        result = {error: errorMsg};
        if (!this.isCancelled && this.onToolProgress) {
          this.onToolProgress({
            id: callId,
            name: tc.function.name,
            arguments: tc.function.arguments,
            status: 'error',
            error: errorMsg,
          });
        }
      } else {
        try {
          result = await tool.execute(tc.function.arguments);
          if (!this.isCancelled && this.onToolProgress) {
            this.onToolProgress({
              id: callId,
              name: tc.function.name,
              arguments: tc.function.arguments,
              status: 'completed',
              result,
            });
          }
        } catch (e) {
          const errorMsg = String(e);
          result = {
            error: `Error executing tool ${tc.function.name}: ${errorMsg}`,
          };
          if (!this.isCancelled && this.onToolProgress) {
            this.onToolProgress({
              id: callId,
              name: tc.function.name,
              arguments: tc.function.arguments,
              status: 'error',
              error: errorMsg,
            });
          }
        }
      }

      return {type: 'tool_response', name: tc.function.name, response: result};
    }));
  }
}
