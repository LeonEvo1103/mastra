// @vitest-environment jsdom
import { once } from 'node:events';
import { createServer } from 'node:http';
import type { MastraClient } from '@mastra/client-js';
import type { MastraDBMessage } from '@mastra/core/agent/message-list';
import { act, cleanup, waitFor } from '@testing-library/react';
import { http, passthrough } from 'msw';
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from 'vitest';
import { server } from '../../test/msw-server';
import { renderHookWithProviders } from '../../test/render';
import { useChat } from '../hooks';

type AgentClient = ReturnType<MastraClient['getAgent']>;
const response = {
  finishReason: 'stop',
  response: {
    messages: [],
    uiMessages: [{ id: 'reply', role: 'assistant', parts: [{ type: 'text', text: 'Decision received' }] }],
  },
} satisfies Pick<Awaited<ReturnType<AgentClient['approveToolCallGenerate']>>, 'finishReason' | 'response'>;
const initialMessages: MastraDBMessage[] = [
  {
    id: 'approval',
    role: 'assistant',
    createdAt: new Date('2026-01-01'),
    content: {
      format: 2,
      parts: [],
      metadata: {
        mode: 'generate',
        requireApprovalMetadata: {
          lookup: { runId: 'run-1', toolCallId: 'call-1', toolName: 'lookup', args: {} },
          weather: { runId: 'run-1', toolCallId: 'call-2', toolName: 'weather', args: {} },
        },
      },
    },
  },
];
const requests: unknown[] = [];
let failedCall: string | undefined;
let gate: Promise<void> | undefined;
let release: (() => void) | undefined;
let baseUrl: string;
const backend = createServer(async (request, reply) => {
  let body = '';
  for await (const chunk of request) body += chunk;
  const payload = JSON.parse(body);
  requests.push({ path: request.url, body: payload });
  await gate;
  const failed = payload.toolCallId === failedCall;
  reply.writeHead(failed ? 503 : 200, { 'content-type': 'application/json' });
  reply.end(JSON.stringify(failed ? { error: 'Approval service unavailable' } : response));
});

beforeAll(async () => {
  backend.listen(0, '127.0.0.1');
  await once(backend, 'listening');
  const address = backend.address();
  if (!address || typeof address === 'string') throw new Error('Expected a listening TCP server');
  baseUrl = `http://127.0.0.1:${address.port}`;
});
beforeEach(() => {
  requests.length = 0;
  failedCall = undefined;
  gate = undefined;
  release = undefined;
  // Let the package's MSW interceptor pass this controlled local service through to a real socket.
  server.use(http.all(`${baseUrl}/*`, () => passthrough()));
});
afterEach(() => {
  release?.();
  cleanup();
});
afterAll(() => new Promise<void>(resolve => backend.close(() => resolve())));

const renderChat = () => renderHookWithProviders(() => useChat({ agentId: 'agent-1', initialMessages }), { baseUrl });

describe.each([
  { method: 'approveToolCallGenerate', status: 'approved', path: 'approve-tool-call-generate' },
  { method: 'declineToolCallGenerate', status: 'declined', path: 'decline-tool-call-generate' },
] as const)('$method', ({ method, status, path }) => {
  it('restores a failed decision so it can be retried without losing another decision', async () => {
    const { result } = renderChat();
    await act(async () => result.current[method]('call-2'));
    failedCall = 'call-1';
    let failure: unknown;

    await act(async () => {
      await result.current[method]('call-1').catch(error => {
        failure = error;
      });
    });

    expect(failure).toBeInstanceOf(Error);
    expect(failure).toEqual(
      expect.objectContaining({ message: expect.stringContaining('Approval service unavailable') }),
    );
    expect({ running: result.current.isRunning, approvals: result.current.toolCallApprovals }).toEqual({
      running: false,
      approvals: { 'call-2': { status } },
    });
    expect(requests.at(-1)).toEqual({
      path: `/api/agents/agent-1/${path}`,
      body: { runId: 'run-1', toolCallId: 'call-1' },
    });

    failedCall = undefined;
    await act(async () => result.current[method]('call-1'));
    expect(result.current.isRunning).toBe(false);
    expect(result.current.toolCallApprovals).toEqual({ 'call-1': { status }, 'call-2': { status } });
    expect(requests).toHaveLength(3);
  });

  it('keeps the decision busy until a successful response and appends the reply', async () => {
    gate = new Promise<void>(resolve => {
      release = resolve;
    });
    const { result } = renderChat();
    let pending: Promise<void>;
    act(() => {
      pending = result.current[method]('call-1');
    });
    await waitFor(() => expect(requests).toHaveLength(1));
    expect(result.current.isRunning).toBe(true);
    expect(result.current.toolCallApprovals['call-1']).toEqual({ status });

    await act(async () => {
      release!();
      await pending;
    });

    expect(result.current.isRunning).toBe(false);
    expect(result.current.toolCallApprovals['call-1']).toEqual({ status });
    expect(result.current.messages.at(-1)?.content.parts).toEqual([{ type: 'text', text: 'Decision received' }]);
  });

  it('only rolls back the failed call when different decisions overlap', async () => {
    failedCall = 'call-1';
    const { result } = renderChat();
    await act(async () => {
      await Promise.allSettled([result.current[method]('call-1'), result.current[method]('call-2')]);
    });

    expect(result.current.isRunning).toBe(false);
    expect(result.current.toolCallApprovals).toEqual({ 'call-2': { status } });
    expect(requests).toHaveLength(2);
  });

  it('still rejects after unmount without changing a newly mounted chat', async () => {
    gate = new Promise<void>(resolve => {
      release = resolve;
    });
    failedCall = 'call-1';
    const old = renderChat();
    let failure: unknown;
    let pending: Promise<void>;
    act(() => {
      pending = old.result.current[method]('call-1').catch(error => {
        failure = error;
      });
    });
    await waitFor(() => expect(requests).toHaveLength(1));
    old.unmount();
    const fresh = renderChat();

    await act(async () => {
      release!();
      await pending;
    });

    expect(failure).toBeInstanceOf(Error);
    expect(fresh.result.current.isRunning).toBe(false);
    expect(fresh.result.current.toolCallApprovals).toEqual({});
    expect(requests).toHaveLength(1);
  });
});
