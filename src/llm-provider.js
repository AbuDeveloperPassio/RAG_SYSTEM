export async function generateCompletion({ provider, model, messages, groqClient, ollamaBaseUrl }) {
  if (provider === 'groq') {
    const request = {
      model,
      messages,
      temperature: 0.1,
      max_completion_tokens: 3000
    };
    if (model.startsWith('openai/gpt-oss-')) {
      request.reasoning_effort = 'low';
      request.include_reasoning = false;
    }
    return groqClient.chat.completions.create(request);
  }
  if (provider !== 'ollama') throw new Error('Unsupported AI provider.');

  const base = String(ollamaBaseUrl || 'http://127.0.0.1:11434').replace(/\/+$/, '');
  const response = await fetch(`${base}/api/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model,
      messages,
      stream: false,
      options: { temperature: 0.1, num_predict: 3000, num_ctx: 8192 }
    })
  });
  if (!response.ok) {
    const error = new Error(`Ollama returned HTTP ${response.status}.`);
    error.status = response.status;
    throw error;
  }
  const data = await response.json();
  return {
    model: data.model || model,
    choices: [{ message: { content: data.message?.content || '' }, finish_reason: data.done_reason || (data.done ? 'stop' : null) }],
    usage: data.prompt_eval_count == null && data.eval_count == null ? null : {
      prompt_tokens: data.prompt_eval_count ?? null,
      completion_tokens: data.eval_count ?? null,
      total_tokens: (data.prompt_eval_count || 0) + (data.eval_count || 0)
    }
  };
}
