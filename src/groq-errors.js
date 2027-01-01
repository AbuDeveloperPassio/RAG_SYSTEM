function retrySeconds(message) {
  const match = String(message || '').match(/try again in\s+(?:(\d+)h)?(?:(\d+)m)?(?:(\d+(?:\.\d+)?)s)?/i);
  if (!match) return null;
  const seconds = Number(match[1] || 0) * 3600 + Number(match[2] || 0) * 60 + Number(match[3] || 0);
  return seconds > 0 ? Math.ceil(seconds) : null;
}

export function publicGroqError(error) {
  const status = Number(error?.status || error?.statusCode || 0);
  const detail = typeof error?.error?.message === 'string' ? error.error.message : error?.message;
  if (status === 429) {
    return {
      status: 429,
      body: {
        error: 'The AI service is rate limited. Please wait for the quota window to reset, then try again.',
        code: 'AI_RATE_LIMITED',
        retryAfterSeconds: retrySeconds(detail)
      }
    };
  }
  if (status === 401 || status === 403) {
    return { status: 502, body: { error: 'The AI service rejected authentication. Check the server configuration.', code: 'AI_AUTH_FAILED' } };
  }
  if (status === 404 || error?.error?.code === 'model_not_found' || error?.error?.code === 'model_decommissioned') {
    return { status: 502, body: { error: 'The configured AI model is unavailable. Check the GROQ_MODEL setting.', code: 'AI_MODEL_UNAVAILABLE' } };
  }
  if (status === 400) {
    return { status: 502, body: { error: 'The AI service rejected the request. Check the configured model and request limits.', code: 'AI_REQUEST_REJECTED' } };
  }
  return { status: 502, body: { error: 'The AI service is temporarily unavailable. Please try again later.', code: 'AI_UNAVAILABLE' } };
}
