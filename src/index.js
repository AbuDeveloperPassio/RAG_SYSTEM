import 'dotenv/config';
import express from 'express';
import Groq from 'groq-sdk';
import { AnswerCache } from './answer-cache.js';
import { ProviderState } from './provider-state.js';
import { generateCompletion } from './llm-provider.js';
import { RequestLimiter } from './request-limiter.js';
import { initializeRag, retrieveContext } from './rag.js';
import { alignEnumeratedCitations } from './citation-utils.js';
import { publicGroqError } from './groq-errors.js';

const app = express();
app.disable('x-powered-by');
const PORT = Number(process.env.PORT) || 3000;
const PROVIDER = String(process.env.AI_PROVIDER || 'groq').trim().toLowerCase();
const MODEL = PROVIDER === 'ollama'
  ? (process.env.OLLAMA_MODEL || 'llama3.2:3b')
  : (process.env.GROQ_MODEL || 'openai/gpt-oss-120b');
const OLLAMA_BASE_URL = process.env.OLLAMA_BASE_URL || 'http://127.0.0.1:11434';
const answerCache = new AnswerCache({ ttlMs: Number(process.env.ANSWER_CACHE_TTL_MS) || 60 * 60 * 1000 });
const providerState = new ProviderState();
const requestLimiter = new RequestLimiter({
  maxRequests: Number(process.env.API_RATE_LIMIT_MAX) || 30,
  windowMs: Number(process.env.API_RATE_LIMIT_WINDOW_MS) || 60_000
});
const trustedProxyHops = Number(process.env.TRUST_PROXY_HOPS) || 0;

app.use(express.json({ limit: '1mb' }));
app.use((_req, res, next) => {
  res.set('X-Content-Type-Options', 'nosniff');
  res.set('X-Frame-Options', 'DENY');
  res.set('Referrer-Policy', 'strict-origin-when-cross-origin');
  res.set('Permissions-Policy', 'camera=(), microphone=(), geolocation=()');
  res.set('Content-Security-Policy', "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; manifest-src 'self'; worker-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'");
  next();
});
app.get('/', (_req, res) => res.redirect(302, '/index.html'));
app.use(express.static('public'));
if (trustedProxyHops > 0) app.set('trust proxy', trustedProxyHops);

if (!['groq', 'ollama'].includes(PROVIDER)) {
  console.error('AI_PROVIDER must be either "groq" or "ollama".');
  process.exit(1);
}
if (PROVIDER === 'groq' && !process.env.GROQ_API_KEY) {
  console.error('Missing GROQ_API_KEY. Add it to your .env file.');
  process.exit(1);
}

const groq = PROVIDER === 'groq' ? new Groq({ apiKey: process.env.GROQ_API_KEY }) : null;

app.get('/api/health', (_req, res) => {
  res.json({ status: 'ok', service: 'grammar-rag-api', provider: PROVIDER, model: MODEL });
});

app.post('/api/ask', (req, res, next) => {
  const decision = requestLimiter.consume(req.ip || req.socket.remoteAddress || 'unknown');
  res.set('X-RateLimit-Limit', String(requestLimiter.maxRequests));
  res.set('X-RateLimit-Remaining', String(decision.remaining));
  if (!decision.allowed) {
    res.set('Retry-After', String(decision.retryAfterSeconds));
    return res.status(429).json({
      error: `Too many questions from this connection. Please wait about ${decision.retryAfterSeconds} second(s) and try again.`,
      code: 'API_RATE_LIMITED',
      retryAfterSeconds: decision.retryAfterSeconds
    });
  }
  next();
}, async (req, res) => {
  try {
    const question = typeof req.body?.question === 'string'
      ? req.body.question.trim()
      : '';

    if (!question) {
      return res.status(400).json({ error: 'Please provide a question.' });
    }
    if (question.length > 1000) {
      return res.status(400).json({ error: 'Question must be 1000 characters or fewer.' });
    }

    const cacheKey = `${PROVIDER}:${MODEL}:${question.toLocaleLowerCase().replace(/\s+/g, ' ').trim()}`;
    const cached = answerCache.get(cacheKey);
    if (cached) {
      res.set('X-Answer-Cache', 'HIT');
      return res.json(cached);
    }
    const retryAfterSeconds = providerState.remainingSeconds(PROVIDER);
    if (retryAfterSeconds > 0) {
      res.set('Retry-After', String(retryAfterSeconds));
      return res.status(429).json({
        error: `The AI service is rate limited. Please wait about ${Math.ceil(retryAfterSeconds / 60)} minute(s) before trying again.`,
        code: 'AI_RATE_LIMITED',
        retryAfterSeconds
      });
    }

    const sources = await retrieveContext(question, 8);
    const sourceIds = new Set(sources.map(source => String(source.id)));
    if (!sources.length) return res.json({
      answer: "I couldn't find enough information about this in the book.",
      model: 'retrieval-refusal', generation: { finishReason: 'stop', usage: null }, sources: []
    });
    const bookContext = sources.map(source =>
      '[Chunk ' + source.id + ', Source PDF page ' + source.pageStart + (source.pageEnd !== source.pageStart ? '-' + source.pageEnd : '') + ']\n' + source.content
    ).join('\n\n---\n\n');

    const completion = await generateCompletion({
      provider: PROVIDER,
      model: MODEL,
      groqClient: groq,
      ollamaBaseUrl: OLLAMA_BASE_URL,
      messages: [
        {
          role: 'system',
          content: `You are an English grammar tutor. Answer the user's question using ONLY the supplied excerpts from the book "Steps to Mastery English Grammar".

Strict grounding rules:
- Use only facts that are clearly stated in the supplied excerpts.
- Do not add definitions, examples, explanations, or facts from your own knowledge.
- Do not combine separate examples or partial statements into a new general definition.
- Preserve important qualifications, exceptions, and alternative forms stated in the excerpts. Do not simplify a definition in a way that makes it incomplete or misleading.
- When explaining a grammatical form, include supported alternatives such as forms with and without "to" when the excerpts explicitly mention them.
- In comparisons, state only differences directly supported by the excerpts. Do not add a simplified summary that contradicts or omits an important qualification already stated.
- If the excerpts show examples but do not clearly explain the requested concept, say: "I couldn't find enough information about this in the book."
- Ignore excerpts that are unrelated to the question, even if they contain a matching word.
- For questions asking for types, kinds, categories, forms, or classifications, inspect ALL supplied excerpts and include every distinct type that the book clearly names or explains. Do not stop after the first few items.
- When the question asks for rules, stages, steps, or numbered points, inspect ALL supplied excerpts and include every distinct rule or point that is clearly stated, in the same order as the book. Do not stop after the first few rules or examples. If the book numbers the rules, preserve that order; combine only closely related examples when doing so does not omit a rule.
- Special completeness rule for Section 39, "PLURALS": if the supplied excerpts include this section and the question asks broadly about plural rules, forms, or examples, cover the complete section in its printed order. Distinguish (A) how plural forms are made: adding -s/-es, -y changes, -f/-fe changes and exceptions, alternative forms, vowel changes, -en, unchanged forms, foreign plurals, and compound nouns; from (B) related plural patterns and usage: nouns used only in the plural, words unchanged after numerals, plurals with changed or multiple meanings, plural-form nouns used with singular verbs, collective nouns followed by plural verbs, and material nouns whose meanings change in the plural. Include every category supported by the excerpts, with examples and exceptions where visible. Do not call a partial list complete, merge different categories, or invent unclear OCR words.
- For Section 39, keep these categories distinct and follow the actual excerpts carefully:
  - "Some nouns are used in the plural only" includes the listed clothes, tools, body parts, diseases (including measles and mumps), and other examples. Do not place measles or mumps under words unchanged after numerals.
  - Words such as dozen, brace, score, gross, hundred, thousand, stone, and hundredweight remain unchanged when used after numerals. Keep this separate from plural-only nouns.
  - Series, species, and apparatus are specifically listed among nouns whose plural forms do not change. Do not describe them as nouns that exist only in the plural.
  - Keep nouns with changed or multiple meanings in the plural as a separate category (examples in the excerpts include compass/compasses, air/airs, customs, colours, effects, pains, premises, quarters, spectacles, grounds, and spirits).
  - Keep material nouns with a different plural meaning separate; the excerpts give tin/tins, stone/stones, and salt/salts. Do not classify air/airs as a material noun.
  - Do not claim the response is complete unless all relevant categories present in the supplied Section 39 excerpts have been covered. Cite the chunk that actually contains each example.
- When the excerpts contain separate sections about the requested categories, combine those supported categories into one complete list. Give each item its own citation from the excerpt that supports it.
- For Section 30, keep explanations of what each part of speech does separate from the later word-formation tables. Do not present suffix lists or derived-word examples as definitions of nouns, adjectives, or adverbs.
- For questions asking what parts of speech are discussed in Section 30, use the introduction examples: noun, adjective, verb, adverb, preposition and article. Mention pronouns only as the role described in the text (a subject can be a noun or pronoun). Treat a participle as a verb form functioning as an adjective, not as a separate part of speech. Do not claim the introduction gives a complete conventional classification if it does not.
- Do not add a category just because it is common in English grammar; include it only if the supplied excerpts support it.
- If a category is named but its explanation is incomplete, you may list its name with only the details clearly supported by the excerpts.
- Cite each factual explanation with the exact source format [Chunk ID], using only IDs shown in the excerpts.
- Never use other citation styles, including 【ID】 or [ID].
- Do not invent page numbers.
- Keep the answer concise and use simple English.`
        },
        {
          role: 'user',
          content: 'Question: ' + question + '\n\nBook excerpts:\n' + bookContext
        }
      ]
    });

    let answer = completion.choices?.[0]?.message?.content?.trim();
    if (!answer) {
      return res.status(502).json({ error: 'The AI returned an empty answer.' });
    }

    // Normalize citation styles sometimes emitted by the model.
    answer = answer.replace(/[【\[]\s*(?:Chunk\s*)?(\d+)\s*[】\]]/gi, (match, id) => {
      return sourceIds.has(id) ? '[Chunk ' + id + ']' : match;
    });

    const finishReason = completion.choices?.[0]?.finish_reason ?? null;
    if (finishReason === 'length') {
      return res.status(502).json({
        error: 'The answer was cut off. Please narrow the question and try again.',
        generation: { finishReason, usage: completion.usage ?? null }
      });
    }

    // Remove citations that do not refer to context actually sent to the model.
    answer = answer.replace(/\[Chunk\s+(\d+)\]/g, (citation, id) =>
      sourceIds.has(id) ? citation : ''
    ).replace(/[ \t]{2,}/g, ' ').trim();
    const aligned = alignEnumeratedCitations(answer, sources);
    if (!aligned.valid) {
      return res.status(502).json({ error: 'The AI returned a list item that could not be verified against its cited book excerpts.' });
    }
    answer = aligned.answer;
    const isBookRefusal = /couldn't find enough information about this in the book/i.test(answer);
    if (!isBookRefusal && !/\[Chunk\s+\d+\]/.test(answer)) {
      return res.status(502).json({ error: 'The AI returned an answer without a verifiable book citation. Please try again.' });
    }

    const payload = {
      answer,
      model: completion.model,
      generation: {
        finishReason,
        usage: completion.usage ?? null
      },
      sources: sources.map(({ id, pageStart, pageEnd, score, content }) => ({
        chunkId: id,
        pageStart,
        pageEnd,
        excerpt: content,
        relevance: Number(score.toFixed(4))
      }))
    };
    answerCache.set(cacheKey, payload);
    res.set('X-Answer-Cache', 'MISS');
    res.json(payload);
  } catch (error) {
    const failure = publicGroqError(error);
    // Log only provider status and a stable code. Provider messages can contain
    // account details and are not needed to diagnose rate limiting in the UI.
    const providerCode = error?.error?.code || error?.code;
    console.error('Question request failed:', `status=${error?.status || 'internal'}`, `code=${typeof providerCode === 'string' ? providerCode : 'unclassified'}`);
    if (Number(error?.status || error?.statusCode) === 429) {
      providerState.block(PROVIDER, failure.body.retryAfterSeconds);
      const retryAfterSeconds = providerState.remainingSeconds(PROVIDER);
      failure.body.retryAfterSeconds = retryAfterSeconds;
    }
    if (failure.body.retryAfterSeconds) res.set('Retry-After', String(failure.body.retryAfterSeconds));
    res.status(failure.status).json(failure.body);
  }
});

try {
  await initializeRag();
  app.listen(PORT, () => {
    console.log('Grammar RAG API running at http://localhost:' + PORT);
    console.log(`Using AI provider: ${PROVIDER}; model: ${MODEL}`);
  });
} catch (error) {
  console.error('Failed to start RAG server:', error);
  process.exit(1);
}
