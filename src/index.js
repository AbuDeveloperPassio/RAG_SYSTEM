import 'dotenv/config';
import express from 'express';
import Groq from 'groq-sdk';
import { initializeRag, retrieveContext } from './rag.js';

const app = express();
const PORT = Number(process.env.PORT) || 3000;
const MODEL = process.env.GROQ_MODEL || 'llama-3.3-70b-versatile';

app.use(express.json({ limit: '1mb' }));
app.use(express.static('public'));

if (!process.env.GROQ_API_KEY) {
  console.error('Missing GROQ_API_KEY. Add it to your .env file.');
  process.exit(1);
}

const groq = new Groq({ apiKey: process.env.GROQ_API_KEY });

app.get('/api/health', (_req, res) => {
  res.json({ status: 'ok', service: 'grammar-rag-api' });
});

app.post('/api/ask', async (req, res) => {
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

    const sources = await retrieveContext(question, 5);
    const bookContext = sources.map(source =>
      '[Chunk ' + source.id + ']\n' + source.content
    ).join('\n\n---\n\n');

    const completion = await groq.chat.completions.create({
      model: MODEL,
      messages: [
        {
          role: 'system',
          content: `You are an English grammar tutor. Answer the user's question using ONLY the supplied excerpts from the book "Steps to Mastery English Grammar".

Rules:
- Treat the excerpts as the only source of factual information.
- Do not add grammar rules, examples, definitions, or facts from your own knowledge.
- Explain the relevant information in clear, simple English.
- If the excerpts do not contain enough information to answer, say: "I couldn't find enough information about this in the book."
- Do not pretend an unrelated excerpt answers the question.
- When you use information, cite its source as [Chunk ID], using the exact chunk number shown.
- Do not invent page numbers.
- You may organize the answer with a short explanation and examples only when those examples appear in the excerpts.`
        },
        {
          role: 'user',
          content: 'Question: ' + question + '\n\nBook excerpts:\n' + bookContext
        }
      ],
      temperature: 0.2,
      max_completion_tokens: 700
    });

    const answer = completion.choices?.[0]?.message?.content?.trim();
    if (!answer) {
      return res.status(502).json({ error: 'The AI returned an empty answer.' });
    }

    res.json({
      answer,
      model: completion.model,
      sources: sources.map(({ id, score }) => ({
        chunkId: id,
        relevance: Number(score.toFixed(4))
      }))
    });
  } catch (error) {
    console.error('Question request failed:', error.message);
    res.status(500).json({ error: 'Unable to answer right now. Check the server terminal for details.' });
  }
});

try {
  await initializeRag();
  app.listen(PORT, () => {
    console.log('Grammar RAG API running at http://localhost:' + PORT);
    console.log('Using Groq model:', MODEL);
  });
} catch (error) {
  console.error('Failed to start RAG server:', error);
  process.exit(1);
}
