export class RequestLimiter {
  constructor({ maxRequests = 30, windowMs = 60_000, now = () => Date.now(), maxClients = 5000 } = {}) {
    this.maxRequests = maxRequests;
    this.windowMs = windowMs;
    this.now = now;
    this.maxClients = maxClients;
    this.clients = new Map();
  }

  consume(clientKey) {
    const now = this.now();
    let entry = this.clients.get(clientKey);
    if (!entry || now >= entry.resetAt) entry = { count: 0, resetAt: now + this.windowMs };
    if (entry.count >= this.maxRequests) {
      this.clients.set(clientKey, entry);
      return { allowed: false, remaining: 0, retryAfterSeconds: Math.max(1, Math.ceil((entry.resetAt - now) / 1000)) };
    }
    entry.count++;
    this.clients.delete(clientKey);
    this.clients.set(clientKey, entry);
    if (this.clients.size > this.maxClients) {
      for (const [key, value] of this.clients) {
        if (value.resetAt <= now || this.clients.size > this.maxClients) this.clients.delete(key);
        if (this.clients.size <= this.maxClients * 0.9) break;
      }
    }
    return { allowed: true, remaining: Math.max(0, this.maxRequests - entry.count), retryAfterSeconds: 0 };
  }
}
