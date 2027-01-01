export class ProviderState {
  constructor({ now = () => Date.now(), defaultCooldownMs = 5 * 60 * 1000 } = {}) {
    this.now = now;
    this.defaultCooldownMs = defaultCooldownMs;
    this.cooldowns = new Map();
  }

  block(provider, retryAfterSeconds = null) {
    const duration = Number.isFinite(Number(retryAfterSeconds)) && Number(retryAfterSeconds) > 0
      ? Number(retryAfterSeconds) * 1000
      : this.defaultCooldownMs;
    this.cooldowns.set(provider, this.now() + duration);
  }

  remainingSeconds(provider) {
    const until = this.cooldowns.get(provider) || 0;
    const remaining = Math.ceil((until - this.now()) / 1000);
    if (remaining <= 0) {
      this.cooldowns.delete(provider);
      return 0;
    }
    return remaining;
  }
}
