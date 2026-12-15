/// Why the runtime refused or failed: `code` is stable for an app to branch on, `message` says what to do.
export class AntError extends Error {
  constructor(code, message) { super(message); this.name = "AntError"; this.code = code; }
  static from(e) { return e instanceof AntError ? e : new AntError(e?.code ?? "internal", String(e?.message ?? e)); }
}
